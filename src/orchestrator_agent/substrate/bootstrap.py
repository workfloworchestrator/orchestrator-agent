# Copyright 2019-2026 SURF, GÉANT.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load the immutable configuration and Agent Card kagent compiled for this runtime.

Ported from kagent's ``kagent.core._bootstrap.load_bundle``. ``KAGENT_BOOTSTRAP_JSON`` is not the bundle but a
descriptor of it: ``{format_version, revision, sha256, control_plane_url}``. The bundle is the pinned
``<directory>/bundle.pb`` when its revision and digest are the descriptor's; otherwise it is fetched from the
controller's BootstrapService, verified against the descriptor and saved atomically, which is also how a Session that
moved to a newer revision of its Agent adopts it. A bundle on disk that is not intact is fatal, never silently
replaced.

The fetch runs on a ``grpc.aio`` channel, so it never blocks the event loop; the file reads and writes (small, but
fsynced) run through :func:`orchestrator_agent.offload.off_loop`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import stat
import struct
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import grpc
from a2a.types import AgentCard
from google.protobuf.json_format import Parse, ParseError
from google.protobuf.message import DecodeError

from orchestrator_agent.offload import off_loop
from orchestrator_agent.substrate.controller import ControllerClient, target_from_url
from orchestrator_agent.substrate.stubs import bootstrap_pb2
from orchestrator_agent.substrate.task_store import AUTHORIZATION_METADATA

FORMAT_VERSION = 1
MAX_PAYLOAD_BYTES = 256 << 10
MAX_BUNDLE_BYTES = MAX_PAYLOAD_BYTES + (1 << 10)  # Protobuf metadata allowance.
BOOTSTRAP_DIRECTORY = Path("/data/kagent/bootstrap")
BUNDLE_FILE = "bundle.pb"

# Leaves headroom within the controller's 30-second wakeup probe. Exhausting the budget fails startup; the
# controller's golden retry recreates the template if binding stays unavailable.
FETCH_BUDGET_SECONDS = 20.0
ATTEMPT_TIMEOUT_SECONDS = 3.0
RETRY_WAIT_SECONDS = (0.1, 0.3)
TRANSIENT_CODES = frozenset({grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED})

# What the runtime assumes for what ``config_json.runtime`` leaves out.
DEFAULT_LOG_LEVEL = "info"
DEFAULT_PORT = 80


@dataclass(frozen=True)
class RuntimeSettings:
    """``config_json["runtime"]``: where the control plane is and how this runtime serves.

    Two fields are parsed but not acted on:

    - ``log_level`` is not applied: the agent's logging is configured from its own settings at import, before the
      bootstrap is read, and stays so.
    - ``token_propagation_enabled`` changes nothing: which carrier, if any, brings the person's token to this runtime
      is unresolved (gate question 3), and what kagent's flag governs (its own runtime forwarding its service-account
      token and an ``X-User-Id``) is not what this runtime needs. Core is called with the person's token from the
      request or not at all (see :mod:`orchestrator_agent.substrate.identity`).
    """

    control_plane_url: str
    gateway_url: str
    name: str
    namespace: str
    log_level: str = DEFAULT_LOG_LEVEL
    port: int = DEFAULT_PORT
    max_content_length: int = 0
    token_propagation_enabled: bool = False


@dataclass(frozen=True)
class Bootstrap:
    runtime: RuntimeSettings
    agent_card: AgentCard
    revision: str


@dataclass(frozen=True)
class _Descriptor:
    revision: str
    sha256: str
    control_plane_url: str


def bundle_digest(bundle: bootstrap_pb2.BootstrapBundle) -> str:
    """SHA-256 over the format version (u32) and the length-prefixed (u64) revision, config and Agent Card."""
    digest = hashlib.sha256(struct.pack(">I", bundle.format_version))
    for field in (bundle.revision.encode("utf-8"), bundle.config_json, bundle.agent_card_json):
        digest.update(struct.pack(">Q", len(field)))
        digest.update(field)
    return digest.hexdigest()


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _parse_descriptor(raw: str) -> _Descriptor:
    match json.loads(raw):
        case {
            "format_version": version,
            "revision": str() as revision,
            "sha256": str() as sha256,
            "control_plane_url": str() as url,
        } if type(version) is int and version == FORMAT_VERSION and _is_digest(revision) and _is_digest(sha256):
            pass
        case _:
            raise ValueError("invalid bootstrap descriptor")
    if "@" in urlsplit(url).netloc:
        raise ValueError("bootstrap control plane URL must not contain userinfo")
    target_from_url(url)
    return _Descriptor(revision=revision, sha256=sha256, control_plane_url=url)


def _validate(bundle: bootstrap_pb2.BootstrapBundle) -> None:
    if bundle.format_version != FORMAT_VERSION or not _is_digest(bundle.revision):
        raise ValueError("invalid bootstrap bundle version or revision")
    if len(bundle.config_json) + len(bundle.agent_card_json) > MAX_PAYLOAD_BYTES:
        raise ValueError("bootstrap configuration and Agent Card exceed size limit")
    json.loads(bundle.config_json)
    json.loads(bundle.agent_card_json)
    if bundle_digest(bundle) != bundle.sha256:
        raise ValueError("bootstrap bundle digest mismatch")


def _verify(bundle: bootstrap_pb2.BootstrapBundle, descriptor: _Descriptor) -> None:
    _validate(bundle)
    if bundle.revision != descriptor.revision:
        raise ValueError("bootstrap bundle version or revision mismatch")
    if bundle.sha256 != descriptor.sha256:
        raise ValueError("bootstrap bundle digest mismatch")


def _read_cached(directory: Path, descriptor: _Descriptor) -> bootstrap_pb2.BootstrapBundle | None:
    """The pinned bundle on disk, or ``None`` when there is none or it is of another revision.

    A bundle that is not intact is fatal: only an intact bundle of another revision shows that the Session moved to a
    newer revision of its Agent.
    """
    path = directory / BUNDLE_FILE
    if path.is_symlink() or directory.is_symlink():
        raise ValueError("invalid bootstrap storage path")
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("invalid durable bootstrap file")
        with path.open("rb") as file:
            raw = file.read(MAX_BUNDLE_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_BUNDLE_BYTES:
        raise ValueError("durable bootstrap bundle exceeds size limit")
    try:
        bundle = bootstrap_pb2.BootstrapBundle.FromString(raw)
    except DecodeError as error:
        raise ValueError("durable bootstrap bundle is corrupt") from error
    _validate(bundle)
    if bundle.revision != descriptor.revision:
        return None
    _verify(bundle, descriptor)
    return bundle


def _save(directory: Path, bundle: bootstrap_pb2.BootstrapBundle) -> None:
    """Write the bundle so that readers see all of it or none: temp file, fsync, rename, fsync of the directory."""
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=directory, prefix=".bundle-")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(bundle.SerializeToString())
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(directory / BUNDLE_FILE)
        parent = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        temporary.unlink(missing_ok=True)


async def _fetch(
    url: str,
    *,
    clock: Callable[[], float],
    sleep: Callable[[float], Awaitable[None]],
    jitter: Callable[[], float],
) -> bootstrap_pb2.BootstrapBundle:
    """The bundle from the BootstrapService, retrying UNAVAILABLE/DEADLINE_EXCEEDED until the budget is spent."""
    client = ControllerClient(url)
    deadline = clock() + FETCH_BUDGET_SECONDS
    try:
        while True:
            remaining = deadline - clock()
            if remaining <= 0:
                raise TimeoutError("bootstrap initialization deadline exceeded")
            try:
                response = await client.bootstrap.GetBootstrapConfig(
                    bootstrap_pb2.BootstrapServiceGetBootstrapConfigRequest(),
                    timeout=min(ATTEMPT_TIMEOUT_SECONDS, remaining),
                    # The gateway replaces this header with the actor JWT.
                    metadata=AUTHORIZATION_METADATA,
                )
                return response.bundle
            except grpc.aio.AioRpcError as error:
                if error.code() not in TRANSIENT_CODES:
                    raise
            await sleep(min(jitter(), max(0.0, deadline - clock())))
    finally:
        await client.aclose()


def _field(source: Mapping[str, Any], name: str, default: Any) -> Any:
    """``source[name]``, or its camelCase spelling: ProtoJSON writes the one and accepts both."""
    first, *rest = name.split("_")
    return source.get(name, source.get(first + "".join(part.capitalize() for part in rest), default))


def _runtime_settings(config_json: bytes) -> RuntimeSettings:
    match json.loads(config_json):
        case {"runtime": dict() as runtime}:
            pass
        case _:
            raise ValueError("bootstrap configuration has no runtime section")
    match _field(runtime, "token_propagation", {}):
        case {"enabled": bool() as propagation}:
            pass
        case _:
            propagation = False
    return RuntimeSettings(
        control_plane_url=str(_field(runtime, "control_plane_url", "")),
        gateway_url=str(_field(runtime, "gateway_url", "")),
        name=str(_field(runtime, "name", "")),
        namespace=str(_field(runtime, "namespace", "")),
        log_level=str(_field(runtime, "log_level", "")) or DEFAULT_LOG_LEVEL,
        port=int(_field(runtime, "port", 0)) or DEFAULT_PORT,
        # ProtoJSON writes an int64 as a string.
        max_content_length=int(_field(runtime, "max_content_length", 0)),
        token_propagation_enabled=propagation,
    )


def _agent_card(agent_card_json: bytes) -> AgentCard:
    # A newer controller may add fields this runtime predates; they must not stop it.
    try:
        return Parse(agent_card_json, AgentCard(), ignore_unknown_fields=True)
    except ParseError as error:
        raise ValueError(f"bootstrap Agent Card is invalid: {error}") from error


def _random_wait() -> float:
    return random.uniform(*RETRY_WAIT_SECONDS)  # noqa: S311 - retry jitter, not a secret


async def load_bootstrap(
    raw_descriptor: str,
    *,
    directory: Path = BOOTSTRAP_DIRECTORY,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter: Callable[[], float] = _random_wait,
) -> Bootstrap:
    """The runtime settings and Agent Card of the bundle ``raw_descriptor`` (``KAGENT_BOOTSTRAP_JSON``) pins.

    Raises ``ValueError`` for a descriptor, a stored bundle or a fetched bundle that does not verify, ``TimeoutError``
    when the controller stays unavailable for the whole fetch budget, and the ``grpc.aio.AioRpcError`` of any other
    failed fetch. ``clock``, ``sleep`` and ``jitter`` are injectable so that tests need no real waiting.
    """
    descriptor = _parse_descriptor(raw_descriptor)
    bundle = await off_loop(_read_cached, directory, descriptor)
    if bundle is None:
        bundle = await _fetch(descriptor.control_plane_url, clock=clock, sleep=sleep, jitter=jitter)
        _verify(bundle, descriptor)
        await off_loop(_save, directory, bundle)
    return Bootstrap(
        runtime=_runtime_settings(bundle.config_json),
        agent_card=_agent_card(bundle.agent_card_json),
        revision=bundle.revision,
    )
