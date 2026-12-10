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

"""The FastAPI lifespan of a substrate runtime, and the app around it that serves only ``GET /health``.

Startup checks the data directory, loads the bootstrap bundle ``KAGENT_BOOTSTRAP_JSON`` pins, and serves the agent's
executor over A2A gRPC through a ``KAgentTaskStore`` on the controller; every failure fails startup. Tracing is not set
up in this mode: with ``LANGFUSE_ENABLED`` or ``OTEL_ENABLED`` set, startup logs one warning saying so.

Shutdown is what uvicorn runs on SIGTERM: the runtime drains and keeps serving until the control plane suspends it (see
:meth:`SubstrateRuntime.drain_until_suspended`). uvicorn (0.53) does nothing on a second SIGTERM: its handler only sets
``should_exit`` again; only a second SIGINT sets ``force_exit``, and that skips a lifespan shutdown not yet started but
does not end one that is waiting. So while the drain waits, a SIGTERM handler of this lifespan's own cancels it on a
second SIGTERM.
"""

from __future__ import annotations

import asyncio
import os
import signal
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    AsyncExitStack,
    asynccontextmanager,
    contextmanager,
)
from pathlib import Path
from typing import TypedDict, Unpack

import structlog
from a2a.server.agent_execution import AgentExecutor
from a2a.types import a2a_pb2
from fastapi import FastAPI

from orchestrator_agent.offload import off_loop
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.substrate.bootstrap import Bootstrap, load_bootstrap
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.env import idle_timeout_seconds
from orchestrator_agent.substrate.handler import SubstrateRequestHandler
from orchestrator_agent.substrate.runtime import READINESS_PORT, SubstrateRuntime
from orchestrator_agent.substrate.task_store import IDENTITY_PATH, KAgentTaskStore

__all__ = [
    "BOOTSTRAP_ENV",
    "LifespanOptions",
    "cancel_on_second_sigterm",
    "create_substrate_app",
    "substrate_lifespan",
]

logger = structlog.get_logger(__name__)

BOOTSTRAP_ENV = "KAGENT_BOOTSTRAP_JSON"
# Where the bootstrap bundle is cached, under the data directory; kagent's own runtime uses /data/kagent/bootstrap.
BOOTSTRAP_SUBDIRECTORY = Path("kagent", "bootstrap")
# The runtime strings a session runtime cannot do without; the bootstrap loader leaves a missing one empty.
REQUIRED_RUNTIME_FIELDS = ("control_plane_url", "name", "namespace")
UNTRACED_WARNING = "tracing is not set up in substrate mode"

# Builds the agent's executor from the bootstrap; it may be a coroutine function (startup checks are awaited).
ExecutorFactory = Callable[[Bootstrap], AgentExecutor | Awaitable[AgentExecutor]]
# Makes a callback run on a (second) SIGTERM for as long as the context it returns is entered.
SigtermRegistrar = Callable[[Callable[[], None]], AbstractContextManager[None]]


class LifespanOptions(TypedDict, total=False):
    """The keyword options of :func:`substrate_lifespan`, which :func:`create_substrate_app` passes on."""

    address: str | None
    readiness_port: int
    identity_path: Path
    on_second_sigterm: SigtermRegistrar | None


@contextmanager
def cancel_on_second_sigterm(callback: Callable[[], None]) -> Iterator[None]:
    """Run ``callback`` on SIGTERM while entered, then restore the handler SIGTERM had before.

    The handler is the running loop's, which only the main thread of a Unix loop can install (asyncio raises
    ``RuntimeError`` elsewhere, uvloop ``ValueError``, a loop without signal support ``NotImplementedError``); there
    this logs a warning and does nothing, so a second SIGTERM leaves the drain waiting. The previous handler is
    restored even when removing this one fails.
    """
    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGTERM)
    try:
        loop.add_signal_handler(signal.SIGTERM, callback)
    except (NotImplementedError, RuntimeError, ValueError) as error:
        logger.warning("a second SIGTERM cannot cancel the drain here", error=str(error))
        yield
        return
    try:
        yield
    finally:
        try:
            loop.remove_signal_handler(signal.SIGTERM)
        finally:
            # None: the handler was not installed from Python, so the default the loop restores is the best there is.
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)


def _probe_writable(directory: Path) -> None:
    with tempfile.TemporaryFile(dir=directory):
        pass


async def _require_data_dir(directory: Path) -> None:
    """Fail unless ``directory`` is an existing directory this process can create files in."""
    if not directory.is_dir():
        raise RuntimeError(f"SUBSTRATE_DATA_DIR {directory} does not exist or is not a directory")
    try:
        await off_loop(_probe_writable, directory)
    except OSError as error:
        raise RuntimeError(f"SUBSTRATE_DATA_DIR {directory} is not writable: {error}") from error


async def _load_bootstrap(data_dir: Path) -> Bootstrap:
    descriptor = os.environ.get(BOOTSTRAP_ENV, "").strip()
    if not descriptor:
        raise RuntimeError(f"{BOOTSTRAP_ENV} is not set: a substrate runtime is started by kagent, which sets it")
    bootstrap = await load_bootstrap(descriptor, directory=data_dir / BOOTSTRAP_SUBDIRECTORY)
    if missing := [field for field in REQUIRED_RUNTIME_FIELDS if not getattr(bootstrap.runtime, field)]:
        raise RuntimeError(f"the bootstrap configuration's runtime has no {', '.join(missing)}")
    return bootstrap


def _warn_untraced() -> None:
    """Say once that the tracing the settings ask for is a standalone-mode feature."""
    if agent_settings.LANGFUSE_ENABLED or agent_settings.OTEL_ENABLED:
        logger.warning(
            UNTRACED_WARNING,
            langfuse_enabled=agent_settings.LANGFUSE_ENABLED,
            otel_enabled=agent_settings.OTEL_ENABLED,
        )


async def _build(build_executor: ExecutorFactory, bootstrap: Bootstrap) -> AgentExecutor:
    """The executor ``build_executor`` makes, awaited when the builder is asynchronous."""
    match build_executor(bootstrap):
        case AgentExecutor() as executor:
            return executor
        case pending:
            return await pending


def _served_card(bootstrap: Bootstrap) -> a2a_pb2.AgentCard:
    """The bootstrap Agent Card, offered as the extended card too: kagent's gateway asks for that one."""
    card = a2a_pb2.AgentCard()
    card.CopyFrom(bootstrap.agent_card)
    card.capabilities.extended_agent_card = True
    return card


async def _drain(runtime: SubstrateRuntime, on_second_sigterm: SigtermRegistrar) -> None:
    """Wait for the drain; a second SIGTERM cancels it, a cancellation of this shutdown is passed on.

    The drain starts only once the second-SIGTERM handler is in place, so a registration that fails never leaves a
    drain running while the runtime is torn down under it.
    """
    drain: asyncio.Task[None] | None = None
    second_sigterm = False

    def cancel_drain() -> None:
        nonlocal second_sigterm
        second_sigterm = True
        if drain is not None:
            drain.cancel()

    with on_second_sigterm(cancel_drain):
        drain = asyncio.create_task(runtime.drain_until_suspended())
        try:
            await drain
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not second_sigterm or (current is not None and current.cancelling()):
                raise
            logger.warning("second SIGTERM: stopping without waiting to be suspended")


def substrate_lifespan(
    build_executor: ExecutorFactory,
    *,
    address: str | None = None,
    readiness_port: int = READINESS_PORT,
    identity_path: Path = IDENTITY_PATH,
    on_second_sigterm: SigtermRegistrar | None = None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The lifespan serving ``build_executor(bootstrap)`` (awaited when it is awaitable) as a substrate runtime.

    ``address`` and ``readiness_port`` are where the runtime serves gRPC and readiness (by default ``runtime.port``
    on every address, and 8081), ``identity_path`` is the session identity the task store reads, and
    ``on_second_sigterm`` (default :func:`cancel_on_second_sigterm`) makes a second SIGTERM cancel the drain. The
    running runtime is ``app.state.substrate_runtime``.
    """
    registrar = on_second_sigterm or cancel_on_second_sigterm

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _warn_untraced()
        data_dir = agent_settings.SUBSTRATE_DATA_DIR
        await _require_data_dir(data_dir)
        bootstrap = await _load_bootstrap(data_dir)
        async with AsyncExitStack() as stack:
            client = ControllerClient(bootstrap.runtime.control_plane_url)
            stack.push_async_callback(client.aclose)
            store = KAgentTaskStore(client, identity_path)
            if (timeout := idle_timeout_seconds()) is not None:
                store.enable_idle_reporting(timeout)
            card = _served_card(bootstrap)
            handler = SubstrateRequestHandler(
                agent_executor=await _build(build_executor, bootstrap),
                task_store=store,
                agent_card=card,
                extended_agent_card=card,
            )
            stack.push_async_callback(handler.aclose)
            runtime = await stack.enter_async_context(
                SubstrateRuntime(handler, bootstrap.runtime, address=address, readiness_port=readiness_port)
            )
            app.state.substrate_runtime = runtime
            logger.info(
                "substrate runtime serving",
                revision=bootstrap.revision,
                grpc_port=runtime.grpc_port,
                readiness_port=runtime.readiness_port,
            )
            yield
            await _drain(runtime, registrar)

    return lifespan


def create_substrate_app(build_executor: ExecutorFactory, *, title: str, **options: Unpack[LifespanOptions]) -> FastAPI:
    """An app that runs :func:`substrate_lifespan` and serves only ``GET /health``, with no middleware.

    The health check answers without touching any database: in substrate mode the process is healthy when it runs.
    """
    app = FastAPI(
        title=title,
        lifespan=substrate_lifespan(build_executor, **options),
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
