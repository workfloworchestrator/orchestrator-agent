"""Tests for the bootstrap loader: ``KAGENT_BOOTSTRAP_JSON`` to runtime settings and Agent Card.

The fetch tests run the loader against :class:`tests.substrate_fakes.FakeBootstrapService` over a real local gRPC
server. The digest vector is kagent's own (``go/api/bootstrap/testdata/digest.json``), so the loader and the controller
agree on what a bundle's digest is; the URL cases are kagent's ``urls.json``.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import grpc
import pytest

from orchestrator_agent.substrate.bootstrap import (
    MAX_BUNDLE_BYTES,
    MAX_PAYLOAD_BYTES,
    Bootstrap,
    RuntimeSettings,
    bundle_digest,
    load_bootstrap,
)
from orchestrator_agent.substrate.stubs import bootstrap_pb2
from tests.substrate_fakes import fake_bootstrap

REVISION = "a" * 64
OTHER_REVISION = "b" * 64
OFFLINE_URL = "http://controller:8083"
AUTHORIZATION = (("authorization", "Bearer placeholder"),)
RUNTIME: dict[str, Any] = {
    "control_plane_url": OFFLINE_URL,
    "gateway_url": "http://gateway:8084",
    "name": "wfo-search",
    "namespace": "troubleshooting",
}


def make_bundle(
    *, config: dict[str, Any] | None = None, card: dict[str, Any] | None = None, **fields: Any
) -> bootstrap_pb2.BootstrapBundle:
    """A bundle whose digest is right, unless ``fields`` sets ``sha256``; other ``fields`` replace the defaults."""
    defaults: dict[str, Any] = {
        "format_version": 1,
        "revision": REVISION,
        "config_json": json.dumps({"runtime": RUNTIME} if config is None else config).encode(),
        "agent_card_json": json.dumps({"name": "wfo-search"} if card is None else card).encode(),
    }
    bundle = bootstrap_pb2.BootstrapBundle(**(defaults | fields))
    if not bundle.sha256:
        bundle.sha256 = bundle_digest(bundle)
    return bundle


def make_descriptor(bundle: bootstrap_pb2.BootstrapBundle, url: str = OFFLINE_URL, **overrides: Any) -> str:
    return json.dumps(
        {
            "format_version": 1,
            "revision": bundle.revision,
            "sha256": bundle.sha256,
            "control_plane_url": url,
        }
        | overrides
    )


def cache(directory: Path, bundle: bootstrap_pb2.BootstrapBundle) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "bundle.pb").write_bytes(bundle.SerializeToString())


class FakeClock:
    """A monotonic clock that only moves when the loader sleeps, recording each sleep."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_bundle_digest_matches_kagents_vector() -> None:
    bundle = bootstrap_pb2.BootstrapBundle(
        format_version=1,
        revision="a" * 64,
        config_json='{"instruction":"hello 日"}'.encode(),
        agent_card_json=b'{"name":"agent"}',
    )

    assert bundle_digest(bundle) == "d39f35c188017006ad4295ac1f271aee37f0ee64302247e8263dddcbf7737a08"


@pytest.mark.parametrize(
    ("url", "valid"),
    [
        pytest.param("http://controller:8083", True, id="HTTP"),
        pytest.param("https://controller", True, id="HTTPS"),
        pytest.param("https://controller/", True, id="root path"),
        pytest.param("http://[::1]:8083", True, id="IPv6"),
        pytest.param("http://user:pass@controller", False, id="credentials"),
        pytest.param("https://user@controller", False, id="user"),
        pytest.param("http://controller/config", False, id="path"),
        pytest.param("http://controller?x=1", False, id="query"),
        pytest.param("http://controller#x", False, id="fragment"),
        pytest.param("http:///config", False, id="missing host"),
        pytest.param("ftp://controller", False, id="scheme"),
        pytest.param("controller:8083", False, id="relative"),
    ],
)
async def test_the_control_plane_url_is_checked_like_kagent_checks_it(tmp_path: Path, url: str, valid: bool) -> None:
    bundle = make_bundle()
    cache(tmp_path, bundle)

    if valid:
        assert (await load_bootstrap(make_descriptor(bundle, url), directory=tmp_path)).revision == REVISION
    else:
        with pytest.raises(ValueError):
            await load_bootstrap(make_descriptor(bundle, url), directory=tmp_path)


@pytest.mark.parametrize("raw", [pytest.param("not json", id="not json"), pytest.param("[]", id="not an object")])
async def test_a_malformed_descriptor_is_rejected(tmp_path: Path, raw: str) -> None:
    with pytest.raises(ValueError):
        await load_bootstrap(raw, directory=tmp_path)


@pytest.mark.parametrize(
    ("bundle_fields", "descriptor_overrides", "message"),
    [
        pytest.param({}, {"format_version": 2}, "invalid bootstrap descriptor", id="descriptor-format-version"),
        pytest.param(
            {}, {"format_version": True}, "invalid bootstrap descriptor", id="descriptor-format-version-is-a-boolean"
        ),
        pytest.param({}, {"revision": "A" * 64}, "invalid bootstrap descriptor", id="revision-uppercase"),
        pytest.param({}, {"revision": "a" * 63}, "invalid bootstrap descriptor", id="revision-too-short"),
        pytest.param({}, {"revision": "g" * 64}, "invalid bootstrap descriptor", id="revision-not-hex"),
        pytest.param({}, {"sha256": "b" * 63}, "invalid bootstrap descriptor", id="descriptor-digest-malformed"),
        pytest.param({}, {"control_plane_url": "http://user:pass@localhost:1"}, "userinfo", id="url-with-userinfo"),
        pytest.param({}, {"sha256": "b" * 64}, "digest mismatch", id="descriptor-digest-differs-from-the-bundles"),
        pytest.param(
            {}, {"revision": OTHER_REVISION}, "revision mismatch", id="descriptor-revision-differs-from-the-bundles"
        ),
        pytest.param({"format_version": 2}, {}, "invalid bootstrap bundle", id="bundle-format-version"),
        pytest.param({"sha256": "b" * 64}, {}, "digest mismatch", id="bundle-digest-mismatch"),
        pytest.param(
            {"revision": "A" * 64}, {"revision": REVISION}, "invalid bootstrap bundle", id="bundle-revision-not-hex"
        ),
        pytest.param({"config_json": b"not json"}, {}, "Expecting value", id="bundle-config-not-json"),
        pytest.param(
            {"config": {"pad": "x" * MAX_PAYLOAD_BYTES}}, {}, "exceed size limit", id="payload-over-the-limit"
        ),
    ],
)
async def test_a_descriptor_or_fetched_bundle_that_does_not_verify_is_rejected(
    tmp_path: Path, bundle_fields: dict[str, Any], descriptor_overrides: dict[str, Any], message: str
) -> None:
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle(**bundle_fields)
        descriptor = make_descriptor(fake.bundle, url, **descriptor_overrides)

        with pytest.raises(ValueError, match=message):
            await load_bootstrap(descriptor, directory=tmp_path / "bootstrap")

    assert not (tmp_path / "bootstrap" / "bundle.pb").exists()


def arrange_directory_symlink(tmp_path: Path, directory: Path) -> None:
    (tmp_path / "elsewhere").mkdir()
    directory.symlink_to(tmp_path / "elsewhere")


def arrange_bundle_symlink(tmp_path: Path, directory: Path) -> None:
    cache(tmp_path / "elsewhere", make_bundle())
    directory.mkdir()
    (directory / "bundle.pb").symlink_to(tmp_path / "elsewhere" / "bundle.pb")


def arrange_bundle_directory(tmp_path: Path, directory: Path) -> None:
    (directory / "bundle.pb").mkdir(parents=True)


@pytest.mark.parametrize(
    ("arrange", "message"),
    [
        pytest.param(arrange_directory_symlink, "storage path", id="directory-is-a-symlink"),
        pytest.param(arrange_bundle_symlink, "storage path", id="bundle-is-a-symlink"),
        pytest.param(arrange_bundle_directory, "durable bootstrap file", id="bundle-is-not-a-regular-file"),
    ],
)
async def test_an_unsafe_storage_path_is_rejected_before_any_fetch(
    tmp_path: Path, arrange: Callable[[Path, Path], None], message: str
) -> None:
    directory = tmp_path / "bootstrap"
    arrange(tmp_path, directory)
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle()

        with pytest.raises(ValueError, match=message):
            await load_bootstrap(make_descriptor(fake.bundle, url), directory=directory)

    assert fake.calls == []


async def test_a_matching_cached_bundle_is_used_without_a_fetch(tmp_path: Path) -> None:
    cached = make_bundle(config={"runtime": RUNTIME | {"name": "cached"}})
    cache(tmp_path, cached)
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle(config={"runtime": RUNTIME | {"name": "fetched"}})

        bootstrap = await load_bootstrap(make_descriptor(cached, url), directory=tmp_path)

    assert (bootstrap.runtime.name, bootstrap.revision) == ("cached", REVISION)
    assert fake.calls == []


async def test_a_cached_bundle_of_another_revision_is_replaced_by_a_fetch(tmp_path: Path) -> None:
    cache(tmp_path, make_bundle(revision=OTHER_REVISION, config={"runtime": RUNTIME | {"name": "old"}}))
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle(config={"runtime": RUNTIME | {"name": "new"}})

        bootstrap = await load_bootstrap(make_descriptor(fake.bundle, url), directory=tmp_path)

    assert (bootstrap.runtime.name, bootstrap.revision) == ("new", REVISION)
    assert len(fake.calls) == 1
    assert bootstrap_pb2.BootstrapBundle.FromString((tmp_path / "bundle.pb").read_bytes()) == fake.bundle


def undecodable(directory: Path) -> None:
    (directory / "bundle.pb").write_bytes(b"\xff\xff\xff\xff")


def oversized(directory: Path) -> None:
    (directory / "bundle.pb").write_bytes(b"\x00" * (MAX_BUNDLE_BYTES + 1))


def wrong_digest(directory: Path) -> None:
    cache(directory, make_bundle(sha256="b" * 64))


def other_revision_wrong_digest(directory: Path) -> None:
    cache(directory, make_bundle(revision=OTHER_REVISION, sha256="b" * 64))


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        pytest.param(undecodable, "corrupt", id="undecodable"),
        pytest.param(oversized, "exceeds size limit", id="over-the-size-limit"),
        pytest.param(wrong_digest, "digest mismatch", id="digest-mismatch"),
        pytest.param(other_revision_wrong_digest, "digest mismatch", id="another-revision-with-a-digest-mismatch"),
    ],
)
async def test_a_corrupt_cached_bundle_is_fatal(tmp_path: Path, corrupt: Callable[[Path], None], message: str) -> None:
    tmp_path.mkdir(exist_ok=True)
    corrupt(tmp_path)
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle()

        with pytest.raises(ValueError, match=message):
            await load_bootstrap(make_descriptor(fake.bundle, url), directory=tmp_path)

    assert fake.calls == []


async def test_a_cached_bundle_whose_digest_the_descriptor_does_not_pin_is_fatal(tmp_path: Path) -> None:
    bundle = make_bundle()
    cache(tmp_path, bundle)

    with pytest.raises(ValueError, match="digest mismatch"):
        await load_bootstrap(make_descriptor(bundle, sha256="b" * 64), directory=tmp_path)


async def test_a_missing_bundle_is_fetched_verified_and_saved_once(tmp_path: Path) -> None:
    directory = tmp_path / "state" / "bootstrap"
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle()
        descriptor = make_descriptor(fake.bundle, url)

        first = await load_bootstrap(descriptor, directory=directory)
        second = await load_bootstrap(descriptor, directory=directory)

    assert first == second
    assert fake.metadata == [AUTHORIZATION]
    assert sorted(path.name for path in directory.iterdir()) == ["bundle.pb"]
    assert (directory / "bundle.pb").read_bytes() == fake.bundle.SerializeToString()


@pytest.mark.parametrize(
    "code", [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED], ids=lambda code: code.name
)
async def test_a_transient_fetch_error_is_retried_after_a_jittered_wait(tmp_path: Path, code: grpc.StatusCode) -> None:
    clock = FakeClock()
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle()
        fake.fail(code, times=2)

        await load_bootstrap(
            make_descriptor(fake.bundle, url), directory=tmp_path, clock=clock, sleep=clock.sleep, jitter=lambda: 0.2
        )

    assert len(fake.calls) == 3
    assert clock.sleeps == [0.2, 0.2]


async def test_transient_fetch_errors_are_retried_until_the_deadline(tmp_path: Path) -> None:
    clock = FakeClock()
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle()
        fake.fail(grpc.StatusCode.UNAVAILABLE, times=100)

        with pytest.raises(TimeoutError):
            await load_bootstrap(
                make_descriptor(fake.bundle, url),
                directory=tmp_path,
                clock=clock,
                sleep=clock.sleep,
                jitter=lambda: 6.0,
            )

    # 20 s budget: the last wait is cut to what remains, then the deadline has passed.
    assert clock.sleeps == [6.0, 6.0, 6.0, 2.0]
    assert len(fake.calls) == 4
    assert not (tmp_path / "bundle.pb").exists()


@pytest.mark.parametrize(
    "code",
    [grpc.StatusCode.PERMISSION_DENIED, grpc.StatusCode.NOT_FOUND, grpc.StatusCode.INTERNAL],
    ids=lambda code: code.name,
)
async def test_any_other_fetch_error_is_raised_without_a_retry(tmp_path: Path, code: grpc.StatusCode) -> None:
    clock = FakeClock()
    async with fake_bootstrap() as (url, fake):
        fake.bundle = make_bundle()
        fake.fail(code)

        with pytest.raises(grpc.aio.AioRpcError) as raised:
            await load_bootstrap(make_descriptor(fake.bundle, url), directory=tmp_path, clock=clock, sleep=clock.sleep)

    assert raised.value.code() == code
    assert len(fake.calls) == 1
    assert clock.sleeps == []


def camel(name: str) -> str:
    first, *rest = name.split("_")
    return first + "".join(part.title() for part in rest)


RUNTIME_FIELDS: dict[str, Any] = {
    "control_plane_url": "http://controller:8083",
    "gateway_url": "http://gateway:8084",
    "name": "wfo-search",
    "namespace": "troubleshooting",
    "log_level": "debug",
    "port": 8080,
    # ProtoJSON writes a 64-bit integer as a string.
    "max_content_length": "1048576",
    "token_propagation": {"enabled": True},
    # Fields this loader does not know are ignored.
    "host": "[::]",
    "future_field": {"anything": 1},
}


@pytest.mark.parametrize(
    "spell",
    [pytest.param(lambda name: name, id="snake_case"), pytest.param(camel, id="camelCase")],
)
async def test_runtime_settings_read_both_spellings(tmp_path: Path, spell: Callable[[str], str]) -> None:
    runtime = {spell(name): value for name, value in RUNTIME_FIELDS.items()}
    bundle = make_bundle(config={"runtime": runtime, "instruction": "ignored"})
    cache(tmp_path, bundle)

    bootstrap = await load_bootstrap(make_descriptor(bundle), directory=tmp_path)

    assert bootstrap.runtime == RuntimeSettings(
        control_plane_url="http://controller:8083",
        gateway_url="http://gateway:8084",
        name="wfo-search",
        namespace="troubleshooting",
        log_level="debug",
        port=8080,
        max_content_length=1048576,
        token_propagation_enabled=True,
    )


async def test_runtime_settings_default_what_the_bundle_leaves_out(tmp_path: Path) -> None:
    bundle = make_bundle(config={"runtime": {"name": "wfo-search"}})
    cache(tmp_path, bundle)

    bootstrap = await load_bootstrap(make_descriptor(bundle), directory=tmp_path)

    assert bootstrap.runtime == RuntimeSettings(
        control_plane_url="",
        gateway_url="",
        name="wfo-search",
        namespace="",
        log_level="info",
        port=80,
        max_content_length=0,
        token_propagation_enabled=False,
    )


async def test_the_agent_card_is_parsed_from_agent_card_json(tmp_path: Path) -> None:
    card = {
        "name": "wfo-search",
        "description": "Searches the Workflow Orchestrator",
        "version": "1.0.0",
        "skills": [{"id": "search", "name": "Search", "description": "Find subscriptions", "tags": ["wfo"]}],
        "someFieldFromANewerController": True,
    }
    bundle = make_bundle(card=card)
    cache(tmp_path, bundle)

    bootstrap: Bootstrap = await load_bootstrap(make_descriptor(bundle), directory=tmp_path)

    assert bootstrap.agent_card.name == "wfo-search"
    assert bootstrap.agent_card.description == "Searches the Workflow Orchestrator"
    assert [(skill.id, list(skill.tags)) for skill in bootstrap.agent_card.skills] == [("search", ["wfo"])]
