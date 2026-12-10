"""Tests for the substrate lifespan and app: startup checks, a served turn, and the shutdown sequence.

Each app runs its lifespan for real on ephemeral local ports, with the bootstrap bundle cached in a temporary data
directory and the task store persisting through :class:`tests.substrate_fakes.FakeTaskStoreService`.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
import importlib.util
import json
import re
import signal
import stat
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import grpc
import httpx
import pytest
from a2a.types import a2a_pb2, a2a_pb2_grpc
from fastapi import FastAPI
from orchestrator.core.db import WrappedDatabase
from pydantic import SecretStr
from structlog.testing import capture_logs

from orchestrator_agent.settings import agent_settings
from orchestrator_agent.substrate import lifespan as lifespan_module
from orchestrator_agent.substrate.bootstrap import bundle_digest
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.env import IDLE_TIMEOUT_ENV
from orchestrator_agent.substrate.lifespan import BOOTSTRAP_ENV, cancel_on_second_sigterm, create_substrate_app
from orchestrator_agent.substrate.runtime import SubstrateRuntime
from orchestrator_agent.substrate.stubs import bootstrap_pb2
from orchestrator_agent.substrate.task_store import KAgentTaskStore
from tests.substrate_fakes import (
    EchoExecutor,
    FakeTaskStoreService,
    fake_controller,
    send_request,
    within,
    yield_to_the_loop,
)

SESSION_ID = str(uuid4())
LOOPBACK = "127.0.0.1"
REVISION = "c" * 64
CARD = {"name": "wfo-search", "description": "Searches the orchestrator.", "version": "1.0.0"}
RUNNING_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
HAS_UVLOOP = importlib.util.find_spec("uvloop") is not None


def new_uvloop() -> asyncio.AbstractEventLoop:
    import uvloop

    loop: asyncio.AbstractEventLoop = uvloop.new_event_loop()
    return loop


def runtime_config(control_plane_url: str, overrides: dict[str, str] | None = None) -> dict[str, Any]:
    return {
        "control_plane_url": control_plane_url,
        "gateway_url": "http://gateway:8084",
        "name": "wfo-search",
        "namespace": "troubleshooting",
    } | (overrides or {})


def provide_bootstrap(monkeypatch: pytest.MonkeyPatch, data_dir: Path, runtime: dict[str, Any]) -> None:
    """Cache a bundle with ``runtime`` in the data directory and point ``KAGENT_BOOTSTRAP_JSON`` at it."""
    bundle = bootstrap_pb2.BootstrapBundle(
        format_version=1,
        revision=REVISION,
        config_json=json.dumps({"runtime": runtime}).encode(),
        agent_card_json=json.dumps(CARD).encode(),
    )
    bundle.sha256 = bundle_digest(bundle)
    directory = data_dir / "kagent" / "bootstrap"
    directory.mkdir(parents=True)
    (directory / "bundle.pb").write_bytes(bundle.SerializeToString())
    descriptor = {
        "format_version": 1,
        "revision": REVISION,
        "sha256": bundle.sha256,
        "control_plane_url": "http://controller:8083",
    }
    monkeypatch.setenv(BOOTSTRAP_ENV, json.dumps(descriptor))


class Recorder:
    """What the lifespan does to the store, runtime, client and SIGTERM, in order; and a drain it controls."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.callbacks: list[Callable[[], None]] = []
        self.drain_blocks = False
        self.drain_cancels_itself = False
        self.drain_started = asyncio.Event()
        self.drain_cancelled = False
        self.registration_error: Exception | None = None

    async def drain(self) -> None:
        self.events.append("drain")
        self.drain_started.set()
        if self.drain_cancels_itself:
            raise asyncio.CancelledError
        if not self.drain_blocks:
            return
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.drain_cancelled = True
            raise

    @contextmanager
    def registrar(self, callback: Callable[[], None]) -> Iterator[None]:
        """A fake ``on_second_sigterm``: the test fires ``callbacks`` itself; ``registration_error`` fails entering."""
        if self.registration_error is not None:
            raise self.registration_error
        self.callbacks.append(callback)
        self.events.append("sigterm handler registered")
        try:
            yield
        finally:
            self.events.append("sigterm handler removed")


@pytest.fixture(autouse=True)
def no_idle_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(IDLE_TIMEOUT_ENV, raising=False)


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setattr(agent_settings, "SUBSTRATE_DATA_DIR", path)
    return path


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    path = tmp_path / "name"
    path.write_text(f"session-{SESSION_ID}\n")
    return path


@pytest.fixture
async def fake(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeTaskStoreService]:
    """A fake controller the cached bootstrap points the runtime at.

    It refuses the drain's idle report for good, so a shutdown running the real drain returns instead of waiting for a
    suspension that never comes.
    """
    async with fake_controller() as (client, service):
        provide_bootstrap(monkeypatch, data_dir, runtime_config(f"http://{client.target}"))
        service.fail("ReportIdle", grpc.StatusCode.NOT_FOUND)
        yield service


@pytest.fixture
def make_app(identity: Path) -> Callable[..., FastAPI]:
    def build(**options: Any) -> FastAPI:
        return create_substrate_app(
            lambda _bootstrap: EchoExecutor(),
            title="substrate test",
            address=f"{LOOPBACK}:0",
            readiness_port=0,
            identity_path=identity,
            **options,
        )

    return build


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    """Record the lifespan's store, runtime and client, with the runtime's drain replaced by ``Recorder.drain``."""
    recorder = Recorder()

    class RecordingStore(KAgentTaskStore):
        def enable_idle_reporting(self, timeout: float, **kwargs: Any) -> Any:
            recorder.events.append(f"idle reporting {timeout}")
            return super().enable_idle_reporting(timeout, **kwargs)

    class RecordingRuntime(SubstrateRuntime):
        async def __aenter__(self) -> SubstrateRuntime:
            recorder.events.append("runtime enter")
            return await super().__aenter__()

        async def __aexit__(self, *exc: object) -> None:
            await super().__aexit__(*exc)
            recorder.events.append("runtime exit")

        async def drain_until_suspended(self) -> None:
            await recorder.drain()

    class RecordingClient(ControllerClient):
        async def aclose(self) -> None:
            await super().aclose()
            recorder.events.append("client close")

    monkeypatch.setattr(lifespan_module, "KAgentTaskStore", RecordingStore)
    monkeypatch.setattr(lifespan_module, "SubstrateRuntime", RecordingRuntime)
    monkeypatch.setattr(lifespan_module, "ControllerClient", RecordingClient)
    return recorder


def runtime_of(app: FastAPI) -> SubstrateRuntime:
    runtime: SubstrateRuntime = app.state.substrate_runtime
    return runtime


def a2a_channel(app: FastAPI) -> grpc.aio.Channel:
    return grpc.aio.insecure_channel(f"{LOOPBACK}:{runtime_of(app).grpc_port}")


def read_only_directory(tmp_path: Path) -> Path:
    path = tmp_path / "read-only"
    path.mkdir()
    path.chmod(stat.S_IRUSR | stat.S_IXUSR)
    return path


@pytest.mark.parametrize(
    "make_path",
    [
        pytest.param(lambda tmp_path: tmp_path / "missing", id="missing"),
        pytest.param(
            read_only_directory,
            id="read-only",
            marks=pytest.mark.skipif(RUNNING_AS_ROOT, reason="root may write to a read-only directory"),
        ),
    ],
)
async def test_startup_fails_without_a_writable_data_dir(
    make_app: Callable[..., FastAPI],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_path: Callable[[Path], Path],
) -> None:
    path = make_path(tmp_path)
    monkeypatch.setattr(agent_settings, "SUBSTRATE_DATA_DIR", path)
    app = make_app()

    try:
        with pytest.raises(RuntimeError, match=re.escape(str(path))):
            async with app.router.lifespan_context(app):
                pass
    finally:
        if path.exists():
            path.chmod(stat.S_IRWXU)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="unset"),
        pytest.param("", id="empty"),
        pytest.param("  ", id="blank"),
    ],
)
async def test_startup_fails_without_the_bootstrap_variable(
    make_app: Callable[..., FastAPI], data_dir: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(BOOTSTRAP_ENV, raising=False)
    else:
        monkeypatch.setenv(BOOTSTRAP_ENV, value)
    app = make_app()

    with pytest.raises(RuntimeError, match=BOOTSTRAP_ENV):
        async with app.router.lifespan_context(app):
            pass


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("control_plane_url", id="control-plane-url"),
        pytest.param("name", id="name"),
        pytest.param("namespace", id="namespace"),
    ],
)
async def test_startup_fails_with_an_empty_runtime_string(
    make_app: Callable[..., FastAPI], data_dir: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    provide_bootstrap(monkeypatch, data_dir, runtime_config("http://controller:8083", {field: ""}))
    app = make_app()

    with pytest.raises(RuntimeError, match=field):
        async with app.router.lifespan_context(app):
            pass


async def test_health_needs_no_database(make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_settings, "DATABASE_URI", SecretStr("postgresql://nobody@127.0.0.1:1/unreachable"))

    def no_database(self: WrappedDatabase, attr: str) -> Any:
        raise AssertionError(f"the health check used the database ({attr})")

    monkeypatch.setattr(WrappedDatabase, "__getattr__", no_database)
    app = make_app()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert {getattr(route, "path", None) for route in app.routes} == {"/health"}
    assert app.user_middleware == []


async def test_the_app_serves_a_turn_over_grpc_with_a_fake_controller(
    make_app: Callable[..., FastAPI], fake: FakeTaskStoreService
) -> None:
    app = make_app()

    async with app.router.lifespan_context(app), a2a_channel(app) as channel:
        response = await a2a_pb2_grpc.A2AServiceStub(channel).SendMessage(send_request("ping"), timeout=5.0)

    assert response.task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert response.task.status.message.parts[0].text == "ping"
    assert ("SettleTask", response.task.id, fake.tasks[response.task.id][1]) in fake.calls
    # The shutdown drained and asked to be suspended.
    assert fake.calls[-1] == ("ReportIdle",)


@pytest.mark.parametrize(
    ("langfuse", "otel", "warned"),
    [
        pytest.param(False, False, False, id="no-tracing-asked"),
        pytest.param(True, False, True, id="langfuse"),
        pytest.param(False, True, True, id="otel"),
        pytest.param(True, True, True, id="both-one-warning"),
    ],
)
async def test_startup_warns_once_that_tracing_is_not_set_up(
    make_app: Callable[..., FastAPI],
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
    langfuse: bool,
    otel: bool,
    warned: bool,
) -> None:
    monkeypatch.setattr(agent_settings, "LANGFUSE_ENABLED", langfuse)
    monkeypatch.setattr(agent_settings, "OTEL_ENABLED", otel)
    app = make_app()

    with capture_logs() as logs:
        async with app.router.lifespan_context(app):
            pass

    warnings = [log for log in logs if log["event"] == "tracing is not set up in substrate mode"]
    assert [log["log_level"] for log in warnings] == (["warning"] if warned else [])


async def test_the_extended_agent_card_is_served(make_app: Callable[..., FastAPI], fake: FakeTaskStoreService) -> None:
    app = make_app()

    async with app.router.lifespan_context(app), a2a_channel(app) as channel:
        card = await a2a_pb2_grpc.A2AServiceStub(channel).GetExtendedAgentCard(
            a2a_pb2.GetExtendedAgentCardRequest(), timeout=5.0
        )

    assert card.name == CARD["name"]
    assert card.capabilities.extended_agent_card


@pytest.mark.parametrize(
    ("timeout", "expected"),
    [
        pytest.param("300s", ["idle reporting 300.0", "runtime enter"], id="set"),
        pytest.param(None, ["runtime enter"], id="unset"),
    ],
)
async def test_idle_reporting_is_enabled_before_serving_only_when_the_idle_timeout_is_set(
    make_app: Callable[..., FastAPI],
    fake: FakeTaskStoreService,
    recorder: Recorder,
    monkeypatch: pytest.MonkeyPatch,
    timeout: str | None,
    expected: list[str],
) -> None:
    if timeout is not None:
        monkeypatch.setenv(IDLE_TIMEOUT_ENV, timeout)
    app = make_app(on_second_sigterm=recorder.registrar)

    async with app.router.lifespan_context(app):
        started = list(recorder.events)

    assert started == expected


async def test_shutdown_drains_then_exits_the_runtime_then_closes_the_client(
    make_app: Callable[..., FastAPI], fake: FakeTaskStoreService, recorder: Recorder
) -> None:
    app = make_app(on_second_sigterm=recorder.registrar)

    async with app.router.lifespan_context(app):
        recorder.events.clear()

    assert recorder.events == [
        "sigterm handler registered",
        "drain",
        "sigterm handler removed",
        "runtime exit",
        "client close",
    ]


@pytest.mark.parametrize(
    "second_sigterm",
    [
        pytest.param(True, id="second-sigterm"),
        pytest.param(False, id="drain-returns"),
    ],
)
async def test_a_second_sigterm_cancels_the_drain(
    make_app: Callable[..., FastAPI], fake: FakeTaskStoreService, recorder: Recorder, second_sigterm: bool
) -> None:
    recorder.drain_blocks = second_sigterm
    app = make_app(on_second_sigterm=recorder.registrar)
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()

    exiting = asyncio.create_task(lifespan.__aexit__(None, None, None))
    await within(recorder.drain_started.wait())
    if second_sigterm:
        assert not exiting.done()
        recorder.callbacks[0]()
    await within(exiting)

    assert recorder.drain_cancelled == second_sigterm
    assert len(recorder.callbacks) == 1
    assert recorder.events[-4:] == ["drain", "sigterm handler removed", "runtime exit", "client close"]


async def test_cancelling_the_shutdown_is_not_absorbed_and_still_tears_down(
    make_app: Callable[..., FastAPI], fake: FakeTaskStoreService, recorder: Recorder
) -> None:
    recorder.drain_blocks = True
    app = make_app(on_second_sigterm=recorder.registrar)
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()

    exiting = asyncio.create_task(lifespan.__aexit__(None, None, None))
    await within(recorder.drain_started.wait())
    exiting.cancel()

    with pytest.raises(asyncio.CancelledError):
        await within(exiting)
    assert recorder.drain_cancelled
    assert recorder.events[-3:] == ["sigterm handler removed", "runtime exit", "client close"]


async def test_the_sigterm_registrar_calls_back_on_sigterm_and_restores_the_previous_handler() -> None:
    original = signal.getsignal(signal.SIGTERM)
    received: list[int] = []

    def previous(signum: int, frame: object) -> None:
        received.append(signum)

    signal.signal(signal.SIGTERM, previous)
    called = asyncio.Event()
    try:
        with cancel_on_second_sigterm(called.set):
            assert signal.getsignal(signal.SIGTERM) is not previous
            signal.raise_signal(signal.SIGTERM)
            await within(called.wait())
        restored = signal.getsignal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, original)

    assert restored is previous
    assert received == []


@pytest.mark.parametrize(
    "new_loop",
    [
        pytest.param(asyncio.new_event_loop, id="asyncio"),
        pytest.param(new_uvloop, id="uvloop", marks=pytest.mark.skipif(not HAS_UVLOOP, reason="uvloop not installed")),
    ],
)
async def test_the_sigterm_registrar_does_nothing_off_the_main_thread(
    new_loop: Callable[[], asyncio.AbstractEventLoop],
) -> None:
    original = signal.getsignal(signal.SIGTERM)

    async def register() -> None:
        with cancel_on_second_sigterm(lambda: None):
            pass

    def run_off_the_main_thread() -> None:
        loop = new_loop()
        try:
            loop.run_until_complete(register())
        finally:
            loop.close()

    await asyncio.to_thread(run_off_the_main_thread)

    assert signal.getsignal(signal.SIGTERM) is original


async def test_the_sigterm_registrar_restores_the_previous_handler_when_removing_its_own_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = signal.getsignal(signal.SIGTERM)
    loop = asyncio.get_running_loop()

    def previous(signum: int, frame: object) -> None:
        return None

    def failing_remove(sig: int) -> bool:
        raise RuntimeError("remove failed")

    signal.signal(signal.SIGTERM, previous)
    try:
        monkeypatch.setattr(loop, "remove_signal_handler", failing_remove)
        with pytest.raises(RuntimeError, match="remove failed"), cancel_on_second_sigterm(lambda: None):
            pass
        restored = signal.getsignal(signal.SIGTERM)
    finally:
        monkeypatch.undo()
        loop.remove_signal_handler(signal.SIGTERM)
        signal.signal(signal.SIGTERM, original)

    assert restored is previous


async def test_a_failing_sigterm_registration_never_starts_the_drain_and_still_tears_down(
    make_app: Callable[..., FastAPI], fake: FakeTaskStoreService, recorder: Recorder
) -> None:
    recorder.drain_blocks = True
    recorder.registration_error = ValueError("cannot register")
    app = make_app(on_second_sigterm=recorder.registrar)
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()

    with pytest.raises(ValueError, match="cannot register"):
        await within(lifespan.__aexit__(None, None, None))
    await yield_to_the_loop()

    assert not recorder.drain_started.is_set()
    assert recorder.events[-2:] == ["runtime exit", "client close"]


async def test_a_drain_cancelled_by_anything_but_the_second_sigterm_is_not_absorbed(
    make_app: Callable[..., FastAPI], fake: FakeTaskStoreService, recorder: Recorder
) -> None:
    recorder.drain_cancels_itself = True
    app = make_app(on_second_sigterm=recorder.registrar)
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()

    with pytest.raises(asyncio.CancelledError):
        await within(lifespan.__aexit__(None, None, None))

    assert recorder.events[-4:] == ["drain", "sigterm handler removed", "runtime exit", "client close"]
