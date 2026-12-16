"""Tests for a substrate runtime's lifecycle: idle reporting, and the drain after SIGTERM.

The store reports through :class:`tests.substrate_fakes.FakeTaskStoreService` on a real local gRPC server. Idle timers
and report back-offs sleep on a :class:`FakeClock`, so no test waits for real time.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

import grpc
import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.types import a2a_pb2
from grpc_health.v1 import health_pb2

from orchestrator_agent.substrate.bootstrap import RuntimeSettings
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.env import (
    DEFAULT_DRAIN_TIMEOUT_SECONDS,
    DRAIN_TIMEOUT_ENV,
    IDLE_TIMEOUT_ENV,
    drain_timeout_seconds,
    idle_timeout_seconds,
)
from orchestrator_agent.substrate.executor import RUNTIME_DRAIN_ABORTED_MESSAGE
from orchestrator_agent.substrate.handler import SubstrateRequestHandler
from orchestrator_agent.substrate.idle import IdleMonitor
from orchestrator_agent.substrate.runtime import A2A_SERVICE_NAME, SubstrateRuntime
from orchestrator_agent.substrate.task_store import KAgentTaskStore
from tests.substrate_fakes import (
    FakeTaskStoreService,
    ScriptedExecutor,
    fake_controller,
    send_request,
    status,
    until,
    within,
    yield_to_the_loop,
)

SESSION_ID = str(uuid4())
IDLE_TIMEOUT = 300.0
CARD = a2a_pb2.AgentCard(
    name="test-agent",
    description="A scripted agent.",
    version="1.0.0",
    capabilities=a2a_pb2.AgentCapabilities(streaming=True),
)
RUNTIME = RuntimeSettings(
    control_plane_url="http://controller:8083", gateway_url="http://gateway:8084", name="wfo", namespace="ns"
)
LOOPBACK = "127.0.0.1"
RETRY_CODES = [
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.ABORTED,
    grpc.StatusCode.FAILED_PRECONDITION,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
    grpc.StatusCode.CANCELLED,
    grpc.StatusCode.INTERNAL,
    grpc.StatusCode.UNKNOWN,
    grpc.StatusCode.UNIMPLEMENTED,
]
# The session is gone or not this runtime's: expected, and final. Any code in neither list stops reporting too.
TERMINAL_CODES = [grpc.StatusCode.NOT_FOUND, grpc.StatusCode.PERMISSION_DENIED, grpc.StatusCode.INVALID_ARGUMENT]


class FakeClock:
    """A ``sleep`` that lasts until the test wakes it, with a record of the sleeps begun.

    A sleep that was cancelled (a timer was disarmed) is no countdown any more, so ``next_sleep`` and ``asleep`` leave
    it out.
    """

    def __init__(self) -> None:
        self._begun: list[tuple[float, asyncio.Future[None]]] = []

    async def sleep(self, delay: float) -> None:
        wake: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._begun.append((delay, wake))
        await wake

    def _counting_down(self) -> list[tuple[float, asyncio.Future[None]]]:
        return [(delay, wake) for delay, wake in self._begun if not wake.cancelled()]

    async def next_sleep(self) -> tuple[float, asyncio.Future[None]]:
        """The delay and the wake-up of the next sleep begun, waiting for it if none is pending."""
        await until(lambda: bool(self._counting_down()))
        begun = self._counting_down()[0]
        self._begun.remove(begun)
        return begun

    def asleep(self) -> bool:
        """Whether a sleep was begun that ``next_sleep`` has not returned yet and that was not cancelled."""
        return bool(self._counting_down())

    async def wake_next(self) -> float:
        """Wake the next sleep begun, and return its delay."""
        delay, wake = await self.next_sleep()
        wake.set_result(None)
        return delay


class ReportNowSpy:
    """Notes each call of ``monitor.report_now`` as it starts, and the answer of the first as it ends."""

    def __init__(self, monitor: IdleMonitor, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        self.answer: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        report_now = monitor.report_now

        async def spy() -> bool:
            self.calls += 1
            accepted = await report_now()
            if not self.answer.done():
                self.answer.set_result(accepted)
            return accepted

        monkeypatch.setattr(monitor, "report_now", spy)


def report_calls(fake: FakeTaskStoreService) -> list[Any]:
    return [request for call, request in zip(fake.calls, fake.requests, strict=True) if call[0] == "ReportIdle"]


async def probe(port: int) -> bytes:
    """Send a readiness probe and return the answer."""
    reader, writer = await within(asyncio.open_connection(LOOPBACK, port))
    try:
        writer.write(b"GET /readyz HTTP/1.1\r\n\r\n")
        await writer.drain()
        return await within(reader.read())
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    path = tmp_path / "name"
    path.write_text(f"session-{SESSION_ID}\n")
    return path


@pytest.fixture
async def controller() -> AsyncIterator[tuple[ControllerClient, FakeTaskStoreService]]:
    async with fake_controller() as pair:
        yield pair


@pytest.fixture
def fake(controller: tuple[ControllerClient, FakeTaskStoreService]) -> FakeTaskStoreService:
    return controller[1]


@pytest.fixture
def store(controller: tuple[ControllerClient, FakeTaskStoreService], identity: Path) -> KAgentTaskStore:
    return KAgentTaskStore(controller[0], identity)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def idle(store: KAgentTaskStore, clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> IdleMonitor:
    """Idle reporting after ``IDLE_TIMEOUT``, on the fake clock, with back-offs at the bottom of their jitter.

    The monitor is given the session identity directly. Through the store it is read in a thread, a hop that takes a
    number of loop steps depending on the machine, so a test could not tell a timer not armed yet from one that never
    will be. Without the hop, a timer begins its countdown on its first loop step. The store's own RPCs still read the
    identity file.
    """

    async def session_id() -> str:
        return SESSION_ID

    with monkeypatch.context() as patch:
        patch.setattr(store, "_session_id", session_id)  # the monitor keeps the one it is built with
        return store.enable_idle_reporting(IDLE_TIMEOUT, sleep=clock.sleep, jitter=lambda: 0.0)


@pytest.fixture
async def serve(store: KAgentTaskStore) -> AsyncIterator[Callable[[AgentExecutor], SubstrateRequestHandler]]:
    """Build handlers over ``store``; each is closed, with the store's idle timer, before the controller stops."""
    handlers: list[SubstrateRequestHandler] = []

    def build(executor: AgentExecutor) -> SubstrateRequestHandler:
        handler = SubstrateRequestHandler(agent_executor=executor, task_store=store, agent_card=CARD)
        handlers.append(handler)
        return handler

    yield build
    await asyncio.gather(*(handler.aclose() for handler in handlers))
    await store.idle.aclose()


def runtime_of(handler: SubstrateRequestHandler) -> SubstrateRuntime:
    return SubstrateRuntime(handler, RUNTIME, address=f"{LOOPBACK}:0", readiness_port=0)


async def completes(context: RequestContext, events: EventQueue) -> None:
    await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))


def waits_for(release: asyncio.Event) -> Callable[[RequestContext, EventQueue], Awaitable[None]]:
    """A turn that reports WORKING, waits for ``release``, then completes."""

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await release.wait()
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    return script


async def start_a_turn(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService, release: asyncio.Event
) -> tuple[SubstrateRequestHandler, ScriptedExecutor, asyncio.Task[Any]]:
    """Send a turn that waits for ``release``, and return once it is running and persisted as WORKING."""
    executor = ScriptedExecutor(waits_for(release))
    handler = serve(executor)
    sending = asyncio.create_task(handler.on_message_send(send_request(), ServerCallContext()))
    await within(executor.started.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    return handler, executor, sending


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("300s", 300.0, id="seconds"),
        pytest.param("1m30s", 90.0, id="minutes-and-seconds"),
        pytest.param("2h", 7200.0, id="hours"),
        pytest.param("1.5s", 1.5, id="fraction"),
        pytest.param("abc", None, id="invalid"),
        pytest.param("", None, id="empty"),
        pytest.param("0s", None, id="zero-disables"),
    ],
)
def test_go_durations(monkeypatch: pytest.MonkeyPatch, value: str, expected: float | None) -> None:
    monkeypatch.setenv(IDLE_TIMEOUT_ENV, value)

    assert idle_timeout_seconds() == (pytest.approx(expected) if expected is not None else None)


def test_the_idle_timeout_is_disabled_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(IDLE_TIMEOUT_ENV, raising=False)

    assert idle_timeout_seconds() is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, 1200.0, id="unset-is-the-default"),
        pytest.param("90s", 90.0, id="valid"),
        pytest.param("abc", 1200.0, id="invalid-is-the-default"),
        pytest.param("0s", 1200.0, id="zero-is-the-default"),
        pytest.param("-5s", 1200.0, id="negative-is-the-default"),
    ],
)
def test_drain_timeout_default_and_invalid(monkeypatch: pytest.MonkeyPatch, value: str | None, expected: float) -> None:
    if value is None:
        monkeypatch.delenv(DRAIN_TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(DRAIN_TIMEOUT_ENV, value)

    assert drain_timeout_seconds() == expected
    assert DEFAULT_DRAIN_TIMEOUT_SECONDS == 1200.0


async def test_an_idle_runtime_reports_idle_after_the_timeout_and_a_probe_rearms_it(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    idle: IdleMonitor,
    clock: FakeClock,
    fake: FakeTaskStoreService,
) -> None:
    # No on_ready is given: the runtime wires its readiness probe to the store's idle monitor.
    async with runtime_of(serve(ScriptedExecutor(completes))) as runtime:
        await probe(runtime.readiness_port)
        delay, first_wake = await clock.next_sleep()
        assert delay == IDLE_TIMEOUT

        # A probe during the countdown starts a fresh one in place of the old.
        await probe(runtime.readiness_port)
        _, wake = await clock.next_sleep()
        assert first_wake.cancelled()
        assert report_calls(fake) == []

        wake.set_result(None)
        await within(fake.wait_for_call(lambda call: call[0] == "ReportIdle"))
        assert [request.session_id for request in report_calls(fake)] == [SESSION_ID]

        # Woken again, the runtime counts down again and reports again.
        await probe(runtime.readiness_port)
        delay, wake = await clock.next_sleep()
        assert delay == IDLE_TIMEOUT
        wake.set_result(None)
        await within(fake.wait_for_call(lambda call: call[0] == "ReportIdle" and len(report_calls(fake)) == 2))

    assert len(report_calls(fake)) == 2


async def test_work_pauses_the_idle_timer(idle: IdleMonitor, clock: FakeClock, fake: FakeTaskStoreService) -> None:
    await idle.on_ready()
    _, wake = await clock.next_sleep()

    first = idle.begin()
    second = idle.begin()
    assert wake.cancelled()  # a timer cancelled while it sleeps cancels its sleep at once

    first()
    await yield_to_the_loop()  # a countdown wrongly begun here would show on its first step
    assert not clock.asleep()  # other work still runs

    second()
    delay, wake = await clock.next_sleep()
    assert delay == IDLE_TIMEOUT
    wake.set_result(None)
    await within(fake.wait_for_call(lambda call: call[0] == "ReportIdle"))
    await idle.aclose()


@pytest.mark.parametrize(
    ("settle_while_later_work_runs", "rearmed"),
    [
        pytest.param(False, False, id="settled-turn-left-to-the-control-plane"),
        pytest.param(True, True, id="settlement-overtaken-by-later-work"),
    ],
)
async def test_a_settled_turn_leaves_suspension_to_the_control_plane(
    idle: IdleMonitor, clock: FakeClock, settle_while_later_work_runs: bool, rearmed: bool
) -> None:
    await idle.on_ready()
    await clock.next_sleep()

    turn = idle.begin()
    later = idle.begin() if settle_while_later_work_runs else None
    turn.settled()
    turn()
    if later is not None:
        later()

    if rearmed:
        delay, _ = await clock.next_sleep()
        assert delay == IDLE_TIMEOUT
    else:
        await yield_to_the_loop()  # a countdown wrongly begun here would show on its first step
        assert not clock.asleep()
    await idle.aclose()


async def complete_by_send(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> a2a_pb2.TaskState:
    result = await serve(ScriptedExecutor(completes)).on_message_send(send_request(), ServerCallContext())
    return result.status.state


async def complete_by_stream(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> a2a_pb2.TaskState:
    handler = serve(ScriptedExecutor(completes))
    events = [event async for event in handler.on_message_send_stream(send_request(), ServerCallContext())]
    return events[-1].status.state


async def cancel_a_running_turn(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> a2a_pb2.TaskState:
    handler, executor, sending = await start_a_turn(serve, fake, asyncio.Event())
    cancelled = await handler.on_cancel_task(a2a_pb2.CancelTaskRequest(id=executor.task_id), ServerCallContext())
    with suppress(asyncio.CancelledError):
        await sending
    await executor.stopped.wait()
    assert cancelled is not None
    return cancelled.status.state


@pytest.mark.parametrize(
    ("end_a_turn", "boundary"),
    [
        pytest.param(complete_by_send, a2a_pb2.TASK_STATE_COMPLETED, id="send"),
        pytest.param(complete_by_stream, a2a_pb2.TASK_STATE_COMPLETED, id="stream"),
        pytest.param(cancel_a_running_turn, a2a_pb2.TASK_STATE_CANCELED, id="cancel"),
    ],
)
async def test_a_turn_settled_through_the_handler_does_not_rearm_the_timer(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    idle: IdleMonitor,
    clock: FakeClock,
    fake: FakeTaskStoreService,
    end_a_turn: Callable[
        [Callable[[AgentExecutor], SubstrateRequestHandler], FakeTaskStoreService], Awaitable[a2a_pb2.TaskState]
    ],
    boundary: a2a_pb2.TaskState,
) -> None:
    await idle.on_ready()
    _, wake = await clock.next_sleep()

    assert await within(end_a_turn(serve, fake)) == boundary
    await within(idle.wait_inactive())
    assert "SettleTask" in [call[0] for call in fake.calls]
    assert wake.cancelled()
    await yield_to_the_loop()  # a countdown wrongly begun now would show on its first step
    assert not clock.asleep()


@pytest.mark.parametrize(
    ("code", "retried"),
    [pytest.param(code, True, id=f"{code.name}-retried") for code in RETRY_CODES]
    + [pytest.param(code, False, id=f"{code.name}-stops") for code in TERMINAL_CODES],
)
async def test_busy_and_transient_report_errors_are_retried_terminal_ones_stop(
    idle: IdleMonitor, clock: FakeClock, fake: FakeTaskStoreService, code: grpc.StatusCode, retried: bool
) -> None:
    fake.fail("ReportIdle", code, times=2)
    reporting = asyncio.create_task(idle.report_now())

    if retried:
        delays = [await clock.wake_next() for _ in range(2)]
        assert await within(reporting) is True
        assert delays == [0.5, 1.0]  # 1 s, then 2 s, each at the bottom of its jitter
    else:
        assert await within(reporting) is False
        assert not clock.asleep()
    assert len(report_calls(fake)) == (3 if retried else 1)


async def test_the_report_backoff_doubles_up_to_thirty_seconds(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    monitor = store.enable_idle_reporting(IDLE_TIMEOUT, sleep=record, jitter=lambda: 0.999)
    fake.fail("ReportIdle", grpc.StatusCode.UNAVAILABLE, times=7)

    assert await within(monitor.report_now()) is True
    assert delays == pytest.approx([1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0], rel=1e-3)


async def test_drain_waits_for_the_running_turn_then_reports_idle(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    _, _, sending = await start_a_turn(serve, fake, release)
    spy = ReportNowSpy(store.idle, monkeypatch)

    draining = asyncio.create_task(store.drain(5.0))
    await until(lambda: store.draining)
    await yield_to_the_loop()  # a drain that did not wait for the turn would ask to report by now
    assert not draining.done()
    assert spy.calls == 0
    assert report_calls(fake) == []

    release.set()
    result = await within(sending)

    assert await within(draining) is True
    assert result.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert not store.aborted
    names = [call[0] for call in fake.calls]
    assert names[-2:] == ["SettleTask", "ReportIdle"]
    assert report_calls(fake)[0].session_id == SESSION_ID


async def test_drain_aborts_a_turn_that_outlasts_the_timeout_and_the_turn_fails_with_the_resend_message(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    _, executor, sending = await start_a_turn(serve, fake, asyncio.Event())

    # A timeout of 0 has passed before the turn can end, without waiting for real time.
    accepted = await within(store.drain(0))
    result = await within(sending)

    assert accepted is True
    assert store.aborted
    assert executor.cancelled
    assert result.status.state == a2a_pb2.TASK_STATE_FAILED
    assert [part.text for part in result.status.message.parts] == [RUNTIME_DRAIN_ABORTED_MESSAGE]
    assert fake.tasks[result.id][0].status.state == a2a_pb2.TASK_STATE_FAILED
    names = [call[0] for call in fake.calls]
    assert names[-2:] == ["SettleTask", "ReportIdle"]


async def test_drain_returns_false_when_the_control_plane_refuses_for_good(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    fake.fail("ReportIdle", grpc.StatusCode.NOT_FOUND)

    assert await within(store.drain(5.0)) is False
    assert store.draining
    assert len(report_calls(fake)) == 1


async def health_statuses(runtime: SubstrateRuntime) -> dict[str, int]:
    return {
        name: (await runtime._health.Check(health_pb2.HealthCheckRequest(service=name), None)).status
        for name in ("", A2A_SERVICE_NAME)
    }


async def test_drain_until_suspended_returns_at_once_without_a_session_identity(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    identity: Path,
) -> None:
    identity.unlink()

    async with runtime_of(serve(ScriptedExecutor(completes))) as runtime:
        await within(runtime.drain_until_suspended())
        statuses = await health_statuses(runtime)

    assert not store.draining
    assert fake.calls == []
    assert set(statuses.values()) == {health_pb2.HealthCheckResponse.SERVING}


async def test_drain_until_suspended_blocks_until_cancelled_once_idle_is_accepted(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = ReportNowSpy(store.idle, monkeypatch)

    async with runtime_of(serve(ScriptedExecutor(completes))) as runtime:
        suspending = asyncio.create_task(runtime.drain_until_suspended())
        # Once the control plane has accepted the idle report, the drain has nothing left to do but wait for the
        # suspension: it is done if it returns, so it is checked for being still pending only after the answer is known.
        assert await within(spy.answer) is True
        done, _ = await asyncio.wait({suspending}, timeout=0.05)

        assert not done
        assert store.draining
        assert set((await health_statuses(runtime)).values()) == {health_pb2.HealthCheckResponse.NOT_SERVING}

        # A second SIGTERM cancels the wait; leaving the runtime afterwards still shuts it down cleanly.
        suspending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await within(suspending)

    assert len(report_calls(fake)) == 1


async def test_drain_until_suspended_returns_when_the_report_is_refused(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    fake.fail("ReportIdle", grpc.StatusCode.NOT_FOUND)

    async with runtime_of(serve(ScriptedExecutor(completes))) as runtime:
        await within(runtime.drain_until_suspended())

    assert len(report_calls(fake)) == 1
