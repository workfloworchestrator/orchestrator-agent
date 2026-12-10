"""Tests for ``SettledExecutor`` and ``SubstrateRequestHandler``: the substrate's ordering of a turn's saves.

Each test drives the SDK request handler over a scripted executor, with ``KAgentTaskStore`` persisting through
:class:`tests.substrate_fakes.FakeTaskStoreService` on a real local gRPC server.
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
from a2a.utils.errors import InternalError, UnsupportedOperationError

from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.executor import RUNTIME_DRAIN_ABORTED_MESSAGE, SettledExecutor
from orchestrator_agent.substrate.handler import SubstrateRequestHandler
from orchestrator_agent.substrate.task_store import (
    BEFORE_SETTLE_KEY,
    BOUNDARY_STATES,
    NATIVE_SETTLED_KEY,
    ON_UNSETTLED_KEY,
    PERSISTED_KEY,
    RUNTIME_DRAINING_REASON,
    KAgentTaskStore,
)
from tests.substrate_fakes import (
    FakeTaskStoreService,
    ScriptedExecutor,
    fake_controller,
    send_request,
    status,
    within,
    yield_to_the_loop,
)

SESSION_ID = str(uuid4())
CARD = a2a_pb2.AgentCard(
    name="test-agent",
    description="A scripted agent.",
    version="1.0.0",
    capabilities=a2a_pb2.AgentCapabilities(streaming=True),
)


def call_names(fake: FakeTaskStoreService) -> list[str]:
    return [call[0] for call in fake.calls]


def saves(fake: FakeTaskStoreService) -> list[tuple[int, a2a_pb2.TaskState]]:
    """The index in ``fake.calls`` and the saved state of each ``CreateTask``/``UpdateTask``."""
    return [
        (index, request.task.status.state)
        for index, (call, request) in enumerate(zip(fake.calls, fake.requests, strict=True))
        if call[0] in ("CreateTask", "UpdateTask")
    ]


def saved_states(fake: FakeTaskStoreService) -> list[a2a_pb2.TaskState]:
    return [state for _, state in saves(fake)]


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
async def serve(store: KAgentTaskStore) -> AsyncIterator[Callable[[AgentExecutor], SubstrateRequestHandler]]:
    """Build handlers over ``store``; each is closed, with its background tasks, before the controller stops."""
    handlers: list[SubstrateRequestHandler] = []

    def build(executor: AgentExecutor) -> SubstrateRequestHandler:
        handler = SubstrateRequestHandler(agent_executor=executor, task_store=store, agent_card=CARD)
        handlers.append(handler)
        return handler

    yield build
    await asyncio.gather(*(handler.aclose() for handler in handlers))


async def send_unary(handler: SubstrateRequestHandler, request: a2a_pb2.SendMessageRequest) -> Any:
    return await handler.on_message_send(request, ServerCallContext())


async def send_streaming(handler: SubstrateRequestHandler, request: a2a_pb2.SendMessageRequest) -> Any:
    return [event async for event in handler.on_message_send_stream(request, ServerCallContext())]


SEND_METHODS = [pytest.param(send_unary, id="send"), pytest.param(send_streaming, id="stream")]


async def test_the_first_save_lands_before_the_executor_does_any_work(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    calls_when_work_began: list[int] = []

    async def script(context: RequestContext, events: EventQueue) -> None:
        calls_when_work_began.append(len(fake.calls))
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    request = send_request("first save")
    await within(send_unary(serve(ScriptedExecutor(script)), request))

    writes = [index for index, name in enumerate(call_names(fake)) if name != "GetTask"]
    assert call_names(fake)[writes[0]] == "CreateTask"
    assert writes[0] < calls_when_work_began[0]
    created = fake.requests[writes[0]].task
    assert created.status.state == a2a_pb2.TASK_STATE_SUBMITTED
    assert [message.message_id for message in created.history] == [request.message.message_id]


@pytest.mark.parametrize(
    "boundary",
    [pytest.param(state, id=a2a_pb2.TaskState.Name(state)) for state in sorted(BOUNDARY_STATES)],
)
async def test_the_boundary_is_saved_and_settled_only_after_the_run_has_stopped(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    fake: FakeTaskStoreService,
    boundary: a2a_pb2.TaskState,
) -> None:
    emitted, release = asyncio.Event(), asyncio.Event()
    calls_when_hook_ran: list[int] = []

    async def before_settle() -> None:
        calls_when_hook_ran.append(len(fake.calls))

    async def script(context: RequestContext, events: EventQueue) -> None:
        context.call_context.state[BEFORE_SETTLE_KEY] = before_settle
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await events.enqueue_event(status(context, boundary))
        emitted.set()
        await release.wait()

    sending = asyncio.create_task(send_unary(serve(ScriptedExecutor(script)), send_request()))
    await within(emitted.wait())
    # The WORKING event emitted before the boundary still goes through while the run is going.
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    await yield_to_the_loop()

    assert boundary not in saved_states(fake)
    assert "SettleTask" not in call_names(fake)
    assert calls_when_hook_ran == []

    release.set()
    result = await within(sending)

    assert result.status.state == boundary
    [update_index] = [index for index, state in saves(fake) if state == boundary]
    assert fake.calls[update_index][0] == "UpdateTask"
    assert calls_when_hook_ran == [update_index + 1]
    assert fake.calls[update_index + 1][0] == "SettleTask"
    assert fake.calls[update_index + 1][2] == fake.tasks[result.id][1]


class RecordingQueue(EventQueue):
    """The SDK's side of the executor's queue: records what reaches it, and plays the store's first save."""

    def __init__(self, context: RequestContext) -> None:
        self.context = context
        self.events: list[Any] = []

    async def enqueue_event(self, event: Any) -> None:
        self.events.append(event)
        if persisted := self.context.call_context.state.get(PERSISTED_KEY):
            persisted.set()


@pytest.mark.parametrize(
    "boundary",
    [pytest.param(state, id=a2a_pb2.TaskState.Name(state)) for state in sorted(BOUNDARY_STATES)],
)
async def test_the_boundary_event_reaches_the_sdk_only_once_the_run_returned(
    store: KAgentTaskStore, boundary: a2a_pb2.TaskState
) -> None:
    emitted, release = asyncio.Event(), asyncio.Event()

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await events.enqueue_event(status(context, boundary))
        emitted.set()
        await release.wait()

    context = RequestContext(ServerCallContext(), send_request(), task_id="task-1", context_id="context-1")
    queue = RecordingQueue(context)
    running = asyncio.create_task(SettledExecutor(ScriptedExecutor(script), store).execute(context, queue))
    await within(emitted.wait())

    assert [event.status.state for event in queue.events] == [a2a_pb2.TASK_STATE_SUBMITTED, a2a_pb2.TASK_STATE_WORKING]
    assert context.call_context.state[NATIVE_SETTLED_KEY] is False

    release.set()
    await within(running)

    assert [event.status.state for event in queue.events] == [
        a2a_pb2.TASK_STATE_SUBMITTED,
        a2a_pb2.TASK_STATE_WORKING,
        boundary,
    ]
    assert context.call_context.state[NATIVE_SETTLED_KEY] is True


async def test_a_follow_up_resumes_the_waiting_task_and_settles_once_per_turn(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    waiting: list[a2a_pb2.TaskState] = []

    async def script(context: RequestContext, events: EventQueue) -> None:
        match context.current_task:
            case None:
                await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_INPUT_REQUIRED))
            case current:
                waiting.append(current.status.state)
                await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    handler = serve(ScriptedExecutor(script))
    paused = await within(send_unary(handler, send_request("question")))
    assert paused.status.state == a2a_pb2.TASK_STATE_INPUT_REQUIRED
    settles_after_the_first_turn = call_names(fake).count("SettleTask")

    answered = await within(send_unary(handler, send_request("answer", task_id=paused.id)))

    assert answered.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert waiting == [a2a_pb2.TASK_STATE_INPUT_REQUIRED]
    assert settles_after_the_first_turn == 1
    # The follow-up's message is saved while the task still reads INPUT_REQUIRED; that save is not settled.
    settles = [call for call in fake.calls if call[0] == "SettleTask"]
    assert settles == [("SettleTask", paused.id, settles[0][2]), ("SettleTask", paused.id, fake.tasks[paused.id][1])]
    assert fake.calls[-2][0] == "UpdateTask"
    assert fake.requests[-2].task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert [message.parts[0].text for message in fake.tasks[paused.id][0].history][:2] == ["question", "answer"]


@pytest.mark.parametrize("send", SEND_METHODS)
async def test_a_second_send_while_busy_is_refused_and_persists_nothing(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    fake: FakeTaskStoreService,
    send: Callable[[SubstrateRequestHandler, a2a_pb2.SendMessageRequest], Awaitable[Any]],
) -> None:
    release = asyncio.Event()

    async def script(context: RequestContext, events: EventQueue) -> None:
        await release.wait()
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    handler = serve(executor)
    first = asyncio.create_task(send_unary(handler, send_request("first")))
    await within(executor.started.wait())
    calls_while_busy = list(fake.calls)
    second = send_request("second", task_id="task-second")

    with pytest.raises(UnsupportedOperationError) as refused:
        await within(send(handler, second))

    assert refused.value.message == "session already has active work"
    assert fake.calls == calls_while_busy
    release.set()
    await within(first)
    first_id = executor.task_id
    assert {call[1] for call in fake.calls if len(call) > 1} == {first_id}
    assert list(fake.tasks) == [first_id]
    assert len(executor.contexts) == 1


@pytest.mark.parametrize("send", SEND_METHODS)
async def test_a_send_while_draining_is_refused(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    send: Callable[[SubstrateRequestHandler, a2a_pb2.SendMessageRequest], Awaitable[Any]],
) -> None:
    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    store.draining = True

    with pytest.raises(UnsupportedOperationError) as refused:
        await within(send(serve(executor), send_request()))

    assert refused.value.message == RUNTIME_DRAINING_REASON == "KAGENT_RUNTIME_DRAINING"
    assert fake.calls == []
    assert executor.contexts == []


async def test_a_failed_save_cancels_the_run(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    loops = 0

    async def script(context: RequestContext, events: EventQueue) -> None:
        nonlocal loops
        while True:
            loops += 1
            await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
            await asyncio.sleep(0)

    executor = ScriptedExecutor(script)
    fake.fail("UpdateTask", grpc.StatusCode.INTERNAL)

    with pytest.raises(InternalError) as failed:
        await within(send_unary(serve(executor), send_request()))

    assert failed.value.message == "task persistence failed"
    assert isinstance(failed.value.__cause__, grpc.aio.AioRpcError)
    assert failed.value.__cause__.code() == grpc.StatusCode.INTERNAL
    await within(executor.stopped.wait())
    assert executor.cancelled
    loops_when_stopped = loops
    await yield_to_the_loop()
    assert loops == loops_when_stopped
    assert call_names(fake).count("UpdateTask") == 1
    assert "SettleTask" not in call_names(fake)


async def test_an_event_after_the_boundary_is_an_error(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))

    executor = ScriptedExecutor(script)

    with pytest.raises(InternalError) as failed:
        await within(send_unary(serve(executor), send_request()))

    assert failed.value.message == "runtime emitted an event after its final boundary"
    task_id = executor.task_id
    assert a2a_pb2.TASK_STATE_COMPLETED not in saved_states(fake)
    assert fake.tasks[task_id][0].status.state == a2a_pb2.TASK_STATE_FAILED
    assert fake.calls[-1] == ("SettleTask", task_id, fake.tasks[task_id][1])


async def abort_and_cancel_the_turn(store: KAgentTaskStore, release: asyncio.Event) -> None:
    store.aborted = True
    store.cancel_running_turns()


async def abort_and_let_the_turn_finish(store: KAgentTaskStore, release: asyncio.Event) -> None:
    store.aborted = True
    release.set()


@pytest.mark.parametrize(
    ("abort", "turn_cancelled"),
    [
        pytest.param(abort_and_cancel_the_turn, True, id="turn-cancelled"),
        pytest.param(abort_and_let_the_turn_finish, False, id="turn-finished-after-the-abort"),
    ],
)
async def test_a_drain_abort_ends_an_unfinished_run_as_failed_with_the_resend_message(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    abort: Callable[[KAgentTaskStore, asyncio.Event], Awaitable[None]],
    turn_cancelled: bool,
) -> None:
    release = asyncio.Event()

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await release.wait()
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    sending = asyncio.create_task(send_unary(serve(executor), send_request()))
    await within(executor.started.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    updates_before_abort = call_names(fake).count("UpdateTask")

    await abort(store, release)
    result = await within(sending)

    assert result.status.state == a2a_pb2.TASK_STATE_FAILED
    assert [part.text for part in result.status.message.parts] == [RUNTIME_DRAIN_ABORTED_MESSAGE]
    assert RUNTIME_DRAIN_ABORTED_MESSAGE == (
        "The agent's worker shut down before this turn finished. Send the message again."
    )
    stored, version = fake.tasks[result.id]
    assert stored.status.state == a2a_pb2.TASK_STATE_FAILED
    assert [part.text for part in stored.status.message.parts] == [RUNTIME_DRAIN_ABORTED_MESSAGE]
    assert a2a_pb2.TASK_STATE_COMPLETED not in saved_states(fake)
    # The WORKING event the turn emitted after the abort was dropped: only the FAILED update followed.
    assert call_names(fake).count("UpdateTask") == updates_before_abort + 1
    assert fake.calls[-1] == ("SettleTask", result.id, version)
    assert executor.cancelled is turn_cancelled


@pytest.mark.parametrize(
    "abort",
    [
        pytest.param(abort_and_cancel_the_turn, id="turn-cancelled"),
        pytest.param(abort_and_let_the_turn_finish, id="turn-finished-after-the-abort"),
    ],
)
async def test_a_drain_abort_commits_nothing_of_the_turn(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    abort: Callable[[KAgentTaskStore, asyncio.Event], Awaitable[None]],
) -> None:
    release, hooks = asyncio.Event(), []

    async def commit() -> None:
        hooks.append("commit")

    async def discard() -> None:
        hooks.append("discard")

    async def script(context: RequestContext, events: EventQueue) -> None:
        # The run staged its work and left its hooks; the drain aborts it before its boundary.
        context.call_context.state.update({BEFORE_SETTLE_KEY: commit, ON_UNSETTLED_KEY: discard})
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await release.wait()
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    sending = asyncio.create_task(send_unary(serve(executor), send_request()))
    await within(executor.started.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))

    await abort(store, release)
    result = await within(sending)

    assert result.status.state == a2a_pb2.TASK_STATE_FAILED
    assert fake.calls[-1] == ("SettleTask", result.id, fake.tasks[result.id][1])
    assert hooks == ["discard"]


async def test_a_turn_that_starts_after_the_drain_aborted_never_runs(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    store.aborted = True

    result = await within(send_unary(serve(executor), send_request()))

    assert executor.contexts == []
    assert result.status.state == a2a_pb2.TASK_STATE_FAILED
    assert [part.text for part in result.status.message.parts] == [RUNTIME_DRAIN_ABORTED_MESSAGE]
    assert fake.calls[-1][0] == "SettleTask"


async def close_the_stream(handler: SubstrateRequestHandler, executor: ScriptedExecutor) -> None:
    stream = handler.on_message_send_stream(send_request(), ServerCallContext())
    first = await anext(stream)
    assert first.status.state == a2a_pb2.TASK_STATE_SUBMITTED
    await executor.started.wait()
    await stream.aclose()


async def cancel_the_send(handler: SubstrateRequestHandler, executor: ScriptedExecutor) -> None:
    sending = asyncio.create_task(send_unary(handler, send_request()))
    await executor.started.wait()
    sending.cancel()
    with suppress(asyncio.CancelledError):
        await sending


@pytest.mark.parametrize(
    "disconnect",
    [pytest.param(close_the_stream, id="stream-closed"), pytest.param(cancel_the_send, id="send-cancelled")],
)
async def test_a_client_that_disconnects_does_not_cancel_the_run(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    fake: FakeTaskStoreService,
    disconnect: Callable[[SubstrateRequestHandler, ScriptedExecutor], Awaitable[None]],
) -> None:
    release = asyncio.Event()

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await release.wait()
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    await within(disconnect(serve(executor), executor))
    await yield_to_the_loop()
    assert not executor.stopped.is_set()

    release.set()
    await within(fake.wait_for_call(lambda call: call[0] == "SettleTask"))

    assert not executor.cancelled
    task_id = executor.task_id
    assert fake.tasks[task_id][0].status.state == a2a_pb2.TASK_STATE_COMPLETED


async def test_a_cancel_is_settled_only_after_the_run_has_unwound(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    calls_when_unwound: list[int] = []

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        try:
            await asyncio.Event().wait()
        finally:
            calls_when_unwound.append(len(fake.calls))

    executor = ScriptedExecutor(script)
    handler = serve(executor)
    sending = asyncio.create_task(send_unary(handler, send_request()))
    await within(executor.started.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    task_id = executor.task_id

    cancelled = await within(handler.on_cancel_task(a2a_pb2.CancelTaskRequest(id=task_id), ServerCallContext()))
    with suppress(asyncio.CancelledError):
        await within(sending)

    assert cancelled.status.state == a2a_pb2.TASK_STATE_CANCELED
    assert executor.cancelled
    settles = [index for index, name in enumerate(call_names(fake)) if name == "SettleTask"]
    assert len(settles) == 1
    assert calls_when_unwound[0] <= settles[0]
    assert fake.tasks[task_id][0].status.state == a2a_pb2.TASK_STATE_CANCELED


# A new send reads the session id (and, but for the last, the task) four times before its first save lands:
# ActiveTask.start's GetTask, the producer's GetTask, the consumer's GetTask for the initial event, then the save.
CONSUMER_READ = 3
FIRST_SAVE_READ = 4


def fail_the_consumers_get_task(fake: FakeTaskStoreService, store: KAgentTaskStore, monkeypatch: Any) -> None:
    fake.fail("GetTask", grpc.StatusCode.INTERNAL, after=CONSUMER_READ - 1)


def unreadable_identity_at(read: int) -> Callable[[FakeTaskStoreService, KAgentTaskStore, Any], None]:
    def inject(fake: FakeTaskStoreService, store: KAgentTaskStore, monkeypatch: Any) -> None:
        session_id = store._session_id
        reads = 0

        async def flaky_session_id() -> str:
            nonlocal reads
            reads += 1
            if reads == read:
                raise PermissionError("identity unreadable")
            return await session_id()

        monkeypatch.setattr(store, "_session_id", flaky_session_id)

    return inject


@pytest.mark.parametrize(
    ("inject", "error"),
    [
        pytest.param(fail_the_consumers_get_task, grpc.aio.AioRpcError, id="consumer-get-task-fails"),
        pytest.param(unreadable_identity_at(CONSUMER_READ), PermissionError, id="identity-unreadable-at-the-read"),
        pytest.param(unreadable_identity_at(FIRST_SAVE_READ), PermissionError, id="identity-unreadable-at-the-save"),
    ],
)
async def test_a_failed_read_before_the_first_save_stops_the_run_and_frees_the_session(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
    inject: Callable[[FakeTaskStoreService, KAgentTaskStore, Any], None],
    error: type[Exception],
) -> None:
    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))

    executor = ScriptedExecutor(script)
    handler = serve(executor)
    inject(fake, store, monkeypatch)

    with pytest.raises(error):
        await within(send_unary(handler, send_request("lost")))

    # The turn waiting for its first save was stopped, so the session's execution lock is free again.
    await within(store._execution_lock.acquire())
    store._execution_lock.release()
    assert executor.contexts == []
    assert "CreateTask" not in call_names(fake)

    result = await within(send_unary(handler, send_request("again")))

    assert result.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert len(executor.contexts) == 1
    assert list(fake.tasks) == [result.id]


# --- the session's turn reservation (R21): admitted atomically, held until the turn is settled ------------------------


async def completes(context: RequestContext, events: EventQueue) -> None:
    await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_COMPLETED))


async def admitted_again(serve: Callable[[AgentExecutor], SubstrateRequestHandler]) -> None:
    """A new send is admitted, runs and completes: the session is free."""
    result = await within(send_unary(serve(ScriptedExecutor(completes)), send_request("next")))
    assert result.status.state == a2a_pb2.TASK_STATE_COMPLETED


@pytest.mark.parametrize("send", SEND_METHODS)
async def test_two_sends_issued_together_admit_exactly_one(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    fake: FakeTaskStoreService,
    send: Callable[[SubstrateRequestHandler, a2a_pb2.SendMessageRequest], Awaitable[Any]],
) -> None:
    executor = ScriptedExecutor(completes)
    handler = serve(executor)

    first: Any
    second: Any
    first, second = await within(
        asyncio.gather(
            send_unary(handler, send_request("first")), send(handler, send_request("second")), return_exceptions=True
        )
    )

    assert first.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert isinstance(second, UnsupportedOperationError) and second.message == "session already has active work"
    assert len(executor.contexts) == 1
    assert list(fake.tasks) == [first.id]


async def test_a_send_that_returns_early_holds_the_session_until_its_turn_is_settled(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    settle = fake.hold("SettleTask")
    handler = serve(ScriptedExecutor(completes))
    early = send_request("first")
    early.configuration.return_immediately = True

    returned = await within(send_unary(handler, early))
    await within(fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    inactive = asyncio.create_task(store.idle.wait_inactive())
    await yield_to_the_loop()

    assert returned.status.state == a2a_pb2.TASK_STATE_SUBMITTED
    with pytest.raises(UnsupportedOperationError, match="session already has active work"):
        await within(send_unary(handler, send_request("second")))
    assert not inactive.done()  # the turn being settled still counts as work: a drain waits for it

    settle.set()
    await within(inactive)
    await admitted_again(serve)


def fail_the_boundary_rpc(fake: FakeTaskStoreService, store: KAgentTaskStore, monkeypatch: Any) -> None:
    fake.fail("UpdateTask", grpc.StatusCode.INTERNAL)


def fail_the_boundary_before_its_rpc(fake: FakeTaskStoreService, store: KAgentTaskStore, monkeypatch: Any) -> None:
    real = store._save_request
    failed: list[bool] = []

    async def failing(task: a2a_pb2.Task, context: ServerCallContext) -> Any:
        if task.status.state == a2a_pb2.TASK_STATE_COMPLETED and not failed:
            failed.append(True)
            raise InternalError("the identity could not be read")
        return await real(task, context)

    monkeypatch.setattr(store, "_save_request", failing)


def fail_the_settle(fake: FakeTaskStoreService, store: KAgentTaskStore, monkeypatch: Any) -> None:
    fake.fail("SettleTask", grpc.StatusCode.INTERNAL)


@pytest.mark.parametrize(
    ("inject", "commit_fails"),
    [
        pytest.param(fail_the_boundary_rpc, False, id="the-boundary-UpdateTask-fails"),
        pytest.param(fail_the_boundary_before_its_rpc, False, id="the-boundary-fails-before-its-rpc"),
        pytest.param(lambda *_: None, True, id="the-commit-hook-raises"),
        pytest.param(fail_the_settle, False, id="SettleTask-fails"),
    ],
)
async def test_a_boundary_that_cannot_be_settled_frees_the_session(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
    inject: Callable[[FakeTaskStoreService, KAgentTaskStore, Any], None],
    commit_fails: bool,
) -> None:
    async def commit() -> None:
        raise OSError("the volume is gone")

    async def script(context: RequestContext, events: EventQueue) -> None:
        if commit_fails:
            context.call_context.state[BEFORE_SETTLE_KEY] = commit
        await completes(context, events)

    inject(fake, store, monkeypatch)

    with pytest.raises(Exception):  # noqa: B017 - each failure surfaces its own way; the session is the point here
        await within(send_unary(serve(ScriptedExecutor(script)), send_request("lost")))

    await admitted_again(serve)


@pytest.mark.parametrize(
    ("error", "settled"),
    [
        pytest.param(None, False, id="returns-saying-nothing"),
        # The SDK then saves a FAILED of its own, which settles: it must not commit the run's work.
        pytest.param(RuntimeError("the agent broke"), True, id="raises"),
    ],
)
async def test_a_run_that_ends_without_a_boundary_commits_nothing_and_frees_the_session(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    fake: FakeTaskStoreService,
    error: Exception | None,
    settled: bool,
) -> None:
    hooks: list[str] = []

    async def commit() -> None:
        hooks.append("commit")

    async def discard() -> None:
        hooks.append("discard")

    async def no_boundary(context: RequestContext, events: EventQueue) -> None:
        context.call_context.state.update({BEFORE_SETTLE_KEY: commit, ON_UNSETTLED_KEY: discard})
        if error is not None:
            raise error

    with suppress(Exception):
        await within(send_unary(serve(ScriptedExecutor(no_boundary)), send_request("silent")))
    if settled:
        await within(fake.wait_for_call(lambda call: call[0] == "SettleTask"))

    assert hooks == ["discard"]
    assert ("SettleTask" in call_names(fake)) is settled
    await admitted_again(serve)


async def test_a_cancelled_turn_holds_the_session_until_its_cancel_is_settled(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], fake: FakeTaskStoreService
) -> None:
    async def runs_until_cancelled(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_WORKING))
        await asyncio.Event().wait()

    executor = ScriptedExecutor(runs_until_cancelled)
    handler = serve(executor)
    sending = asyncio.create_task(send_unary(handler, send_request()))
    await within(executor.started.wait())
    settle = fake.hold("SettleTask")

    cancelling = asyncio.create_task(
        handler.on_cancel_task(a2a_pb2.CancelTaskRequest(id=executor.task_id), ServerCallContext())
    )
    await within(executor.stopped.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    with pytest.raises(UnsupportedOperationError, match="session already has active work"):
        await within(send_unary(handler, send_request("too early")))

    settle.set()
    cancelled = await within(cancelling)
    with suppress(asyncio.CancelledError):
        await within(sending)

    assert cancelled.status.state == a2a_pb2.TASK_STATE_CANCELED
    await admitted_again(serve)


@pytest.mark.parametrize(
    ("send", "fail"),
    [
        pytest.param(
            lambda handler: send_unary(handler, send_request("follow-up", task_id="no-such-task")),
            lambda fake: None,
            id="a-follow-up-of-an-unknown-task",
        ),
        pytest.param(
            lambda handler: send_unary(handler, send_request("new")),
            lambda fake: fake.fail("GetTask", grpc.StatusCode.INTERNAL),
            id="the-sdk-cannot-read-the-new-task",
        ),
        pytest.param(
            lambda handler: send_streaming(handler, send_request("follow-up", task_id="no-such-task")),
            lambda fake: None,
            id="a-streamed-follow-up-of-an-unknown-task",
        ),
    ],
)
async def test_a_request_that_fails_before_its_run_started_frees_the_session(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    fake: FakeTaskStoreService,
    send: Callable[[SubstrateRequestHandler], Awaitable[Any]],
    fail: Callable[[FakeTaskStoreService], None],
) -> None:
    executor = ScriptedExecutor(completes)
    fail(fake)

    with pytest.raises(Exception):  # noqa: B017 - the SDK's own error; the session is the point here
        await within(send(serve(executor)))

    assert executor.contexts == []
    await admitted_again(serve)


async def test_closing_the_handler_releases_the_sessions_turn(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], store: KAgentTaskStore
) -> None:
    handler = serve(ScriptedExecutor(completes))
    reservation = store.reserve()
    assert reservation is not None and store.reserve() is None

    await handler.aclose()

    assert not reservation.held
    assert store.reserve() is not None


async def test_a_run_whose_client_left_before_it_began_waits_for_the_session(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[Any] = []
    producer_reading, claiming, claimed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    claim = store.claim

    async def watched_claim(reservation: Any, task_id: str) -> None:
        claiming.set()
        await claim(reservation, task_id)
        claimed.set()

    monkeypatch.setattr(store, "claim", watched_claim)

    def the_producers_read(request: Any) -> bool:
        reads.append(request)
        if len(reads) == 2:  # ActiveTask.start reads first, then the producer, just before it executes
            producer_reading.set()
        return len(reads) == 2

    read = fake.hold("GetTask", the_producers_read)
    executor = ScriptedExecutor(completes)
    stream = serve(executor).on_message_send_stream(send_request("left"), ServerCallContext())
    first_event = asyncio.create_task(anext(stream))
    await within(producer_reading.wait())
    # The client is gone (a unary send cannot leave: the SDK swallows its cancellation and waits for the task). The
    # handler lets the unclaimed turn go, but the SDK still runs the request it queued.
    first_event.cancel()
    with suppress(asyncio.CancelledError, StopAsyncIteration):
        await first_event
    other = store.reserve()
    assert other is not None

    read.set()
    await within(claiming.wait())
    await yield_to_the_loop()
    assert not claimed.is_set()  # the run waits for the turn that holds the session
    assert executor.contexts == []

    other.release()
    await within(claimed.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    await within(store.idle.wait_inactive())

    assert len(executor.contexts) == 1
    assert store.reserve() is not None
