"""The session's turn reservation is let go however a turn ends: no turn may wedge the Session.

A held reservation refuses every send (``session already has active work``), so one that nothing releases wedges the
Session until its pod restarts, and keeps a drain from finishing. Each test ends a turn one way, through the real
``SubstrateRequestHandler``, ``SettledExecutor`` and ``KAgentTaskStore`` over
:class:`tests.substrate_fakes.FakeTaskStoreService`, and checks the property: once the turn has ended, the runtime goes
inactive, a new send is admitted and completes, and nothing of a turn the store did not settle is committed to memory.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import grpc
import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.agent_execution.active_task import ActiveTask, EventConsumer
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.tasks.task_manager import TaskManager
from a2a.types import a2a_pb2
from a2a.utils.errors import InternalError, UnsupportedOperationError

from orchestrator_agent.state import SearchState
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.handler import SubstrateRequestHandler
from orchestrator_agent.substrate.state_store import FileStatePersistence, conversation_digest
from orchestrator_agent.substrate.task_store import (
    BEFORE_SETTLE_KEY,
    BOUNDARY_STATES,
    NATIVE_SETTLED_KEY,
    ON_UNSETTLED_KEY,
    PRODUCER_KEY,
    PUBLISHED_KEY,
    KAgentTaskStore,
    TurnReservation,
)
from tests import substrate_fakes
from tests.substrate_fakes import (
    FakeTaskStoreService,
    ScriptedExecutor,
    ended,
    fake_controller,
    send_request,
    status,
    until,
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
CONVERSATION = "chat-1"
# The handoff grace of the tests that do not wait for it: far longer than any test, so it never decides one.
LONG_GRACE = 3600.0

COMPLETED, WORKING, FAILED = a2a_pb2.TASK_STATE_COMPLETED, a2a_pb2.TASK_STATE_WORKING, a2a_pb2.TASK_STATE_FAILED

Script = Callable[[RequestContext, EventQueue], Awaitable[None]]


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
    return KAgentTaskStore(controller[0], identity, handoff_grace=LONG_GRACE, abort_grace=0)


@pytest.fixture
async def serve(store: KAgentTaskStore) -> AsyncIterator[Callable[[AgentExecutor], SubstrateRequestHandler]]:
    """Build handlers over ``store``; each is closed, with its background tasks, before the controller stops."""
    handlers: list[SubstrateRequestHandler] = []

    def build(executor: AgentExecutor) -> SubstrateRequestHandler:
        handler = SubstrateRequestHandler(agent_executor=executor, task_store=store, agent_card=CARD)
        handlers.append(handler)
        return handler

    yield build
    await within(asyncio.gather(*(handler.aclose() for handler in handlers)))
    await within(store.idle.aclose())


async def send_unary(handler: SubstrateRequestHandler, request: a2a_pb2.SendMessageRequest) -> Any:
    return await handler.on_message_send(request, ServerCallContext())


async def completes(context: RequestContext, events: EventQueue) -> None:
    await events.enqueue_event(status(context, COMPLETED))


async def the_session_is_free(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler], store: KAgentTaskStore
) -> None:
    """The property: the runtime is inactive, and a new send is admitted, runs and completes."""
    await within(store.idle.wait_inactive())
    result = await outcome_of(send_unary(serve(ScriptedExecutor(completes)), send_request("next")))
    assert isinstance(result, a2a_pb2.Task) and result.status.state == COMPLETED, result
    await within(store.idle.wait_inactive())


# --- memory: a real file turn, committed or discarded by the store's hooks --------------------------------------------


@dataclass
class Memory:
    """A conversation's memory on disk, and the hooks of the turn a test's run stages in it."""

    root: Path
    hooks: list[str] = field(default_factory=list)
    fail_commit: bool = False
    # When set, a commit announces itself on ``committing`` and waits for it before it writes.
    commit_gate: asyncio.Event | None = None
    committing: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def state_file(self) -> Path:
        return self.root / "orchestrator-agent" / "conversations" / f"{conversation_digest(CONVERSATION)}.json"

    def committed(self) -> bytes:
        return self.state_file.read_bytes()

    def staged(self) -> list[Path]:
        return sorted(self.state_file.parent.glob("*.staged-*"))

    async def commit_a_first_turn(self) -> None:
        persistence = FileStatePersistence(self.root, CONVERSATION, uuid4())
        await persistence.save_turn(SearchState(user_input="first"), None)
        await persistence.commit()

    async def stage(self, context: RequestContext) -> None:
        """Stage a turn as the agent's executor does, leaving the store its commit and discard hooks."""
        persistence = FileStatePersistence(self.root, CONVERSATION, uuid4())
        await persistence.save_turn(SearchState(user_input=context.get_user_input()), None)

        async def commit() -> None:
            self.hooks.append("commit")
            self.committing.set()
            if self.commit_gate is not None:
                await self.commit_gate.wait()
            if self.fail_commit:
                raise OSError("the volume is gone")
            await persistence.commit()

        async def discard() -> None:
            self.hooks.append("discard")
            await persistence.rollback()

        context.call_context.state.update({BEFORE_SETTLE_KEY: commit, ON_UNSETTLED_KEY: discard})


@pytest.fixture
async def memory(tmp_path: Path) -> Memory:
    (tmp_path / "data").mkdir()
    memory = Memory(tmp_path / "data")
    await memory.commit_a_first_turn()
    return memory


# --- every way a turn can end -----------------------------------------------------------------------------------------


@dataclass
class Turn:
    """What a way of ending a turn gets to work with."""

    serve: Callable[[AgentExecutor], SubstrateRequestHandler]
    store: KAgentTaskStore
    fake: FakeTaskStoreService
    memory: Memory
    monkeypatch: pytest.MonkeyPatch


async def outcome_of(sending: Awaitable[Any]) -> Any:
    """The send's result, or the error it raised: each way of ending reaches its caller its own way."""
    future = await ended(sending)
    return future.exception() or future.result()


def staging(memory: Memory, then: Script) -> Script:
    async def script(context: RequestContext, events: EventQueue) -> None:
        await memory.stage(context)
        await then(context, events)

    return script


async def run_a_turn(turn: Turn, then: Script) -> Any:
    executor = ScriptedExecutor(staging(turn.memory, then))
    outcome = await outcome_of(send_unary(turn.serve(executor), send_request("second")))
    await within(executor.stopped.wait())
    return outcome


async def settles(turn: Turn) -> bool:
    await run_a_turn(turn, completes)
    return True


async def pauses_for_input(turn: Turn) -> bool:
    async def asks(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_INPUT_REQUIRED))

    await run_a_turn(turn, asks)
    return True


async def raises(turn: Turn) -> bool:
    async def broken(context: RequestContext, events: EventQueue) -> None:
        raise RuntimeError("the agent broke")

    await run_a_turn(turn, broken)
    # The SDK saves a FAILED of its own, which settles: it must commit nothing of the run.
    await within(turn.fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    return False


async def returns_without_a_boundary(turn: Turn) -> bool:
    async def silent(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))

    await run_a_turn(turn, silent)
    return False


async def its_boundary_save_fails(turn: Turn) -> bool:
    turn.fake.fail("UpdateTask", grpc.StatusCode.INTERNAL)
    await run_a_turn(turn, completes)
    return False


async def its_boundary_fails_before_its_rpc(turn: Turn) -> bool:
    real = turn.store._save_request
    failed: list[bool] = []

    async def failing(task: a2a_pb2.Task, context: ServerCallContext) -> Any:
        if task.status.state in BOUNDARY_STATES and not failed:
            failed.append(True)
            raise InternalError("the identity could not be read")
        return await real(task, context)

    turn.monkeypatch.setattr(turn.store, "_save_request", failing)
    await run_a_turn(turn, completes)
    return False


async def its_commit_fails(turn: Turn) -> bool:
    turn.memory.fail_commit = True
    await run_a_turn(turn, completes)
    return False


async def its_settle_fails_after_the_commit(turn: Turn) -> bool:
    turn.fake.fail("SettleTask", grpc.StatusCode.INTERNAL)
    await run_a_turn(turn, completes)
    return True  # the known gap: memory is ahead of a task kagent has not settled


async def it_is_cancelled(turn: Turn) -> bool:
    async def runs_until_cancelled(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await asyncio.Event().wait()

    executor = ScriptedExecutor(staging(turn.memory, runs_until_cancelled))
    handler = turn.serve(executor)
    sending = asyncio.create_task(send_unary(handler, send_request("second")))
    await within(executor.started.wait())
    await within(turn.fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    cancelled = await within(
        handler.on_cancel_task(a2a_pb2.CancelTaskRequest(id=executor.task_id), ServerCallContext())
    )
    assert cancelled.status.state == a2a_pb2.TASK_STATE_CANCELED
    await outcome_of(sending)
    await within(executor.stopped.wait())
    return False


async def its_client_left_before_the_run_began(turn: Turn) -> bool:
    reads: list[Any] = []
    producer_reading = asyncio.Event()

    def the_producers_read(request: Any) -> bool:
        reads.append(request)
        if len(reads) == 2:  # ActiveTask.start reads first, then the producer, just before it executes
            producer_reading.set()
        return len(reads) == 2

    read = turn.fake.hold("GetTask", the_producers_read)
    executor = ScriptedExecutor(staging(turn.memory, completes))
    stream = turn.serve(executor).on_message_send_stream(send_request("second"), ServerCallContext())
    first_event = asyncio.create_task(anext(stream))
    await within(producer_reading.wait())
    first_event.cancel()
    with suppress(asyncio.CancelledError, StopAsyncIteration):
        await first_event
    read.set()
    await within(turn.fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    await within(executor.stopped.wait())
    return True


async def message_in_task_mode(context: RequestContext, events: EventQueue) -> None:
    """An agent bug the SDK refuses: its consumer raises, writes FAILED and closes the run's event queue."""
    await events.enqueue_event(
        a2a_pb2.Message(message_id=str(uuid4()), role=a2a_pb2.ROLE_AGENT, parts=[a2a_pb2.Part(text="oops")])
    )


async def the_sdk_consumer_died_before_the_boundary_was_published(turn: Turn) -> bool:
    """(L1) The run goes on after the SDK's consumer died, and publishes its boundary into the closed queue."""
    release = asyncio.Event()

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await message_in_task_mode(context, events)
        await release.wait()
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(turn.memory, script))
    sending = asyncio.create_task(send_unary(turn.serve(executor), send_request("second")))
    # The SDK's consumer died: its error reached the caller, and it closes the queue right after.
    assert isinstance(await outcome_of(sending), Exception)
    await yield_to_the_loop()
    release.set()
    await within(executor.stopped.wait())
    return False


async def the_sdk_consumer_died_with_the_boundary_queued(turn: Turn) -> bool:
    """(L1) The boundary was published into the open queue; the consumer dies on an event before it, and drops it."""
    working = turn.fake.hold("UpdateTask", lambda request: request.task.status.state == WORKING)

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await message_in_task_mode(context, events)
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(turn.memory, script))
    sending = asyncio.create_task(send_unary(turn.serve(executor), send_request("second")))
    await within(executor.stopped.wait())
    await within(turn.fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    await yield_to_the_loop()  # the run's boundary is published, behind the WORKING save the consumer is making
    working.set()
    assert isinstance(await outcome_of(sending), Exception)
    return False


async def the_sdk_failed_the_task_while_the_run_ended(turn: Turn) -> bool:
    """(L1) The SDK's FAILED save, begun under the running run, lands after the run stopped: it settles nothing."""
    release = asyncio.Event()
    failed = turn.fake.hold("UpdateTask", lambda request: request.task.status.state == FAILED)

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await message_in_task_mode(context, events)
        await release.wait()
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(turn.memory, script))
    sending = asyncio.create_task(send_unary(turn.serve(executor), send_request("second")))
    await within(turn.fake.wait_for_call(lambda call: call[0] == "UpdateTask" and len(call) > 2 and call[2] == 2))
    release.set()
    await within(executor.stopped.wait())
    await yield_to_the_loop()  # the run's boundary is published while the SDK's FAILED save is in flight
    failed.set()
    assert isinstance(await outcome_of(sending), Exception)
    assert "SettleTask" not in [call[0] for call in turn.fake.calls]
    return False


async def it_is_cancelled_while_its_boundary_waits_for_the_store(turn: Turn) -> bool:
    """The executor's task is cancelled after it published its boundary, before the SDK handed it to the store."""
    working = turn.fake.hold("UpdateTask", lambda request: request.task.status.state == WORKING)

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(turn.memory, script))
    sending = asyncio.create_task(send_unary(turn.serve(executor), send_request("second")))
    await within(executor.stopped.wait())
    await within(turn.fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    await yield_to_the_loop()  # the boundary is published, and waits behind the WORKING save
    executor.contexts[0].call_context.state[PRODUCER_KEY].cancel()
    await yield_to_the_loop()
    working.set()
    # The SDK settles the boundary later; the turn's commit was dropped when the session was let go, so none is made.
    await outcome_of(sending)
    await within(turn.fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    return False


async def the_sdk_consumer_died_before_the_first_save(turn: Turn) -> bool:
    """The consumer dies on the turn's first event, so the first save the run waits for never comes."""

    async def broken(self: EventConsumer, event: a2a_pb2.Task) -> None:
        raise RuntimeError("the SDK's consumer broke")

    turn.monkeypatch.setattr(EventConsumer, "_handle_initial_task", broken)
    executor = ScriptedExecutor(staging(turn.memory, completes))
    assert isinstance(await outcome_of(send_unary(turn.serve(executor), send_request("second"))), Exception)
    turn.monkeypatch.undo()
    assert executor.contexts == []  # the run never began: nothing of it was saved first
    return False


async def its_boundary_is_a_task(turn: Turn) -> bool:
    """The run ends with a whole ``Task``; the SDK ignores a ``Task`` for a task it has, so only its status counts."""

    async def ends_with_a_task(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(
            a2a_pb2.Task(id=context.task_id, context_id=context.context_id, status=a2a_pb2.TaskStatus(state=COMPLETED))
        )

    result = await run_a_turn(turn, ends_with_a_task)
    assert result.status.state == COMPLETED
    await within(turn.fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    assert turn.fake.tasks[result.id][0].status.state == COMPLETED
    return True


def the_sdk_drops_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """An SDK whose consumer, alive, never hands a boundary to the store."""
    process = TaskManager.process

    async def dropping_boundaries(self: TaskManager, event: Any) -> Any:
        match event:
            case a2a_pb2.TaskStatusUpdateEvent() if event.status.state in BOUNDARY_STATES:
                return event
            case _:
                return await process(self, event)

    monkeypatch.setattr(TaskManager, "process", dropping_boundaries)


async def the_sdk_never_hands_its_boundary_to_the_store(turn: Turn) -> bool:
    """Whatever an SDK path may drop, the boundary that never reaches the store frees the session after the grace."""
    the_sdk_drops_boundaries(turn.monkeypatch)
    turn.monkeypatch.setattr(turn.store, "_handoff_grace", 0.05)
    await run_a_turn(turn, completes)
    turn.monkeypatch.undo()
    return False


async def its_run_goes_on_after_the_sdk_queue_closed(turn: Turn) -> bool:
    """(L1) Once the SDK's consumer died, the run's work goes nowhere: the run is stopped instead of left working."""

    async def works_on(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await message_in_task_mode(context, events)
        await asyncio.Event().wait()  # more tool work, calls to Core as the person, ...

    executor = ScriptedExecutor(staging(turn.memory, works_on))
    assert isinstance(await outcome_of(send_unary(turn.serve(executor), send_request("second"))), Exception)
    await within(executor.stopped.wait())
    assert executor.cancelled
    return False


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(settles, id="settled"),
        pytest.param(pauses_for_input, id="paused-for-input"),
        pytest.param(raises, id="its-run-raised"),
        pytest.param(returns_without_a_boundary, id="its-run-returned-without-a-boundary"),
        pytest.param(its_boundary_save_fails, id="its-boundary-UpdateTask-failed"),
        pytest.param(its_boundary_fails_before_its_rpc, id="its-boundary-save-failed-before-its-rpc"),
        pytest.param(its_commit_fails, id="its-commit-hook-raised"),
        pytest.param(its_settle_fails_after_the_commit, id="its-SettleTask-failed-after-the-commit"),
        pytest.param(it_is_cancelled, id="it-was-cancelled"),
        pytest.param(its_client_left_before_the_run_began, id="its-client-left-before-its-run-began"),
        pytest.param(
            the_sdk_consumer_died_before_the_boundary_was_published, id="L1-sdk-consumer-died-then-boundary-published"
        ),
        pytest.param(
            the_sdk_consumer_died_with_the_boundary_queued, id="L1-sdk-consumer-died-with-the-boundary-queued"
        ),
        pytest.param(the_sdk_failed_the_task_while_the_run_ended, id="L1-sdk-failed-the-task-as-the-run-ended"),
        pytest.param(its_run_goes_on_after_the_sdk_queue_closed, id="L1-its-run-is-stopped-once-the-sdk-queue-closed"),
        pytest.param(the_sdk_consumer_died_before_the_first_save, id="sdk-consumer-died-before-the-first-save"),
        pytest.param(
            it_is_cancelled_while_its_boundary_waits_for_the_store, id="cancelled-after-its-boundary-was-published"
        ),
        pytest.param(its_boundary_is_a_task, id="its-boundary-was-a-whole-task"),
        pytest.param(the_sdk_never_hands_its_boundary_to_the_store, id="the-sdk-never-handed-the-boundary-over"),
    ],
)
async def test_every_way_a_turn_can_end_frees_the_session_and_commits_only_a_settled_turn(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
    end: Callable[[Turn], Awaitable[bool]],
) -> None:
    before = memory.committed()

    committed = await end(Turn(serve, store, fake, memory, monkeypatch))
    await the_session_is_free(serve, store)

    assert (memory.committed() != before) is committed
    assert memory.staged() == []


# --- only the boundary the run published commits its work -------------------------------------------------------------


@pytest.mark.parametrize(
    ("published", "saved", "hooks"),
    [
        pytest.param(COMPLETED, COMPLETED, ["commit"], id="the-runs-own-boundary-commits"),
        pytest.param(COMPLETED, FAILED, ["discard"], id="the-sdks-failed-in-its-place-discards"),
        pytest.param(None, COMPLETED, ["commit"], id="a-run-that-published-nothing-yet-keeps-the-rule-before"),
    ],
)
async def test_the_store_commits_only_the_boundary_the_run_published(
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    published: a2a_pb2.TaskState | None,
    saved: a2a_pb2.TaskState,
    hooks: list[str],
) -> None:
    calls: list[str] = []

    async def commit() -> None:
        calls.append("commit")

    async def discard() -> None:
        calls.append("discard")

    context = ServerCallContext()
    task = a2a_pb2.Task(id="task-1", context_id="context-1", status=a2a_pb2.TaskStatus(state=WORKING))
    await within(store.save(task, context))
    context.state.update({NATIVE_SETTLED_KEY: True, BEFORE_SETTLE_KEY: commit, ON_UNSETTLED_KEY: discard})
    if published is not None:
        context.state[PUBLISHED_KEY] = a2a_pb2.TaskStatus(state=published)
    task.status.state = saved

    await within(store.save(task, context))

    assert calls == hooks
    assert fake.calls[-1] == ("SettleTask", "task-1", fake.tasks["task-1"][1])


# --- the reservation still holds the session until the store took the turn --------------------------------------------


async def test_a_send_while_the_published_boundary_waits_for_the_store_is_refused_and_the_turn_commits(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
) -> None:
    before = memory.committed()
    working = fake.hold("UpdateTask", lambda request: request.task.status.state == WORKING)

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(memory, script))
    handler = serve(executor)
    first = asyncio.create_task(send_unary(handler, send_request("second")))
    await within(executor.stopped.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    await yield_to_the_loop()  # the run stopped and published its boundary; the SDK has not handed it over yet
    calls = list(fake.calls)

    refused = await outcome_of(send_unary(handler, send_request("too early", task_id="task-too-early")))

    assert isinstance(refused, UnsupportedOperationError) and refused.message == "session already has active work"
    assert fake.calls == calls  # the refused send persisted nothing
    working.set()
    answered = await outcome_of(first)
    assert answered.status.state == COMPLETED
    assert memory.hooks == ["commit"] and memory.committed() != before and memory.staged() == []
    await the_session_is_free(serve, store)


async def test_the_handoff_grace_never_ends_a_turn_while_the_store_is_saving(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grace = 0.1
    monkeypatch.setattr(store, "_handoff_grace", grace)
    working = fake.hold("UpdateTask", lambda request: request.task.status.state == WORKING)

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(memory, script))
    first = asyncio.create_task(send_unary(serve(executor), send_request("second")))
    await within(executor.stopped.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    # The controller is slow: the save before the boundary takes several grace periods.
    await asyncio.sleep(5 * grace)
    working.set()

    answered = await outcome_of(first)

    assert answered.status.state == COMPLETED
    assert memory.hooks == ["commit"] and memory.staged() == []
    await the_session_is_free(serve, store)


async def test_store_calls_of_other_requests_do_not_hold_off_the_handoff_grace(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client polling a task makes store calls too; only the turn's own calls show its boundary may still come."""
    the_sdk_drops_boundaries(monkeypatch)
    monkeypatch.setattr(store, "_handoff_grace", 0.1)
    stop = asyncio.Event()

    async def poll() -> None:
        while not stop.is_set():
            await store.get("a-polled-task", ServerCallContext())
            await asyncio.sleep(0.01)

    polling = asyncio.create_task(poll())
    try:
        await run_a_turn(Turn(serve, store, fake, memory, monkeypatch), completes)
        await within(store.idle.wait_inactive())
    finally:
        stop.set()
        await within(polling)

    monkeypatch.undo()
    await the_session_is_free(serve, store)
    assert memory.hooks == ["discard"] and memory.staged() == []


async def test_a_turn_let_go_while_its_boundary_waits_admits_the_next_send_at_once(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run has stopped: its unwinding no longer holds the session once the store let the turn go."""
    working = fake.hold("UpdateTask", lambda request: request.task.status.state == WORKING)
    fake.fail("UpdateTask", grpc.StatusCode.INTERNAL)  # the WORKING save, which the boundary waits behind, fails
    admitted_on_release: list[bool] = []
    release = store._release

    def admitting(reservation: TurnReservation) -> None:
        release(reservation)
        if not admitted_on_release:
            probe = store.reserve()
            admitted_on_release.append(probe is not None)
            if probe is not None:
                release(probe)

    monkeypatch.setattr(store, "_release", admitting)

    async def script(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await events.enqueue_event(status(context, COMPLETED))

    executor = ScriptedExecutor(staging(memory, script))
    sending = asyncio.create_task(send_unary(serve(executor), send_request("second")))
    await within(executor.stopped.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    await yield_to_the_loop()  # the boundary is published, and waits behind the WORKING save
    working.set()

    assert isinstance(await outcome_of(sending), Exception)
    assert admitted_on_release == [True]
    await the_session_is_free(serve, store)
    assert memory.hooks == ["discard"] and memory.staged() == []


# --- a cancel that ends early never frees a turn the store is still settling ------------------------------------------


Hold = tuple[asyncio.Event, Callable[[], Awaitable[object]]]


def the_commit_is_running(turn: Turn) -> Hold:
    """Hold the turn's ``BEFORE_SETTLE`` commit: the store took the boundary and is writing the turn's memory."""
    turn.memory.commit_gate = asyncio.Event()
    return turn.memory.commit_gate, turn.memory.committing.wait


def settle_task_is_in_flight(turn: Turn) -> Hold:
    """Hold the turn's ``SettleTask``: its memory is written, kagent has not published the turn yet."""
    first: list[str] = []

    def the_turns(request: Any) -> bool:
        first[:] = first or [request.task_id]
        return bool(request.task_id == first[0])

    release = turn.fake.hold("SettleTask", the_turns)
    return release, lambda: turn.fake.wait_for_call(lambda call: call[0] == "SettleTask")


async def raising_cancel(context: RequestContext, events: EventQueue) -> None:
    raise RuntimeError("the agent's cancel broke")


async def hanging_cancel(context: RequestContext, events: EventQueue) -> None:
    await asyncio.Event().wait()


async def abandon(cancel: asyncio.Task[Any]) -> None:
    """The cancel's caller goes away (its deadline, a disconnect) while the cancel waits for the task to finish."""
    await yield_to_the_loop()
    cancel.cancel()


async def let_it_raise(cancel: asyncio.Task[Any]) -> None:
    pass


async def asks(context: RequestContext, events: EventQueue) -> None:
    await events.enqueue_event(status(context, a2a_pb2.TASK_STATE_INPUT_REQUIRED))


@pytest.mark.parametrize(
    "hold",
    [
        pytest.param(the_commit_is_running, id="its-commit-is-running"),
        pytest.param(settle_task_is_in_flight, id="its-SettleTask-is-in-flight"),
    ],
)
@pytest.mark.parametrize(
    ("native_cancel", "end"),
    [
        pytest.param(None, abandon, id="the-cancel-is-abandoned"),
        pytest.param(raising_cancel, let_it_raise, id="the-cancel-raises"),
    ],
)
async def test_a_cancel_that_ends_early_never_frees_a_turn_the_store_is_settling(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[Turn], Hold],
    native_cancel: Script | None,
    end: Callable[[asyncio.Task[Any]], Awaitable[None]],
) -> None:
    release, held = hold(Turn(serve, store, fake, memory, monkeypatch))
    executor = ScriptedExecutor(staging(memory, asks))
    if native_cancel is not None:
        monkeypatch.setattr(executor, "cancel", native_cancel)
    handler = serve(executor)
    paused = asyncio.create_task(send_unary(handler, send_request("second")))
    await within(held())
    turns = store._reservation
    assert turns is not None and turns.settling == "run"

    cancel = asyncio.create_task(
        handler.on_cancel_task(a2a_pb2.CancelTaskRequest(id=executor.task_id), ServerCallContext())
    )
    await until(lambda: turns.cancelling)
    await end(cancel)
    await ended(cancel)

    # The turn's memory is still being written, or not yet published by kagent: the session is not free.
    refused = await outcome_of(send_unary(serve(ScriptedExecutor(completes)), send_request("too early")))
    assert isinstance(refused, UnsupportedOperationError), refused
    assert refused.message == "session already has active work"
    release.set()
    await outcome_of(paused)
    await the_session_is_free(serve, store)
    assert memory.hooks == ["commit"] and memory.staged() == []


@pytest.mark.parametrize(
    ("native_cancel", "end"),
    [
        pytest.param(hanging_cancel, abandon, id="the-cancel-is-abandoned"),
        pytest.param(raising_cancel, let_it_raise, id="the-cancel-raises"),
    ],
)
async def test_a_cancel_that_ends_before_the_store_took_a_boundary_frees_the_session(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
    native_cancel: Script,
    end: Callable[[asyncio.Task[Any]], Awaitable[None]],
) -> None:
    async def runs_until_cancelled(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        await asyncio.Event().wait()

    executor = ScriptedExecutor(staging(memory, runs_until_cancelled))
    monkeypatch.setattr(executor, "cancel", native_cancel)
    handler = serve(executor)
    sending = asyncio.create_task(send_unary(handler, send_request("second")))
    await within(executor.started.wait())
    await within(fake.wait_for_call(lambda call: call[0] == "UpdateTask"))
    turns = store._reservation
    assert turns is not None

    cancel = asyncio.create_task(
        handler.on_cancel_task(a2a_pb2.CancelTaskRequest(id=executor.task_id), ServerCallContext())
    )
    await until(lambda: turns.cancelling)
    await end(cancel)
    await ended(cancel)

    # The cancel is over and no boundary of the turn reached the store: the cancel's backstop lets the turn go.
    await outcome_of(sending)
    await within(executor.stopped.wait())
    await the_session_is_free(serve, store)
    assert "commit" not in memory.hooks and memory.staged() == []


# --- (L2) a resent follow-up queued behind its twin whose client left -------------------------------------------------


async def test_a_resent_follow_up_queued_behind_its_twin_whose_client_left_does_not_deadlock(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def script(context: RequestContext, events: EventQueue) -> None:
        state = a2a_pb2.TASK_STATE_INPUT_REQUIRED if context.current_task is None else COMPLETED
        await events.enqueue_event(status(context, state))

    executor = ScriptedExecutor(script)
    handler = serve(executor)
    paused = await within(send_unary(handler, send_request("question")))
    assert paused.status.state == a2a_pb2.TASK_STATE_INPUT_REQUIRED
    await within(store.idle.wait_inactive())

    # Hold the producer's read of the follow-up: the read after the one its setup makes.
    reads: list[Any] = []
    producer_reading = asyncio.Event()

    def the_producers_read(request: Any) -> bool:
        reads.append(request)
        if len(reads) == 2:
            producer_reading.set()
        return len(reads) == 2

    queued: list[Any] = []
    resend_queued = asyncio.Event()
    enqueue_request = ActiveTask.enqueue_request

    async def recorded(self: ActiveTask, request_context: RequestContext) -> Any:
        request_id = await enqueue_request(self, request_context)
        queued.append(request_context)
        if len(queued) == 2:
            resend_queued.set()
        return request_id

    monkeypatch.setattr(ActiveTask, "enqueue_request", recorded)
    read = fake.hold("GetTask", the_producers_read)
    stream = handler.on_message_send_stream(send_request("answer", task_id=paused.id), ServerCallContext())
    first_event = asyncio.create_task(anext(stream))
    await within(producer_reading.wait())
    # The stream's client leaves before the run claimed its turn; the SDK still runs the follow-up it queued.
    first_event.cancel()
    with suppress(asyncio.CancelledError, StopAsyncIteration):
        await first_event
    # Its client sends the follow-up again: the session looks free, so it is admitted, and queued behind the first.
    resent = asyncio.create_task(send_unary(handler, send_request("answer again", task_id=paused.id)))
    await within(resend_queued.wait())
    read.set()

    answered = (await ended(resent)).result()

    assert answered.status.state == COMPLETED
    assert fake.tasks[paused.id][0].status.state == COMPLETED
    await the_session_is_free(serve, store)


# --- (L3) a drain that aborts finishes, whatever still holds the session ----------------------------------------------

Unwedge = Callable[[], Awaitable[None]]


async def nothing(*_: Any) -> None:
    pass


async def nothing_releases_the_turn(turn: Turn) -> tuple[TurnReservation | None, Unwedge]:
    """A reservation that no path releases: the leak a defect not known yet would leave."""
    reservation = turn.store.reserve()
    assert reservation is not None
    return reservation, nothing


async def a_run_ignores_its_cancellation(turn: Turn) -> tuple[TurnReservation | None, Unwedge]:
    """A native run that the drain's cancellation does not stop, so its turn does not unwind in time."""
    stop = asyncio.Event()

    async def stubborn(context: RequestContext, events: EventQueue) -> None:
        await events.enqueue_event(status(context, WORKING))
        with suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
        await stop.wait()

    executor = ScriptedExecutor(stubborn)
    sending = asyncio.create_task(send_unary(turn.serve(executor), send_request("stuck")))
    await within(executor.started.wait())
    await within(turn.fake.wait_for_call(lambda call: call[0] == "UpdateTask"))

    async def unwedge() -> None:
        stop.set()
        await outcome_of(sending)

    return turn.store._reservation, unwedge


async def an_sdk_consumer_died_under_the_turn(turn: Turn) -> tuple[TurnReservation | None, Unwedge]:
    """(L1) The leak the drain met: the turn's boundary dropped by the SDK's dead consumer."""
    await the_sdk_consumer_died_before_the_boundary_was_published(turn)
    return None, nothing


@pytest.mark.parametrize(
    "wedge",
    [
        pytest.param(nothing_releases_the_turn, id="a-reservation-nothing-releases"),
        pytest.param(a_run_ignores_its_cancellation, id="a-run-that-ignores-the-abort"),
        pytest.param(an_sdk_consumer_died_under_the_turn, id="L1-an-sdk-consumer-died-under-the-turn"),
    ],
)
async def test_a_drain_completes_and_lets_the_sessions_turn_go(
    serve: Callable[[AgentExecutor], SubstrateRequestHandler],
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    memory: Memory,
    monkeypatch: pytest.MonkeyPatch,
    wedge: Callable[[Turn], Awaitable[tuple[TurnReservation | None, Unwedge]]],
) -> None:
    held, unwedge = await wedge(Turn(serve, store, fake, memory, monkeypatch))

    # A drain timeout of 0 has passed before anything can end, and the abort's grace (0 here) right after it.
    assert await within(store.drain(0)) is True

    assert held is None or not held.held
    assert [call[0] for call in fake.calls][-1] == "ReportIdle"
    await unwedge()
    await within(store.idle.wait_inactive())


# --- the tests' own bound: a send that swallows a cancellation fails the test, and does not outlive it ----------------


async def swallowing_send(created: asyncio.Event) -> str:
    """An SDK ``on_message_send``: its subscription swallows a cancellation, then it waits for its task to exist."""
    with suppress(asyncio.CancelledError):
        await asyncio.Event().wait()
    await created.wait()
    return "a stale result"


@pytest.mark.parametrize("created", [True, False], ids=["its-task-was-created", "its-task-never-is"])
async def test_the_bounded_wait_fails_a_stuck_send_and_leaves_nothing_running(
    monkeypatch: pytest.MonkeyPatch, created: bool
) -> None:
    monkeypatch.setattr(substrate_fakes, "TIMEOUT", 0.05)
    task_created = asyncio.Event()
    if created:
        task_created.set()
    send = asyncio.ensure_future(swallowing_send(task_created))

    with pytest.raises(TimeoutError):
        await within(send)

    assert send.done()  # nothing left for the loop's close to wait on
