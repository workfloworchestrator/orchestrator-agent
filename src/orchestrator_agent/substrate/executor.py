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

"""The executor wrapper that orders a turn's events around its native run, so ``KAgentTaskStore`` can keep its rules.

Ported from kagent's ``kagent.core.a2a._task_store._SettledExecutor``. Around the wrapped (native) executor it:

- saves SUBMITTED, or WORKING for a follow-up, and waits until that save landed before any native work (rule 2);
- passes the run's events on, but holds back its boundary event (completed, canceled, failed, rejected,
  input-required, auth-required) until the run has stopped, then publishes it; the store settles it once the run has
  unwound (rule 4). An event after the boundary is an error;
- claims the turn reservation the request handler took when it admitted the send (see
  :class:`~orchestrator_agent.substrate.task_store.TurnReservation`), and runs one native run at a time per runtime,
  under the store's execution lock;
- when a run ends without publishing a boundary (it raised, was cancelled, or never started), drops the turn's
  commit and runs its discard hook before the run counts as unwound, then releases the turn's reservation, since
  the store has nothing of that turn left to settle (a cancel's boundary releases it instead);
- holds an idle activity for the whole execution, so a non-blocking send that returns early does not count the
  runtime idle while its turn goes on, and the turn's settlement reaches the idle monitor;
- runs each turn's agent run as its own task, so a drain that ran out of time can cancel it; a run the drain aborted
  ends as FAILED with :data:`RUNTIME_DRAIN_ABORTED_MESSAGE` instead of its own boundary (rule 7), and the commit it
  left is dropped and its discard hook run first, so settling that failure commits nothing of the turn.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Coroutine
from typing import Any, TypeAlias, TypeVar, cast

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import Event, EventQueue
from a2a.types import a2a_pb2
from a2a.utils.errors import InternalError
from google.protobuf.message import Message

from orchestrator_agent.substrate.task_store import (
    BOUNDARY_STATES,
    IDLE_ACTIVITY_KEY,
    NATIVE_SETTLED_KEY,
    PERSISTED_KEY,
    PRODUCER_KEY,
    RESERVATION_KEY,
    VERSIONS_KEY,
    KAgentTaskStore,
    TurnReservation,
    discard_unsettled_work,
)

__all__ = ["RUNTIME_DRAIN_ABORTED_MESSAGE", "SettledExecutor"]

# Mirror RuntimeDrainAbortedMessage in kagent's go/api/a2a/runtime.go.
RUNTIME_DRAIN_ABORTED_MESSAGE = "The agent's worker shut down before this turn finished. Send the message again."

_Boundary: TypeAlias = a2a_pb2.Task | a2a_pb2.TaskStatusUpdateEvent
_Operation: TypeAlias = Callable[[RequestContext, EventQueue], Coroutine[Any, Any, None]]
_Copied = TypeVar("_Copied", bound=Message)


def _copy(message: _Copied) -> _Copied:
    copy = type(message)()
    copy.CopyFrom(message)
    return copy


def _drain_aborted_event(context: RequestContext) -> a2a_pb2.TaskStatusUpdateEvent:
    """The FAILED status ending a turn the drain deadline interrupted, telling the user to send again."""
    return a2a_pb2.TaskStatusUpdateEvent(
        task_id=context.task_id,
        context_id=context.context_id,
        status=a2a_pb2.TaskStatus(
            state=a2a_pb2.TASK_STATE_FAILED,
            message=a2a_pb2.Message(
                message_id=str(uuid.uuid4()),
                role=a2a_pb2.ROLE_AGENT,
                task_id=context.task_id,
                context_id=context.context_id,
                parts=[a2a_pb2.Part(text=RUNTIME_DRAIN_ABORTED_MESSAGE)],
            ),
        ),
    )


class _BoundaryQueue(EventQueue):
    """The queue a native run writes to: passes its events on and keeps its boundary event back.

    While a drain has aborted a cancelable run, its other events are dropped: the run's turn is about to fail.
    """

    def __init__(self, events: EventQueue, store: KAgentTaskStore, *, cancelable: bool) -> None:
        self._events = events
        self._store = store
        self._cancelable = cancelable
        self.boundary: _Boundary | None = None
        # Whether the run reached its boundary before a drain aborted it.
        self.reached = False

    async def enqueue_event(self, event: Event) -> None:
        if self.boundary is not None:
            raise InternalError("runtime emitted an event after its final boundary")
        match event:
            case a2a_pb2.Task() | a2a_pb2.TaskStatusUpdateEvent() if event.status.state in BOUNDARY_STATES:
                self.boundary = _copy(event)
                self.reached = not self._store.aborted
            case _ if not (self._cancelable and self._store.aborted):
                await self._events.enqueue_event(event)


class SettledExecutor(AgentExecutor):
    """Hold a native executor's boundary event until its run has stopped, and persist its turn before it starts."""

    def __init__(self, executor: AgentExecutor, store: KAgentTaskStore) -> None:
        self.executor = executor
        self.store = store

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        end_activity = self.store.idle.begin()
        state = context.call_context.state
        state[IDLE_ACTIVITY_KEY] = end_activity
        reservation: TurnReservation | None = state.get(RESERVATION_KEY)
        published = False
        try:
            if reservation is not None:
                # The SDK has resolved the task id before it executes a request.
                await self.store.claim(reservation, cast(str, context.task_id))
            # The reservation admits one turn at a time; the lock keeps a turn released early (it can commit nothing
            # more) from overlapping the unwinding of its run.
            async with self.store._execution_lock:
                published = await self._execute(context, event_queue)
        finally:
            # A run that published no boundary leaves the store nothing to settle, so its turn ends here; while a
            # cancel of the task is under way, that cancel's boundary ends it instead.
            if reservation is not None and not published and not reservation.cancelling:
                reservation.release()
            end_activity()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        # The cancel's boundary, saved on the cancel's request, releases the turn it ends.
        if (reservation := self.store.reservation_for(cast(str, context.task_id))) is not None:
            reservation.cancelling = True
        # Cancellation takes over the SDK's cached writer. Its preflight read can precede a save of the execution still
        # in flight, so read the version at the next serialised save instead of keeping that earlier read.
        context.call_context.state.pop(VERSIONS_KEY, None)
        await self._run(self.executor.cancel, context, event_queue, cancelable=False)

    async def _execute(self, context: RequestContext, events: EventQueue) -> bool:
        """Persist the turn, then run it; whether it published a boundary for the store to settle."""
        # The SDK has resolved the task id before it executes a request.
        task_id = cast(str, context.task_id)
        finished = asyncio.Event()
        self.store._executions[task_id] = finished
        persisted = asyncio.Event()
        state = context.call_context.state
        state[PERSISTED_KEY] = persisted
        state[NATIVE_SETTLED_KEY] = False
        state[PRODUCER_KEY] = asyncio.current_task()
        published = False
        try:
            # Native side effects wait for the turn's first save, so a snapshot or lifecycle transaction of the
            # session sees the active work.
            await events.enqueue_event(self._initial_event(context))
            await persisted.wait()
            published = await self._run(self.executor.execute, context, events, cancelable=True)
        finally:
            try:
                if not published:
                    # Nothing will settle this turn: nothing of it may be committed later either.
                    await discard_unsettled_work(context.call_context)
            finally:
                finished.set()
                del self.store._executions[task_id]
        return published

    @staticmethod
    def _initial_event(context: RequestContext) -> _Boundary:
        """SUBMITTED with the message for a new task; WORKING for a follow-up of a waiting one."""
        match context.current_task:
            case None:
                return a2a_pb2.Task(
                    id=context.task_id,
                    context_id=context.context_id,
                    status=a2a_pb2.TaskStatus(state=a2a_pb2.TASK_STATE_SUBMITTED),
                    history=[context.message] if context.message is not None else [],
                )
            case current:
                # The SDK updates its cached task in place; the native executor needs the waiting status and
                # message as they were, to validate the human's reply.
                context.current_task = _copy(current)
                return a2a_pb2.TaskStatusUpdateEvent(
                    task_id=context.task_id,
                    context_id=context.context_id,
                    status=a2a_pb2.TaskStatus(state=a2a_pb2.TASK_STATE_WORKING),
                )

    async def _run(
        self, operation: _Operation, context: RequestContext, events: EventQueue, *, cancelable: bool
    ) -> bool:
        """Run a native operation, then publish its boundary, or the drain's failure for a run the drain aborted.

        Returns whether a boundary was published.
        """
        state = context.call_context.state
        state[NATIVE_SETTLED_KEY] = False
        state[PRODUCER_KEY] = asyncio.current_task()
        queue = _BoundaryQueue(events, self.store, cancelable=cancelable)
        try:
            run = operation(context, queue)
            await (self._run_cancelable(run) if cancelable else run)
        finally:
            state[NATIVE_SETTLED_KEY] = True
        # A run the drain interrupted may end with its own status for the cancellation: the drain's failure, which
        # tells the user to send again, replaces it.
        aborted = cancelable and self.store.aborted and not queue.reached
        if aborted:
            # The turn fails: whatever commit its run left must not be made when that failure is settled.
            await discard_unsettled_work(context.call_context)
        boundary = _drain_aborted_event(context) if aborted else queue.boundary
        if boundary is None:
            return False
        await events.enqueue_event(boundary)
        return True

    async def _run_cancelable(self, agent_run: Coroutine[Any, Any, None]) -> None:
        """Run the turn's agent run as its own task, so the drain can cancel just that run."""
        if self.store.aborted:
            agent_run.close()
            return
        await self._await_turn(agent_run)

    async def _await_turn(self, agent_run: Coroutine[Any, Any, None]) -> None:
        """Await the turn's task, ending quietly when the drain cancelled it."""
        turn = asyncio.create_task(agent_run)
        self.store._running_turns.add(turn)
        try:
            # Cancelling this task (the SDK's producer) still cancels the awaited turn.
            await turn
        except asyncio.CancelledError:
            current = asyncio.current_task()
            # Swallow only the drain's cancellation of the turn, never a cancellation of this task.
            if not (self.store.aborted and turn.cancelled()) or (current is not None and current.cancelling()):
                raise
        finally:
            self.store._running_turns.discard(turn)
