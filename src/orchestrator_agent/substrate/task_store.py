# Copyright 2019-2025 SURF, GÉANT.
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

"""An a2a-sdk ``TaskStore`` that persists A2A tasks through the controller's session-scoped TaskStoreService.

Ported from kagent's ``kagent.adk._task_store.KAgentTaskStore``. The store keeps the TaskStore rules of the substrate
contract that a store can keep on its own; refusing sends and holding back the boundary event belong to the executor
and request handler wrapped around it, which share this store's ``draining``/``aborted`` flags, its turn reservation,
its execution lock and the ``*_KEY`` request-state entries below:

- the session runs one turn at a time, from its admission until its boundary is settled: the request handler takes the
  store's :class:`TurnReservation` when it admits a send, in the same synchronous stretch as the check that refuses a
  send while one is held, and the store lets it go once that turn's boundary is settled (after the
  ``BEFORE_SETTLE_KEY`` commit), or can no longer be (see :class:`TurnReservation` for every release). Unlike kagent's
  reference, which refuses only while a native run holds the execution lock, two sends arriving together are never
  both admitted, and no turn starts while the one before it is still committing its memory. However a turn ends, its
  reservation is let go within a bounded time: a turn whose boundary the SDK never hands to the store (its consumer
  died, or it dropped the event) frees the session once the queue is closed or after ``handoff_grace`` seconds without
  any store call made for that turn, and a drain that aborted lets it go after ``abort_grace`` seconds at the latest;
- every save is an optimistic ``CreateTask``/``UpdateTask(expected_version)``, with the versions kept per request on
  ``ServerCallContext.state`` (rule 3);
- a boundary state (completed, canceled, failed, rejected, input-required, auth-required) saved after the native run
  stopped is settled once that run has unwound, after the run's ``BEFORE_SETTLE_KEY`` hook (rule 4); a boundary that
  is not settled (its save fails, or that hook raises) runs the run's ``ON_UNSETTLED_KEY`` hook instead, and a raising
  ``BEFORE_SETTLE_KEY`` hook fails the request as a failed save does. Only the boundary the run published commits its
  work: one the SDK saves in its place (its consumer failing the task) is settled with the run's work discarded, and
  one the SDK saves while the run still goes is not settled at all;
- ``UNAVAILABLE`` and ``DEADLINE_EXCEEDED`` are retried, 4 attempts with a 0.1 s doubling back-off, nothing else is;
  a failed save cancels the request's producer and fails every later save of that request (rule 5); so does a failed
  read while a turn waits for its first save, which would otherwise keep that turn, and the session, waiting;
- the ``x-kagent-dispatch-id`` request header is forwarded as ``dispatch_id`` (rule 6);
- on SIGTERM, :meth:`KAgentTaskStore.drain` refuses new sends, lets running work finish for a bounded time, aborts what
  is left, then reports idle (rule 7). The store's :class:`~orchestrator_agent.substrate.idle.IdleMonitor` counts the
  admitted work the drain waits for (a held reservation included), and reports a runtime that woke without work when
  idle reporting is enabled.

A known gap, kept as it is: when ``SettleTask`` itself fails after the ``BEFORE_SETTLE_KEY`` hook committed the turn's
memory, the call fails with the RPC's error and the control plane keeps the boundary saved but unsettled, while the
memory on ``/data`` already holds the turn: memory is then ahead of a task kagent has not settled. The turn's
reservation is released, so the session takes the next send.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal, TypeVar, cast
from uuid import UUID

import grpc
import structlog
from a2a.server.context import ServerCallContext
from a2a.server.tasks import TaskStore
from a2a.types import a2a_pb2
from a2a.utils.errors import InternalError, InvalidParamsError
from google.protobuf.message import Message

from orchestrator_agent.settle_hook import BEFORE_SETTLE_KEY, ON_UNSETTLED_KEY, PERSISTED_KEY, BeforeSettle, OnUnsettled
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.idle import IdleActivity, IdleMonitor
from orchestrator_agent.substrate.stubs import task_store_pb2

__all__ = [
    "ABORT_GRACE_SECONDS",
    "AUTHORIZATION_METADATA",
    "BEFORE_SETTLE_KEY",
    "BOUNDARY_STATES",
    "DISPATCH_HEADER",
    "FAILED_SAVE_KEY",
    "HANDOFF_GRACE_SECONDS",
    "IDENTITY_PATH",
    "IDLE_ACTIVITY_KEY",
    "NATIVE_SETTLED_KEY",
    "ON_UNSETTLED_KEY",
    "PERSISTED_KEY",
    "PRODUCER_KEY",
    "PUBLISHED_KEY",
    "RESERVATION_KEY",
    "RUNTIME_DRAINING_REASON",
    "VERSIONS_KEY",
    "KAgentTaskStore",
    "TurnReservation",
    "discard_unsettled_work",
]

# Request-state entries the store shares with the executor and request handler wrapped around it.
# The task versions this request has read or written, by task id.
VERSIONS_KEY = "kagent.task_store.versions"
# True once the native run stopped: only then is a boundary save settled.
NATIVE_SETTLED_KEY = "kagent.task_store.native_settled"
# The asyncio.Task driving the native run; a failed save cancels it.
PRODUCER_KEY = "kagent.task_store.producer"
# The exception of a failed save; every later save of the request fails without calling the controller.
FAILED_SAVE_KEY = "kagent.task_store.failed_save"
# The request's IdleActivity; a settled boundary save reports the settlement to it.
IDLE_ACTIVITY_KEY = "kagent.task_store.idle_activity"
# The TurnReservation the request handler took when it admitted the request's send.
RESERVATION_KEY = "kagent.task_store.reservation"
# The status of the boundary the request's run published; a boundary saved with another status is not the run's.
PUBLISHED_KEY = "kagent.task_store.published"

# Mirror RuntimeIdentityPath and DispatchHeader in kagent's go/api/a2a/runtime.go.
IDENTITY_PATH = Path("/run/kagent/identity/name")
DISPATCH_HEADER = "x-kagent-dispatch-id"
# Mirror RuntimeDrainingReason in go/api/a2a/runtime.go. The reason code travels as the error message.
RUNTIME_DRAINING_REASON = "KAGENT_RUNTIME_DRAINING"
# kagent's substrate replaces the placeholder with the calling actor's token; credentials never reach the runtime.
AUTHORIZATION_METADATA = (("authorization", "Bearer placeholder"),)

BOUNDARY_STATES: frozenset[a2a_pb2.TaskState] = frozenset(
    {
        a2a_pb2.TASK_STATE_COMPLETED,
        a2a_pb2.TASK_STATE_CANCELED,
        a2a_pb2.TASK_STATE_FAILED,
        a2a_pb2.TASK_STATE_REJECTED,
        a2a_pb2.TASK_STATE_INPUT_REQUIRED,
        a2a_pb2.TASK_STATE_AUTH_REQUIRED,
    }
)
_ACTIVE_STATES = frozenset({a2a_pb2.TASK_STATE_SUBMITTED, a2a_pb2.TASK_STATE_WORKING})

_RETRYABLE_CODES = frozenset({grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED})
_ATTEMPTS = 4
_BACKOFF_SECONDS = 0.1
# How long a turn whose run published its boundary waits for the SDK to hand that boundary to the store, counted while
# the store makes no call (a read or a save) for that turn; each such call is bounded by its retries and timeouts. The
# SDK's consumer only moves the turn's events between queues in between, so a boundary not taken by then was dropped,
# and the turn ends unsettled. Calls made for other requests (a client polling a task) do not count.
HANDOFF_GRACE_SECONDS = 30.0
# How long a drain that aborted the turns still going waits for them to be settled (their FAILED save and SettleTask)
# before it lets the session's turn go and reports idle all the same; the control plane refuses a busy report.
ABORT_GRACE_SECONDS = 30.0

logger = structlog.get_logger(__name__)

_Response = TypeVar("_Response", bound=Message)
_Sleep = Callable[[float], Awaitable[object]]
_SaveRequest = task_store_pb2.TaskStoreServiceCreateTaskRequest | task_store_pb2.TaskStoreServiceUpdateTaskRequest
_SaveResponse = task_store_pb2.TaskStoreServiceCreateTaskResponse | task_store_pb2.TaskStoreServiceUpdateTaskResponse


def _stop_producer(context: ServerCallContext) -> None:
    """Cancel the request's native run, unless the caller is that run itself."""
    producer: asyncio.Task[Any] | None = context.state.get(PRODUCER_KEY)
    if producer is not None and producer is not asyncio.current_task():
        producer.cancel()


async def discard_unsettled_work(context: ServerCallContext) -> None:
    """Forget the request's turn: drop its ``BEFORE_SETTLE_KEY`` commit and run its ``ON_UNSETTLED_KEY`` hook, once.

    Used wherever a turn's boundary will not be settled, so nothing of that turn is committed later. The hook's
    failure is logged and never hides the error that led here.
    """
    context.state.pop(BEFORE_SETTLE_KEY, None)
    on_unsettled: OnUnsettled | None = context.state.pop(ON_UNSETTLED_KEY, None)
    if on_unsettled is None:
        return
    try:
        await on_unsettled()
    except Exception:
        logger.exception("the run's work could not be discarded after its boundary failed to settle")


def _first_save_pending(context: ServerCallContext) -> bool:
    """Whether the request's native run is waiting for its turn's first save (rule 2)."""
    persisted: asyncio.Event | None = context.state.get(PERSISTED_KEY)
    return persisted is not None and not persisted.is_set()


class _Calls:
    """The store calls (reads and saves) made for one turn: how many are in flight, and how many have ended."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.ended = 0

    @contextmanager
    def counting(self) -> Iterator[None]:
        self.in_flight += 1
        try:
            yield
        finally:
            self.in_flight -= 1
            self.ended += 1


def _counted(context: ServerCallContext) -> AbstractContextManager[None]:
    """Count a store call of the request toward its turn's handoff grace, when the request has a turn."""
    reservation: TurnReservation | None = context.state.get(RESERVATION_KEY)
    return reservation.calls.counting() if reservation is not None else nullcontext()


class TurnReservation:
    """The session's one turn, held from the admission of its send until its boundary is settled or abandoned.

    :meth:`KAgentTaskStore.reserve` takes it synchronously, so of two sends arriving together only one is admitted. It
    is released, by whichever comes first:

    - the store, once the turn's boundary is settled (after the ``BEFORE_SETTLE_KEY`` commit), or once its
      ``SettleTask`` failed after that commit;
    - the store, when a save of the turn can no longer lead to a commit: an RPC that failed or may have failed (every
      later save of the request is refused), a boundary whose save failed before its RPC (its commit is dropped), and
      a save refused because an earlier one failed;
    - the store, when the boundary of a cancel of the turn's task is settled, or its save fails (found by task id);
    - the store, once it settled a boundary the SDK saved in place of the run's (its consumer failed the task after
      the run stopped), the run's work discarded;
    - the executor, when the turn's run ended without publishing a boundary (it raised, was cancelled, was stopped
      because the SDK's queue closed under it, or never started, its first save never landing or the queue closing
      first), after dropping the turn's commit; and when the run published its boundary but the SDK never handed it to
      the store: its queue closed first (its consumer died), or :data:`HANDOFF_GRACE_SECONDS` passed without a store
      call for the turn; unless a cancel of the task is under way, whose boundary releases it;
    - the request handler, when the request ended before the executor took the turn (an error before any producer
      started, a refused follow-up, a client gone during setup), and when the handler is closed;
    - the handler of a cancel of the turn's task, when that cancel ended before the store took a boundary of the turn;
    - a drain that aborted the turns still going, :data:`ABORT_GRACE_SECONDS` later at the latest.

    A release is idempotent and acts only while this reservation is the one held, so a late release never frees the
    next turn's; whatever releases a turn before the store took its boundary drops the turn's commit first, so a late
    settle of that turn commits nothing. A run whose reservation a backstop released before the run began takes it
    again before running (:meth:`KAgentTaskStore.claim`): it waits for the turn that holds the session, unless that turn
    is an unclaimed one of the same task, which the SDK queued behind this run and which waits for it instead. While
    held it counts as admitted work for the idle monitor, so a drain waits for the turn's settlement too.
    """

    def __init__(self, store: KAgentTaskStore, task_id: str | None) -> None:
        self._store = store
        # A follow-up names its task when it is admitted; a new task's id is known once the executor claims the turn.
        self.task_id = task_id
        # Whether the executor took the turn; until then the request handler releases it when the request ends.
        self.claimed = False
        # Whether a cancel of the task is under way; the cancel's boundary releases the reservation then.
        self.cancelling = False
        # Set when the store begins settling a boundary of the turn, after which the store releases the turn itself:
        # "run" for the boundary the run published, whose commit is made; "sdk" for one the SDK saved in its place.
        self.settling: Literal["run", "sdk"] | None = None
        # Set when the turn is released or the store takes its boundary: wakes a run waiting for that.
        self._changed = asyncio.Event()
        # The store calls made for the turn: progress that holds off the handoff grace.
        self.calls = _Calls()
        self._activity: IdleActivity | None = None

    @property
    def held(self) -> bool:
        return self._store._reservation is self

    def release(self) -> None:
        """End the turn's hold on the session, if it still has it."""
        self._store._release(self)


class KAgentTaskStore(TaskStore):
    """Persist SDK tasks over gRPC with request-local optimistic versions.

    ``sleep`` is the retry back-off's sleep, replaceable so tests need not wait; ``handoff_grace`` and ``abort_grace``
    bound how long a turn can keep the session when the SDK drops its boundary or a drain aborted it (see
    :data:`HANDOFF_GRACE_SECONDS` and :data:`ABORT_GRACE_SECONDS`).
    """

    def __init__(
        self,
        client: ControllerClient,
        identity_path: Path = IDENTITY_PATH,
        *,
        sleep: _Sleep = asyncio.sleep,
        handoff_grace: float = HANDOFF_GRACE_SECONDS,
        abort_grace: float = ABORT_GRACE_SECONDS,
    ) -> None:
        self.client = client
        self.identity_path = identity_path
        self._sleep = sleep
        self._handoff_grace = handoff_grace
        self._abort_grace = abort_grace
        # Set by the drain: ``draining`` refuses new sends, ``aborted`` fails native runs still going.
        self.draining = False
        self.aborted = False
        # The turn the session runs, from its admission until its boundary is settled; a send while held is refused.
        self._reservation: TurnReservation | None = None
        self._reservation_free = asyncio.Event()
        self._reservation_free.set()
        # Held by the executor around each native run; a send while it is held is refused too, so a turn released
        # early (it can commit nothing more) never overlaps the unwinding of its run.
        self._execution_lock = asyncio.Lock()
        # Set when the native run of a task has unwound; a boundary save waits for it before settling.
        self._executions: dict[str, asyncio.Event] = {}
        # The agent run of each turn still going, which a drain abort cancels.
        self._running_turns: set[asyncio.Task[None]] = set()
        # Counts admitted work for the drain; it reports a woken runtime as idle only once enabled.
        self.idle = IdleMonitor(None, self._session_id, self.report_idle)

    def enable_idle_reporting(
        self, timeout: float, *, sleep: _Sleep = asyncio.sleep, jitter: Callable[[], float] = random.random
    ) -> IdleMonitor:
        """Report a woken runtime that got no work for ``timeout`` seconds as idle; call before serving."""
        self.idle = IdleMonitor(timeout, self._session_id, self.report_idle, sleep=sleep, jitter=jitter)
        return self.idle

    async def drain(self, timeout: float) -> bool:
        """Finish in-flight work after SIGTERM, then ask to be suspended (rule 7).

        New sends are refused from now on. A turn still running after ``timeout`` seconds is aborted, and fails
        telling the user to send the message again; the idle report follows once it is settled, or ``abort_grace``
        seconds later all the same, so the drain ends within ``timeout + abort_grace`` seconds and the idle report.
        Returns whether the control plane accepted the idle report, and so will suspend this runtime, which ends it;
        when it did not, nothing will, and the process may exit.
        """
        self.draining = True
        try:
            await asyncio.wait_for(self.idle.wait_inactive(), timeout)
        except TimeoutError:
            await self._abort()
        return await self.idle.report_now()

    async def _abort(self) -> None:
        """Fail the turns still going; once they are settled, or ``abort_grace`` seconds later, free the session.

        New sends are refused while draining, so letting the session's turn go cannot start another turn; and an
        aborted run commits nothing.
        """
        self.aborted = True
        self.cancel_running_turns()
        try:
            await asyncio.wait_for(self.idle.wait_inactive(), self._abort_grace)
        except TimeoutError:
            logger.warning(
                "aborted work outlasted the drain's grace; the session's turn is let go", grace=self._abort_grace
            )
            self.release_reservation()

    def cancel_running_turns(self) -> None:
        """Cancel the agent run of each turn still going; the drain does this once its deadline passed."""
        for turn in self._running_turns:
            turn.cancel()

    def reserve(self, task_id: str | None = None) -> TurnReservation | None:
        """Take the session's turn for a send, or ``None`` while a turn holds it or a native run still unwinds.

        It never awaits: the check and the taking are one step, so two sends arriving together cannot both get it.
        """
        if self._reservation is not None or self._execution_lock.locked():
            return None
        reservation = TurnReservation(self, task_id)
        self._hold(reservation)
        return reservation

    async def claim(self, reservation: TurnReservation, task_id: str) -> None:
        """The executor starts ``reservation``'s turn of ``task_id``: hold it, taking it again if a backstop let it go.

        A backstop releases a reservation whose request ended before its run began; should the SDK still run that
        request, the run waits here until the session is free again, so it never overlaps another turn. It does not wait
        for an unclaimed turn of the same task: the SDK runs one request of a task at a time, so that turn's run is
        queued behind this one and would wait for it in turn. This run takes the session over; the other claims it
        again when its own run begins.
        """
        reservation.task_id = task_id
        reservation.claimed = True
        while not reservation.held:
            match self._reservation:
                case None:
                    self._hold(reservation)
                case held if held.task_id == task_id and not held.claimed:
                    self._release(held)
                    self._hold(reservation)
                case _:
                    await self._reservation_free.wait()

    def reservation_for(self, task_id: str) -> TurnReservation | None:
        """The held reservation, when it is the turn of ``task_id``."""
        reservation = self._reservation
        return reservation if reservation is not None and reservation.task_id == task_id else None

    def release_reservation(self) -> None:
        """Release whatever turn holds the session; the request handler does this when it is closed."""
        if self._reservation is not None:
            self._reservation.release()

    def _hold(self, reservation: TurnReservation) -> None:
        self._reservation = reservation
        self._reservation_free.clear()
        reservation._changed.clear()
        reservation._activity = self.idle.begin()

    def _release(self, reservation: TurnReservation) -> None:
        if self._reservation is not reservation:
            return
        self._reservation = None
        self._reservation_free.set()
        reservation._changed.set()
        activity, reservation._activity = reservation._activity, None
        if activity is not None:
            activity()

    async def wait_for_handoff(self, reservation: TurnReservation, closed: asyncio.Future[None]) -> None:
        """Wait, once ``reservation``'s run published its boundary, until the store takes a boundary of the turn.

        Returns early when the store no longer can: the turn was released (a save of it failed, the handler closed), the
        SDK's event queue is ``closed`` (its consumer is gone and dropped what was queued), or ``handoff_grace`` seconds
        passed during which no store call for the turn was in flight or ended. The caller ends a turn not taken.
        """
        ended: int | None = None
        while self._awaiting_handoff(reservation, closed, ended):
            ended = reservation.calls.ended
            changed = asyncio.ensure_future(reservation._changed.wait())
            either: set[asyncio.Future[Any]] = {changed, closed}
            try:
                await asyncio.wait(either, timeout=self._handoff_grace, return_when=asyncio.FIRST_COMPLETED)
            finally:
                changed.cancel()
                await asyncio.wait({changed})

    def _awaiting_handoff(self, reservation: TurnReservation, closed: asyncio.Future[None], ended: int | None) -> bool:
        """Whether the store may still take the turn's boundary: nothing ended the wait, and the SDK made progress."""
        calls = reservation.calls
        progressed = ended is None or calls.in_flight > 0 or calls.ended != ended
        return reservation.settling is None and reservation.held and not closed.done() and progressed

    @staticmethod
    def _settling(task: a2a_pb2.Task, context: ServerCallContext) -> Literal["run", "sdk"] | None:
        """Whose boundary this save settles, if it settles one; the request's turn learns that the store took it.

        A boundary is settled once the run has stopped; one the SDK saves while the run still goes (its consumer failing
        the task under it) is not. It is the run's own unless the run published another one. From here on the store
        releases the turn, however the save ends (a cancelled settle aside, which closing the handler releases).
        """
        if task.status.state not in BOUNDARY_STATES or not context.state.get(NATIVE_SETTLED_KEY):
            return None
        settling: Literal["run", "sdk"] = (
            "run" if context.state.get(PUBLISHED_KEY, task.status) == task.status else "sdk"
        )
        reservation: TurnReservation | None = context.state.get(RESERVATION_KEY)
        if reservation is not None and reservation.held:
            reservation.settling = settling
            reservation._changed.set()
        return settling

    def _release_turn(self, task_id: str, context: ServerCallContext) -> None:
        """Release the reservation of the request saving ``task_id``, or, for a cancel's request, that task's turn."""
        reservation: TurnReservation | None = context.state.get(RESERVATION_KEY) or self.reservation_for(task_id)
        if reservation is not None:
            reservation.release()

    async def has_session(self) -> bool:
        """Report whether this runtime serves a session, rather than a local run or a template being prepared."""
        try:
            await self._session_id()
        except (InternalError, OSError, ValueError):
            return False
        return True

    async def report_idle(self, session_id: str) -> None:
        """Ask the control plane to suspend this session; the caller owns retries, since a busy session needs many."""
        await self.client.task_store.ReportIdle(
            task_store_pb2.TaskStoreServiceReportIdleRequest(session_id=session_id),
            timeout=self.client.timeout,
            metadata=AUTHORIZATION_METADATA,
        )

    async def save(self, task: a2a_pb2.Task, context: ServerCallContext) -> None:
        with _counted(context):
            await self._save(task, context)

    async def _save(self, task: a2a_pb2.Task, context: ServerCallContext) -> None:
        if failure := context.state.get(FAILED_SAVE_KEY):
            # Once a save is uncertain, the SDK must not replace that mutation
            # with a synthetic FAILED update at the same expected version.
            self._release_turn(task.id, context)
            raise InternalError("task persistence failed") from failure
        # Read before anything is awaited: the SDK mutates its cached task in place.
        boundary = task.status.state in BOUNDARY_STATES
        settling = self._settling(task, context)
        try:
            session_id, method, request = await self._save_request(task, context)
        except (Exception, asyncio.CancelledError):
            # Nothing reached the controller, so nothing is uncertain. The native run still stops: it must not
            # work past a failed save, nor wait forever for a first save that will not land. A boundary that is not
            # saved is not settled: the run's staged work is discarded, so the turn can commit nothing any more.
            _stop_producer(context)
            if boundary:
                await discard_unsettled_work(context)
                self._release_turn(task.id, context)
            raise
        # The state this save persists, from the request's copy of the task.
        state = request.task.status.state
        try:
            result: _SaveResponse = await self._call(method, request)
        except (Exception, asyncio.CancelledError) as failure:
            # A cancelled save is as uncertain as a failed one: it may have committed.
            context.state[FAILED_SAVE_KEY] = failure
            # The SDK closes its event queue on a store error but awaits the producer. Stop the native
            # run too: it must not keep issuing tool work after persistence became unavailable or conflicted.
            _stop_producer(context)
            if state in BOUNDARY_STATES:
                await discard_unsettled_work(context)
            # Every later save of this request is refused, so nothing of its turn is committed any more.
            self._release_turn(task.id, context)
            raise
        # Re-read the map: a cancellation drops this request's versions while a save is in flight.
        self._versions(context)[task.id] = result.version
        if state in _ACTIVE_STATES and (persisted := context.state.get(PERSISTED_KEY)):
            persisted.set()
        if settling is not None:
            try:
                await self._settle(task.id, session_id, result.version, context, own=settling == "run")
            except Exception:
                # The commit failed and was discarded, or it was made and SettleTask failed: either way the turn
                # is over. (A cancelled settle may still be committing; closing the handler releases it then.)
                self._release_turn(task.id, context)
                raise
            activity: IdleActivity | None = context.state.get(IDLE_ACTIVITY_KEY)
            if activity is not None:
                activity.settled()
            self._release_turn(task.id, context)

    async def _save_request(
        self, task: a2a_pb2.Task, context: ServerCallContext
    ) -> tuple[str, Callable[..., Awaitable[_SaveResponse]], _SaveRequest]:
        """The session id, the RPC and the request saving ``task`` at this request's version of it."""
        versions = self._versions(context)
        if task.id not in versions:
            await self.get(task.id, context)
        version = versions[task.id]
        # An empty header is no dispatch id: the controller rejects one that is not a uuid.
        dispatch_id = context.state.get("headers", {}).get(DISPATCH_HEADER) or None
        # Build the request, which copies the task, before awaiting anything: the SDK mutates its cached protobuf
        # task in place meanwhile.
        method: Callable[..., Awaitable[_SaveResponse]]
        request: _SaveRequest
        if version == 0:
            method = self.client.task_store.CreateTask
            request = task_store_pb2.TaskStoreServiceCreateTaskRequest(task=task, dispatch_id=dispatch_id)
        else:
            method = self.client.task_store.UpdateTask
            request = task_store_pb2.TaskStoreServiceUpdateTaskRequest(
                task=task, expected_version=version, dispatch_id=dispatch_id
            )
        request.session_id = await self._session_id()
        return request.session_id, method, request

    async def get(self, task_id: str, context: ServerCallContext) -> a2a_pb2.Task | None:
        try:
            with _counted(context):
                return await self._get(task_id, context)
        except (Exception, asyncio.CancelledError):
            # The SDK reads the task before a new turn's first save. Should that read fail, the save never runs,
            # and the native run, waiting for it while holding the execution lock, would block the session.
            if _first_save_pending(context):
                _stop_producer(context)
            raise

    async def _get(self, task_id: str, context: ServerCallContext) -> a2a_pb2.Task | None:
        request = task_store_pb2.TaskStoreServiceGetTaskRequest(session_id=await self._session_id(), task_id=task_id)
        try:
            response: task_store_pb2.TaskStoreServiceGetTaskResponse = await self._call(
                self.client.task_store.GetTask, request
            )
        except grpc.aio.AioRpcError as error:
            if error.code() != grpc.StatusCode.NOT_FOUND:
                raise
            self._versions(context).setdefault(task_id, 0)
            return None
        self._versions(context).setdefault(task_id, response.stored.version)
        return response.stored.task

    async def list(self, params: a2a_pb2.ListTasksRequest, context: ServerCallContext) -> a2a_pb2.ListTasksResponse:
        request = task_store_pb2.TaskStoreServiceListTasksRequest(session_id=await self._session_id(), request=params)
        response: task_store_pb2.TaskStoreServiceListTasksResponse = await self._call(
            self.client.task_store.ListTasks, request
        )
        return response.result

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        raise InvalidParamsError("task retention is managed by the session API")

    async def _settle(
        self, task_id: str, session_id: str, version: int, context: ServerCallContext, *, own: bool
    ) -> None:
        """Publish a saved boundary state once the native run has unwound and the run's hook has run.

        A boundary that is not the run's ``own`` commits nothing of the run: its work is discarded instead.
        """
        # Cancellation may save its boundary while the original execution is
        # still unwinding. Keep it unpublished until native cleanup ends.
        if finished := self._executions.get(task_id):
            await finished.wait()
        if not own:
            await discard_unsettled_work(context)
        before_settle: BeforeSettle | None = context.state.get(BEFORE_SETTLE_KEY)
        if before_settle is not None:
            try:
                await before_settle()
            except Exception as failure:
                # The boundary landed but is not settled. Fail the request's later saves, so the SDK's fallback FAILED
                # save cannot overwrite the saved boundary, and surface the failure to the caller.
                context.state[FAILED_SAVE_KEY] = failure
                await discard_unsettled_work(context)
                raise InternalError("task persistence failed") from failure
        await self._call(
            self.client.task_store.SettleTask,
            task_store_pb2.TaskStoreServiceSettleTaskRequest(session_id=session_id, task_id=task_id, version=version),
        )

    async def _session_id(self) -> str:
        """The session uuid from this runtime's identity, ``session-<uuid>``."""
        name = (await asyncio.to_thread(self.identity_path.read_text)).strip()
        if not name.startswith("session-"):
            raise InternalError("unexpected runtime actor name")
        try:
            return str(UUID(name.removeprefix("session-")))
        except ValueError as error:
            raise InternalError("unexpected runtime actor name") from error

    async def _call(self, method: Callable[..., Awaitable[_Response]], request: Message, attempt: int = 0) -> _Response:
        """Call a controller RPC, retrying only transient failures with a doubling back-off."""
        try:
            return await method(request, timeout=self.client.timeout, metadata=AUTHORIZATION_METADATA)
        except grpc.aio.AioRpcError as error:
            if error.code() not in _RETRYABLE_CODES or attempt == _ATTEMPTS - 1:
                raise
        await self._sleep(_BACKOFF_SECONDS * 2**attempt)
        return await self._call(method, request, attempt + 1)

    @staticmethod
    def _versions(context: ServerCallContext) -> dict[str, int]:
        return cast(dict[str, int], context.state.setdefault(VERSIONS_KEY, {}))
