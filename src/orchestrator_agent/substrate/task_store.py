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
and request handler wrapped around it, which share this store's ``draining``/``aborted`` flags, its execution lock and
the ``*_KEY`` request-state entries below:

- every save is an optimistic ``CreateTask``/``UpdateTask(expected_version)``, with the versions kept per request on
  ``ServerCallContext.state`` (rule 3);
- a boundary state (completed, canceled, failed, rejected, input-required, auth-required) saved after the native run
  stopped is settled once that run has unwound, after the run's ``BEFORE_SETTLE_KEY`` hook (rule 4); a boundary that
  is not settled (its save fails, or that hook raises) runs the run's ``ON_UNSETTLED_KEY`` hook instead, and a raising
  ``BEFORE_SETTLE_KEY`` hook fails the request as a failed save does;
- ``UNAVAILABLE`` and ``DEADLINE_EXCEEDED`` are retried, 4 attempts with a 0.1 s doubling back-off, nothing else is;
  a failed save cancels the request's producer and fails every later save of that request (rule 5); so does a failed
  read while a turn waits for its first save, which would otherwise keep that turn, and the session, waiting;
- the ``x-kagent-dispatch-id`` request header is forwarded as ``dispatch_id`` (rule 6);
- on SIGTERM, :meth:`KAgentTaskStore.drain` refuses new sends, lets running work finish for a bounded time, aborts what
  is left, then reports idle (rule 7). The store's :class:`~orchestrator_agent.substrate.idle.IdleMonitor` counts the
  admitted work the drain waits for, and reports a runtime that woke without work when idle reporting is enabled.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar, cast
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
    "AUTHORIZATION_METADATA",
    "BEFORE_SETTLE_KEY",
    "BOUNDARY_STATES",
    "DISPATCH_HEADER",
    "FAILED_SAVE_KEY",
    "IDENTITY_PATH",
    "IDLE_ACTIVITY_KEY",
    "NATIVE_SETTLED_KEY",
    "ON_UNSETTLED_KEY",
    "PERSISTED_KEY",
    "PRODUCER_KEY",
    "RUNTIME_DRAINING_REASON",
    "VERSIONS_KEY",
    "KAgentTaskStore",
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


async def _unsettled(context: ServerCallContext) -> None:
    """Run the request's ``ON_UNSETTLED_KEY`` hook, once; its failure is logged and never hides the save's own."""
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


class KAgentTaskStore(TaskStore):
    """Persist SDK tasks over gRPC with request-local optimistic versions.

    ``sleep`` is the retry back-off's sleep, replaceable so tests need not wait.
    """

    def __init__(
        self, client: ControllerClient, identity_path: Path = IDENTITY_PATH, *, sleep: _Sleep = asyncio.sleep
    ) -> None:
        self.client = client
        self.identity_path = identity_path
        self._sleep = sleep
        # Set by the drain: ``draining`` refuses new sends, ``aborted`` fails native runs still going.
        self.draining = False
        self.aborted = False
        # Held by the executor around each native run; a send while it is held is refused.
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
        telling the user to send the message again. Returns whether the control plane accepted the idle report, and
        so will suspend this runtime, which ends it; when it did not, nothing will, and the process may exit.
        """
        self.draining = True
        try:
            await asyncio.wait_for(self.idle.wait_inactive(), timeout)
        except TimeoutError:
            self.aborted = True
            self.cancel_running_turns()
            await self.idle.wait_inactive()
        return await self.idle.report_now()

    def cancel_running_turns(self) -> None:
        """Cancel the agent run of each turn still going; the drain does this once its deadline passed."""
        for turn in self._running_turns:
            turn.cancel()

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
        if failure := context.state.get(FAILED_SAVE_KEY):
            # Once a save is uncertain, the SDK must not replace that mutation
            # with a synthetic FAILED update at the same expected version.
            raise InternalError("task persistence failed") from failure
        # Read before anything is awaited: the SDK mutates its cached task in place.
        boundary = task.status.state in BOUNDARY_STATES
        try:
            session_id, method, request = await self._save_request(task, context)
        except (Exception, asyncio.CancelledError):
            # Nothing reached the controller, so nothing is uncertain. The native run still stops: it must not
            # work past a failed save, nor wait forever for a first save that will not land. A boundary that is not
            # saved is not settled: the run's staged work is discarded.
            _stop_producer(context)
            if boundary:
                await _unsettled(context)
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
                await _unsettled(context)
            raise
        # Re-read the map: a cancellation drops this request's versions while a save is in flight.
        self._versions(context)[task.id] = result.version
        if state in _ACTIVE_STATES and (persisted := context.state.get(PERSISTED_KEY)):
            persisted.set()
        if context.state.get(NATIVE_SETTLED_KEY) and state in BOUNDARY_STATES:
            await self._settle(task.id, session_id, result.version, context)
            activity: IdleActivity | None = context.state.get(IDLE_ACTIVITY_KEY)
            if activity is not None:
                activity.settled()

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

    async def _settle(self, task_id: str, session_id: str, version: int, context: ServerCallContext) -> None:
        """Publish a saved boundary state once the native run has unwound and the run's hook has run."""
        # Cancellation may save its boundary while the original execution is
        # still unwinding. Keep it unpublished until native cleanup ends.
        if finished := self._executions.get(task_id):
            await finished.wait()
        before_settle: BeforeSettle | None = context.state.get(BEFORE_SETTLE_KEY)
        if before_settle is not None:
            try:
                await before_settle()
            except Exception as failure:
                # The boundary landed but is not settled. Fail the request's later saves, so the SDK's fallback FAILED
                # save cannot overwrite the saved boundary, and surface the failure to the caller.
                context.state[FAILED_SAVE_KEY] = failure
                await _unsettled(context)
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
