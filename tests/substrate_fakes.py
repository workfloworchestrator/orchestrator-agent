"""In-process fakes of kagent's controller services for the substrate tests.

``fake_controller()`` serves a :class:`FakeTaskStoreService` on a real ``grpc.aio`` server bound to an ephemeral local
port and yields a real :class:`ControllerClient` connected to it, so the tests exercise the wire, the metadata and the
status codes exactly as the store sees them in a pod. ``fake_bootstrap()`` does the same for a
:class:`FakeBootstrapService` and yields the URL of its server, which is what a bootstrap descriptor carries.

It also holds the helpers the substrate tests share: bounded waits, and a scripted native executor.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, TypeVar
from uuid import uuid4

import grpc
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import a2a_pb2

from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.stubs import bootstrap_pb2, bootstrap_pb2_grpc, task_store_pb2, task_store_pb2_grpc

# Bounds every wait, so a regression fails the test instead of hanging it. Generous: a loaded CI runner (two cores, or a
# machine shared with other work) can take seconds for a turn of a real agent run; a passing wait takes no longer.
TIMEOUT = 20.0
# How long a wait that timed out keeps cancelling what it waited for, so nothing it started outlives the test.
STOP_TIMEOUT = 1.0
_STOP_INTERVAL = 0.05

Script = Callable[[RequestContext, EventQueue], Awaitable[None]]
_T = TypeVar("_T")


async def within(awaitable: Awaitable[_T]) -> _T:
    """Await ``awaitable`` for at most :data:`TIMEOUT` seconds; past that the test fails with ``TimeoutError``.

    Safe around an A2A SDK send, which ``asyncio.wait_for`` is not: the SDK's subscription swallows the cancellation a
    timeout sends (``ActiveTask.subscribe``), and ``on_message_send`` then waits, without a bound, for its task to be
    created (``ActiveTask.get_task``). ``wait_for`` waits for the cancelled awaitable to end, so it returns that send's
    stale result, or never returns, and the loop's close hangs on the send after the test. See :func:`ended`.
    """
    return (await ended(awaitable)).result()


async def ended(awaitable: Awaitable[_T]) -> asyncio.Future[_T]:
    """``awaitable`` as a future that has ended, within :data:`TIMEOUT` seconds; else ``TimeoutError``.

    It waits without cancelling, so whatever the awaitable swallows cannot turn a timeout into a result. Once timed out
    it cancels the awaitable until it ends (each cancellation may be swallowed once more), for :data:`STOP_TIMEOUT`
    seconds, so it does not outlive the test. The future holds the result or the exception, for a test that checks how
    the awaitable ended.
    """
    future = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({future}, timeout=TIMEOUT)
    except asyncio.CancelledError:
        future.cancel()
        raise
    if not done:
        await _stop(future)
        raise TimeoutError(f"not done within {TIMEOUT} s")
    return future


async def _stop(future: asyncio.Future[Any]) -> None:
    """Cancel ``future`` until it has ended, or :data:`STOP_TIMEOUT` seconds passed."""
    attempts = round(STOP_TIMEOUT / _STOP_INTERVAL)
    while not future.done() and attempts:
        future.cancel()
        await asyncio.wait({future}, timeout=_STOP_INTERVAL)
        attempts -= 1


async def until(condition: Callable[[], bool]) -> None:
    """Return once ``condition()`` holds, however long a thread, a socket or an RPC takes to get it there.

    Bounded by :data:`TIMEOUT`, so a regression fails the test instead of hanging it.
    """

    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.001)

    await within(poll())


async def yield_to_the_loop(times: int = 20) -> None:
    """Let every ready task run a few steps, to give a regression its chance to show.

    For what needs loop steps and nothing else, such as a negative assertion ("no countdown began"): how many steps
    that takes does not depend on the machine. Whatever waits for a thread (``asyncio.to_thread``), a socket or an RPC
    takes a number of steps that does, so counting steps never proves that it happened: wait for it with
    :func:`within` or :func:`until`, or have the test hold it with an event.
    """
    for _ in range(times):
        await asyncio.sleep(0)


def status(context: RequestContext, state: a2a_pb2.TaskState) -> a2a_pb2.TaskStatusUpdateEvent:
    return a2a_pb2.TaskStatusUpdateEvent(
        task_id=context.task_id, context_id=context.context_id, status=a2a_pb2.TaskStatus(state=state)
    )


def send_request(text: str = "hello", task_id: str = "") -> a2a_pb2.SendMessageRequest:
    return a2a_pb2.SendMessageRequest(
        message=a2a_pb2.Message(
            message_id=str(uuid4()), role=a2a_pb2.ROLE_USER, parts=[a2a_pb2.Part(text=text)], task_id=task_id
        )
    )


class ScriptedExecutor(AgentExecutor):
    """Runs ``script`` as the native run, and records how each run started and ended.

    ``cancel`` publishes CANCELED, as an executor that owns its task's terminal state does.
    """

    def __init__(self, script: Script) -> None:
        self.script = script
        self.contexts: list[RequestContext] = []
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()
        self.cancelled = False

    @property
    def task_id(self) -> str:
        """The task id of the first run, which the SDK resolved before executing it."""
        task_id = self.contexts[0].task_id
        assert task_id
        return task_id

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        self.contexts.append(context)
        self.started.set()
        try:
            await self.script(context, event_queue)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.stopped.set()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(status(context, a2a_pb2.TASK_STATE_CANCELED))


class EchoExecutor(AgentExecutor):
    """Completes every task with the text it was sent, as the agent's reply.

    The lifespan tests' executor; the gate app has one of its own, which is thrown away with it.
    """

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        reply = a2a_pb2.Message(
            message_id=str(uuid4()), role=a2a_pb2.ROLE_AGENT, parts=[a2a_pb2.Part(text=context.get_user_input())]
        )
        event = status(context, a2a_pb2.TASK_STATE_COMPLETED)
        event.status.message.CopyFrom(reply)
        await event_queue.enqueue_event(event)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(status(context, a2a_pb2.TASK_STATE_CANCELED))


class FakeTaskStoreService(task_store_pb2_grpc.TaskStoreServiceServicer):
    """A TaskStoreService keeping ``(task, version)`` per id, with scripted failures.

    ``calls`` records each RPC in arrival order, including the ones a scripted failure rejects:
    ``("GetTask", task_id)``, ``("CreateTask", task_id)``, ``("UpdateTask", task_id, expected_version)``,
    ``("ListTasks",)``, ``("SettleTask", task_id, version)`` and ``("ReportIdle",)``. ``requests`` and ``metadata``
    hold each call's request message and its ``authorization`` metadata, in the same order. ``wait_for_call`` lets a
    test wait, without sleeping, until a matching call has arrived; ``hold`` keeps an RPC's calls (or those whose
    request ``when`` matches) in flight, recorded but unanswered, until the event it returns is set.

    Not modelled: kagent's idempotent retries (a repeated ``CreateTask`` payload, or a repeated
    ``UpdateTask(expected_version)``, answering with the version the first attempt committed), and ``SettleTask`` does
    not check its version against the stored one. A test of a lost response after a commit needs these first.
    """

    def __init__(self) -> None:
        self.tasks: dict[str, tuple[a2a_pb2.Task, int]] = {}
        self.calls: list[tuple[Any, ...]] = []
        self.requests: list[Any] = []
        self.metadata: list[tuple[tuple[str, str], ...]] = []
        # Per RPC, what each next call gets: a status code to reject it with, or None to serve it.
        self._failures: defaultdict[str, deque[grpc.StatusCode | None]] = defaultdict(deque)
        self._held: dict[str, tuple[asyncio.Event, Callable[[Any], bool]]] = {}
        # Per RPC, a status code to reject the next call whose request matches with, once.
        self._failing_when: dict[str, tuple[grpc.StatusCode, Callable[[Any], bool]]] = {}
        self._arrived = asyncio.Condition()

    def fail(self, rpc: str, code: grpc.StatusCode, times: int = 1, *, after: int = 0) -> None:
        """Serve the next ``after`` calls of ``rpc``, then reject the ``times`` calls after them with ``code``."""
        self._failures[rpc].extend([None] * after + [code] * times)

    def fail_when(self, rpc: str, code: grpc.StatusCode, when: Callable[[Any], bool]) -> None:
        """Reject the next call of ``rpc`` whose request ``when`` matches with ``code``, once; serve the others."""
        self._failing_when[rpc] = (code, when)

    def hold(self, rpc: str, when: Callable[[Any], bool] = lambda _request: True) -> asyncio.Event:
        """Keep later calls of ``rpc`` whose request ``when`` matches (default: all) unanswered until the event is set."""
        release = asyncio.Event()
        self._held[rpc] = (release, when)
        return release

    async def wait_for_call(self, matches: Callable[[tuple[Any, ...]], bool]) -> None:
        """Return once a recorded call ``matches``, including one recorded before this was awaited."""
        async with self._arrived:
            await self._arrived.wait_for(lambda: any(map(matches, self.calls)))

    async def _record(self, call: tuple[Any, ...], request: Any, context: grpc.aio.ServicerContext) -> None:
        self.calls.append(call)
        self.requests.append(request)
        self.metadata.append(
            tuple((item.key, item.value) for item in context.invocation_metadata() if item.key == "authorization")
        )
        async with self._arrived:
            self._arrived.notify_all()
        if (held := self._held.get(call[0])) and held[1](request):
            await held[0].wait()
        if (failing := self._failing_when.get(call[0])) and failing[1](request):
            del self._failing_when[call[0]]
            await context.abort(failing[0], f"scripted {call[0]} failure")
        failures = self._failures[call[0]]
        if code := failures.popleft() if failures else None:
            await context.abort(code, f"scripted {call[0]} failure")

    async def GetTask(
        self, request: task_store_pb2.TaskStoreServiceGetTaskRequest, context: grpc.aio.ServicerContext
    ) -> task_store_pb2.TaskStoreServiceGetTaskResponse:
        await self._record(("GetTask", request.task_id), request, context)
        if request.task_id not in self.tasks:
            await context.abort(grpc.StatusCode.NOT_FOUND, "task not found")
        task, version = self.tasks[request.task_id]
        return task_store_pb2.TaskStoreServiceGetTaskResponse(
            stored=task_store_pb2.StoredTask(task=task, version=version)
        )

    async def CreateTask(
        self, request: task_store_pb2.TaskStoreServiceCreateTaskRequest, context: grpc.aio.ServicerContext
    ) -> task_store_pb2.TaskStoreServiceCreateTaskResponse:
        await self._record(("CreateTask", request.task.id), request, context)
        if request.task.id in self.tasks:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, "task already exists")
        self.tasks[request.task.id] = (request.task, 1)
        return task_store_pb2.TaskStoreServiceCreateTaskResponse(version=1)

    async def UpdateTask(
        self, request: task_store_pb2.TaskStoreServiceUpdateTaskRequest, context: grpc.aio.ServicerContext
    ) -> task_store_pb2.TaskStoreServiceUpdateTaskResponse:
        await self._record(("UpdateTask", request.task.id, request.expected_version), request, context)
        if request.task.id not in self.tasks:
            await context.abort(grpc.StatusCode.NOT_FOUND, "task not found")
        _, version = self.tasks[request.task.id]
        if version != request.expected_version:
            await context.abort(grpc.StatusCode.ABORTED, f"version {version}, expected {request.expected_version}")
        self.tasks[request.task.id] = (request.task, version + 1)
        return task_store_pb2.TaskStoreServiceUpdateTaskResponse(version=version + 1)

    async def ListTasks(
        self, request: task_store_pb2.TaskStoreServiceListTasksRequest, context: grpc.aio.ServicerContext
    ) -> task_store_pb2.TaskStoreServiceListTasksResponse:
        await self._record(("ListTasks",), request, context)
        tasks = [task for task, _ in self.tasks.values()]
        return task_store_pb2.TaskStoreServiceListTasksResponse(
            result=a2a_pb2.ListTasksResponse(tasks=tasks, total_size=len(tasks))
        )

    async def SettleTask(
        self, request: task_store_pb2.TaskStoreServiceSettleTaskRequest, context: grpc.aio.ServicerContext
    ) -> task_store_pb2.TaskStoreServiceSettleTaskResponse:
        await self._record(("SettleTask", request.task_id, request.version), request, context)
        return task_store_pb2.TaskStoreServiceSettleTaskResponse()

    async def ReportIdle(
        self, request: task_store_pb2.TaskStoreServiceReportIdleRequest, context: grpc.aio.ServicerContext
    ) -> task_store_pb2.TaskStoreServiceReportIdleResponse:
        await self._record(("ReportIdle",), request, context)
        return task_store_pb2.TaskStoreServiceReportIdleResponse()


@asynccontextmanager
async def fake_controller() -> AsyncIterator[tuple[ControllerClient, FakeTaskStoreService]]:
    """Serve a fresh :class:`FakeTaskStoreService` locally and yield a client connected to it."""
    fake = FakeTaskStoreService()
    server = grpc.aio.server()
    task_store_pb2_grpc.add_TaskStoreServiceServicer_to_server(fake, server)
    port = server.add_insecure_port("localhost:0")
    await server.start()
    client = ControllerClient(f"http://localhost:{port}", timeout=5.0)
    try:
        yield client, fake
    finally:
        await client.aclose()
        await server.stop(None)


class FakeBootstrapService(bootstrap_pb2_grpc.BootstrapServiceServicer):
    """A BootstrapService serving ``bundle``, with scripted failures.

    ``calls`` counts the ``GetBootstrapConfig`` calls in arrival order, including the ones a scripted failure rejects;
    ``metadata`` holds each call's ``authorization`` metadata in the same order.
    """

    def __init__(self, bundle: bootstrap_pb2.BootstrapBundle | None = None) -> None:
        self.bundle = bundle or bootstrap_pb2.BootstrapBundle()
        self.calls: list[tuple[Any, ...]] = []
        self.metadata: list[tuple[tuple[str, str], ...]] = []
        self._failures: deque[grpc.StatusCode] = deque()

    def fail(self, code: grpc.StatusCode, times: int = 1) -> None:
        """Reject the next ``times`` calls with ``code``."""
        self._failures.extend([code] * times)

    async def GetBootstrapConfig(
        self,
        request: bootstrap_pb2.BootstrapServiceGetBootstrapConfigRequest,
        context: grpc.aio.ServicerContext,
    ) -> bootstrap_pb2.BootstrapServiceGetBootstrapConfigResponse:
        self.calls.append(("GetBootstrapConfig",))
        self.metadata.append(
            tuple((item.key, item.value) for item in context.invocation_metadata() if item.key == "authorization")
        )
        if self._failures:
            await context.abort(self._failures.popleft(), "scripted GetBootstrapConfig failure")
        return bootstrap_pb2.BootstrapServiceGetBootstrapConfigResponse(bundle=self.bundle)


@asynccontextmanager
async def fake_bootstrap() -> AsyncIterator[tuple[str, FakeBootstrapService]]:
    """Serve a fresh :class:`FakeBootstrapService` locally and yield its URL with the service."""
    fake = FakeBootstrapService()
    server = grpc.aio.server()
    bootstrap_pb2_grpc.add_BootstrapServiceServicer_to_server(fake, server)
    port = server.add_insecure_port("localhost:0")
    await server.start()
    try:
        yield f"http://localhost:{port}", fake
    finally:
        await server.stop(None)
