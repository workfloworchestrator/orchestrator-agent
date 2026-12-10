"""Tests for ``SubstrateRuntime``: the A2A gRPC server, its call context, and the readiness listener.

Every test serves a real ``SubstrateRuntime`` on ephemeral local ports and talks to it over the wire, with
``KAgentTaskStore`` persisting through :class:`tests.substrate_fakes.FakeTaskStoreService`.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import grpc
import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers.grpc_handler import DefaultGrpcServerCallContextBuilder
from a2a.types import a2a_pb2, a2a_pb2_grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc

from orchestrator_agent.substrate import runtime as runtime_module
from orchestrator_agent.substrate.bootstrap import RuntimeSettings
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.handler import SubstrateRequestHandler
from orchestrator_agent.substrate.runtime import (
    A2A_SERVICE_NAME,
    READINESS_READ_TIMEOUT,
    HeaderCallContextBuilder,
    SubstrateRuntime,
    max_receive_message_length,
)
from orchestrator_agent.substrate.task_store import DISPATCH_HEADER, KAgentTaskStore
from tests.substrate_fakes import FakeTaskStoreService, fake_controller

SESSION_ID = str(uuid4())
CARD = a2a_pb2.AgentCard(
    name="test-agent",
    description="A scripted agent.",
    version="1.0.0",
    capabilities=a2a_pb2.AgentCapabilities(streaming=True, extended_agent_card=True),
)
RUNTIME = RuntimeSettings(
    control_plane_url="http://controller:8083", gateway_url="http://gateway:8084", name="wfo", namespace="ns"
)
LOOPBACK = "127.0.0.1"
# Bounds every wait, so a regression fails the test instead of hanging it.
TIMEOUT = 5.0


class RecordingExecutor(AgentExecutor):
    """Completes every task, and keeps the contexts it was run with."""

    def __init__(self) -> None:
        self.contexts: list[RequestContext] = []

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        self.contexts.append(context)
        await event_queue.enqueue_event(
            a2a_pb2.TaskStatusUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                status=a2a_pb2.TaskStatus(state=a2a_pb2.TASK_STATE_COMPLETED),
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError


def send_request() -> a2a_pb2.SendMessageRequest:
    return a2a_pb2.SendMessageRequest(
        message=a2a_pb2.Message(message_id=str(uuid4()), role=a2a_pb2.ROLE_USER, parts=[a2a_pb2.Part(text="hello")])
    )


def free_port() -> int:
    with closing(socket.socket()) as sock:
        sock.bind((LOOPBACK, 0))
        return int(sock.getsockname()[1])


def accepts_connections(port: int) -> bool:
    with closing(socket.socket()) as sock:
        return sock.connect_ex((LOOPBACK, port)) == 0


def assert_port_is_free(port: int) -> None:
    with closing(socket.socket()) as sock:
        sock.bind((LOOPBACK, port))


@contextmanager
def occupied_port() -> Iterator[int]:
    """A port something else listens on, on every IPv4 address, which the readiness listener cannot bind."""
    with socket.create_server(("0.0.0.0", 0)) as taken:  # noqa: S104
        yield int(taken.getsockname()[1])


async def assert_grpc_is_down(port: int) -> None:
    with pytest.raises(grpc.aio.AioRpcError):
        async with grpc.aio.insecure_channel(f"{LOOPBACK}:{port}") as channel:
            await a2a_pb2_grpc.A2AServiceStub(channel).GetExtendedAgentCard(
                a2a_pb2.GetExtendedAgentCardRequest(), timeout=TIMEOUT, wait_for_ready=False
            )


async def probe(port: int, request: bytes) -> bytes:
    """Send ``request`` to the readiness listener and return everything it answers."""
    reader, writer = await asyncio.wait_for(asyncio.open_connection(LOOPBACK, port), TIMEOUT)
    try:
        writer.write(request)
        await writer.drain()
        return await asyncio.wait_for(reader.read(), TIMEOUT)
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.fixture
async def controller() -> AsyncIterator[tuple[ControllerClient, FakeTaskStoreService]]:
    async with fake_controller() as pair:
        yield pair


@pytest.fixture
def fake(controller: tuple[ControllerClient, FakeTaskStoreService]) -> FakeTaskStoreService:
    return controller[1]


@pytest.fixture
def executor() -> RecordingExecutor:
    return RecordingExecutor()


@pytest.fixture
async def make_runtime(
    tmp_path: Path, controller: tuple[ControllerClient, FakeTaskStoreService], executor: RecordingExecutor
) -> AsyncIterator[Callable[..., SubstrateRuntime]]:
    """Build runtimes over one handler on the fake controller, which outlive the runtimes."""
    identity = tmp_path / "name"
    identity.write_text(f"session-{SESSION_ID}\n")
    handler = SubstrateRequestHandler(
        agent_executor=executor,
        task_store=KAgentTaskStore(controller[0], identity),
        agent_card=CARD,
        extended_agent_card=CARD,
    )

    def build(
        *,
        address: str = f"{LOOPBACK}:0",
        readiness_port: int = 0,
        readiness_read_timeout: float = READINESS_READ_TIMEOUT,
        on_ready: Callable[[], Awaitable[None]] | None = None,
    ) -> SubstrateRuntime:
        return SubstrateRuntime(
            handler,
            RUNTIME,
            address=address,
            readiness_port=readiness_port,
            readiness_read_timeout=readiness_read_timeout,
            on_ready=on_ready,
        )

    yield build
    await handler.aclose()


class ServerSpy:
    """What the runtime does to its gRPC server, with hooks to run or fail at ``start`` and ``stop``."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.on_start: Callable[[], Awaitable[None]] = self._nothing
        self.on_stop: Callable[[], Awaitable[None]] = self._nothing
        self.start_error: Exception | None = None
        self.stop_error: Exception | None = None

    @staticmethod
    async def _nothing() -> None:
        return None


@pytest.fixture
def server_spy(monkeypatch: pytest.MonkeyPatch) -> ServerSpy:
    """Spy on every ``grpc.aio.server`` made from now on: request ``make_runtime`` first, so the fake controller isn't."""
    spy = ServerSpy()
    build_server = grpc.aio.server

    def spied(*args: Any, **kwargs: Any) -> grpc.aio.Server:
        server = build_server(*args, **kwargs)
        start, stop = server.start, server.stop

        async def spied_start() -> None:
            spy.events.append("start")
            await spy.on_start()
            if spy.start_error:
                raise spy.start_error
            await start()

        async def spied_stop(grace: float | None) -> None:
            spy.events.append("stop")
            await spy.on_stop()
            await stop(grace)
            if spy.stop_error:
                raise spy.stop_error

        server.start = spied_start  # type: ignore[method-assign]
        server.stop = spied_stop  # type: ignore[method-assign]
        return server

    monkeypatch.setattr(grpc.aio, "server", spied)
    return spy


@asynccontextmanager
async def client_of(runtime: SubstrateRuntime) -> AsyncIterator[a2a_pb2_grpc.A2AServiceStub]:
    async with grpc.aio.insecure_channel(f"{LOOPBACK}:{runtime.grpc_port}") as channel:
        yield a2a_pb2_grpc.A2AServiceStub(channel)


async def test_readyz_is_ok_only_after_grpc_is_bound(
    make_runtime: Callable[..., SubstrateRuntime], server_spy: ServerSpy
) -> None:
    port = free_port()
    runtime = make_runtime(readiness_port=port)
    open_when_grpc_starts: list[bool] = []

    async def record_readiness() -> None:
        open_when_grpc_starts.append(accepts_connections(port))

    server_spy.on_start = record_readiness

    with pytest.raises(OSError):
        await asyncio.open_connection(LOOPBACK, port)
    async with runtime:
        assert runtime.readiness_port == port
        assert runtime.grpc_port > 0
        answer = await probe(port, b"GET /readyz HTTP/1.1\r\n\r\n")

    assert answer == b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"
    assert open_when_grpc_starts == [False]
    with pytest.raises(OSError):
        await asyncio.open_connection(LOOPBACK, port)


async def test_readiness_is_not_opened_when_grpc_cannot_bind(make_runtime: Callable[..., SubstrateRuntime]) -> None:
    port = free_port()
    with closing(socket.socket()) as taken:
        taken.bind((LOOPBACK, 0))
        taken.listen()
        address = f"{LOOPBACK}:{taken.getsockname()[1]}"
        runtime = make_runtime(address=address, readiness_port=port)

        with pytest.raises(RuntimeError, match=f"failed to bind A2A gRPC server to {address}"):
            await runtime.__aenter__()

    with pytest.raises(OSError):
        await asyncio.open_connection(LOOPBACK, port)


@pytest.mark.parametrize(
    "request_line",
    [
        pytest.param(b"GET /healthz HTTP/1.1\r\n\r\n", id="other-path"),
        pytest.param(b"GET /readyz2 HTTP/1.1\r\n\r\n", id="path-prefix"),
        pytest.param(b"POST /readyz HTTP/1.1\r\n\r\n", id="other-method"),
        pytest.param(b"\r\n", id="empty-request"),
    ],
)
async def test_other_requests_are_404(make_runtime: Callable[..., SubstrateRuntime], request_line: bytes) -> None:
    async with make_runtime() as runtime:
        answer = await probe(runtime.readiness_port, request_line)

    assert answer == b"HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"


async def test_each_ok_probe_calls_on_ready(make_runtime: Callable[..., SubstrateRuntime]) -> None:
    calls: list[None] = []

    async def on_ready() -> None:
        calls.append(None)

    async with make_runtime(on_ready=on_ready) as runtime:
        await probe(runtime.readiness_port, b"GET /readyz HTTP/1.1\r\n\r\n")
        await probe(runtime.readiness_port, b"GET /nope HTTP/1.1\r\n\r\n")
        await probe(runtime.readiness_port, b"GET /readyz HTTP/1.1\r\n\r\n")

    assert len(calls) == 2


async def test_gateway_metadata_reaches_the_executor_as_lowercase_headers(
    make_runtime: Callable[..., SubstrateRuntime], executor: RecordingExecutor
) -> None:
    async with make_runtime() as runtime, client_of(runtime) as client:
        await client.SendMessage(
            send_request(), metadata=(("x-kagent-source", "agent"), ("x-user-id", "u1")), timeout=TIMEOUT
        )

    context = executor.contexts[0].call_context
    assert context is not None
    headers = context.state["headers"]
    assert headers["x-kagent-source"] == "agent"
    assert headers["x-user-id"] == "u1"
    assert all(key == key.lower() for key in headers)
    assert context.user.user_name == "u1"
    assert context.state["kagent_source"] == "agent"


@pytest.mark.parametrize(
    ("metadata", "user_name", "source"),
    [
        pytest.param((("x-user-id", "u1"),), "u1", None, id="user-only"),
        pytest.param((("x-kagent-source", "agent"),), "", "agent", id="source-only"),
        pytest.param((), "", None, id="neither"),
    ],
)
async def test_user_and_source_come_only_from_their_headers(
    make_runtime: Callable[..., SubstrateRuntime],
    executor: RecordingExecutor,
    metadata: tuple[tuple[str, str], ...],
    user_name: str,
    source: str | None,
) -> None:
    async with make_runtime() as runtime, client_of(runtime) as client:
        await client.SendMessage(send_request(), metadata=metadata, timeout=TIMEOUT)

    context = executor.contexts[0].call_context
    assert context is not None
    assert context.user.user_name == user_name
    assert context.state.get("kagent_source") == source


async def test_the_dispatch_id_reaches_the_controller_over_grpc(
    make_runtime: Callable[..., SubstrateRuntime], fake: FakeTaskStoreService
) -> None:
    dispatch_id = str(uuid4())
    async with make_runtime() as runtime, client_of(runtime) as client:
        await client.SendMessage(send_request(), metadata=((DISPATCH_HEADER, dispatch_id),), timeout=TIMEOUT)

    saves = [request for call, request in zip(fake.calls, fake.requests, strict=True) if call[0] == "CreateTask"]
    assert saves[0].dispatch_id == dispatch_id


async def test_the_default_call_context_builder_drops_the_headers() -> None:
    """What ``HeaderCallContextBuilder`` exists for: the SDK's own builder leaves ``state["headers"]`` out."""

    class Context:
        def invocation_metadata(self) -> tuple[tuple[str, str], ...]:
            return (("X-Test", "1"),)

    context: Any = Context()
    assert "headers" not in DefaultGrpcServerCallContextBuilder().build(context).state
    assert HeaderCallContextBuilder().build(context).state["headers"] == {"x-test": "1"}


async def test_the_agent_card_is_served(make_runtime: Callable[..., SubstrateRuntime]) -> None:
    async with make_runtime() as runtime, client_of(runtime) as client:
        card = await client.GetExtendedAgentCard(a2a_pb2.GetExtendedAgentCardRequest(), timeout=TIMEOUT)

    assert card.name == CARD.name


async def test_health_is_serving_while_running_and_not_serving_after_set_serving_false(
    make_runtime: Callable[..., SubstrateRuntime],
) -> None:
    service = a2a_pb2.DESCRIPTOR.services_by_name["A2AService"].full_name
    request = health_pb2.HealthCheckRequest(service=service)
    async with make_runtime() as runtime, grpc.aio.insecure_channel(f"{LOOPBACK}:{runtime.grpc_port}") as channel:
        stub = health_pb2_grpc.HealthStub(channel)
        serving = (await stub.Check(request, timeout=TIMEOUT)).status
        await runtime.set_serving(False)
        draining = (await stub.Check(request, timeout=TIMEOUT)).status
        await runtime.set_serving(True)
        resumed = (await stub.Check(request, timeout=TIMEOUT)).status

    assert (serving, draining, resumed) == (
        health_pb2.HealthCheckResponse.SERVING,
        health_pb2.HealthCheckResponse.NOT_SERVING,
        health_pb2.HealthCheckResponse.SERVING,
    )


async def test_the_runtime_is_stopped_on_exit(make_runtime: Callable[..., SubstrateRuntime]) -> None:
    runtime = make_runtime()
    async with runtime:
        port = runtime.grpc_port
    await assert_grpc_is_down(port)


@pytest.mark.parametrize(
    ("max_content_length", "expected"),
    [
        pytest.param(0, -1, id="unset-is-unlimited"),
        pytest.param(1024, 1024, id="limit-is-kept"),
        pytest.param(2**31 - 1, 2**31 - 1, id="int32-max-is-kept"),
        pytest.param(2**40, 2**31 - 1, id="beyond-int32-is-clamped"),
    ],
)
def test_the_grpc_message_size_limit_follows_max_content_length(max_content_length: int, expected: int) -> None:
    assert max_receive_message_length(max_content_length) == expected


async def test_an_idle_readiness_connection_does_not_block_shutdown(
    make_runtime: Callable[..., SubstrateRuntime],
) -> None:
    runtime = make_runtime()
    await runtime.__aenter__()
    reader, writer = await asyncio.wait_for(asyncio.open_connection(LOOPBACK, runtime.readiness_port), TIMEOUT)
    try:
        # The listener accepts in order, so once this probe is answered the idle connection has been accepted.
        await probe(runtime.readiness_port, b"GET /readyz HTTP/1.1\r\n\r\n")

        await asyncio.wait_for(runtime.__aexit__(None, None, None), TIMEOUT)

        assert await asyncio.wait_for(reader.read(), TIMEOUT) == b""
        await assert_grpc_is_down(runtime.grpc_port)
    finally:
        writer.close()


async def test_a_probe_that_sends_nothing_is_dropped(make_runtime: Callable[..., SubstrateRuntime]) -> None:
    async with make_runtime(readiness_read_timeout=0.05) as runtime:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(LOOPBACK, runtime.readiness_port), TIMEOUT)
        try:
            assert await asyncio.wait_for(reader.read(), TIMEOUT) == b""
        finally:
            writer.close()


async def test_shutdown_stops_accepting_and_reports_not_serving_before_gRPC_stops(
    make_runtime: Callable[..., SubstrateRuntime], server_spy: ServerSpy
) -> None:
    runtime = make_runtime()
    seen: dict[str, object] = {}

    async def record_state() -> None:
        seen["readiness_open"] = accepts_connections(runtime.readiness_port)
        seen["statuses"] = {
            name: (await runtime._health.Check(health_pb2.HealthCheckRequest(service=name), None)).status  # type: ignore[arg-type]
            for name in ("", A2A_SERVICE_NAME)
        }

    server_spy.on_stop = record_state
    async with runtime:
        pass

    assert seen == {
        "readiness_open": False,
        "statuses": {
            "": health_pb2.HealthCheckResponse.NOT_SERVING,
            A2A_SERVICE_NAME: health_pb2.HealthCheckResponse.NOT_SERVING,
        },
    }


async def test_gRPC_is_stopped_when_the_readiness_teardown_fails(
    make_runtime: Callable[..., SubstrateRuntime], monkeypatch: pytest.MonkeyPatch
) -> None:
    close = runtime_module.ReadinessListener.close

    async def close_then_fail(self: runtime_module.ReadinessListener) -> None:
        await close(self)
        raise RuntimeError("close failed")

    monkeypatch.setattr(runtime_module.ReadinessListener, "close", close_then_fail)
    runtime = make_runtime()
    await runtime.__aenter__()

    with pytest.raises(RuntimeError, match="close failed"):
        await runtime.__aexit__(None, None, None)

    await assert_grpc_is_down(runtime.grpc_port)
    assert_port_is_free(runtime.grpc_port)


async def test_a_readiness_bind_failure_stops_the_grpc_server_it_follows(
    make_runtime: Callable[..., SubstrateRuntime], server_spy: ServerSpy
) -> None:
    with occupied_port() as taken:
        runtime = make_runtime(readiness_port=taken)

        with pytest.raises(OSError):
            await runtime.__aenter__()

    assert server_spy.events == ["start", "stop"]
    await assert_grpc_is_down(runtime.grpc_port)
    assert_port_is_free(runtime.grpc_port)


async def test_a_failing_stop_does_not_mask_the_startup_failure(
    make_runtime: Callable[..., SubstrateRuntime], server_spy: ServerSpy
) -> None:
    server_spy.stop_error = RuntimeError("stop failed")
    with occupied_port() as taken:
        runtime = make_runtime(readiness_port=taken)

        with pytest.raises(OSError):
            await runtime.__aenter__()

    assert server_spy.events == ["start", "stop"]
    await assert_grpc_is_down(runtime.grpc_port)


async def test_a_failing_grpc_start_leaves_nothing_running(
    make_runtime: Callable[..., SubstrateRuntime], server_spy: ServerSpy
) -> None:
    port = free_port()
    server_spy.start_error = RuntimeError("start failed")
    runtime = make_runtime(readiness_port=port)

    with pytest.raises(RuntimeError, match="start failed"):
        await runtime.__aenter__()

    # gRPC cannot release the port of a server that never started, so what is pinned is that it is told to stop.
    assert server_spy.events == ["start", "stop"]
    with pytest.raises(OSError):
        await asyncio.open_connection(LOOPBACK, port)


async def test_cancelling_the_readiness_start_stops_the_grpc_server(
    make_runtime: Callable[..., SubstrateRuntime], server_spy: ServerSpy, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = asyncio.Event()

    async def start_server_never_returns(*args: Any, **kwargs: Any) -> None:
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "start_server", start_server_never_returns)
    runtime = make_runtime()
    entering = asyncio.create_task(runtime.__aenter__())
    await asyncio.wait_for(waiting.wait(), TIMEOUT)

    entering.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(entering, TIMEOUT)

    assert server_spy.events == ["start", "stop"]
    await assert_grpc_is_down(runtime.grpc_port)
    assert_port_is_free(runtime.grpc_port)
