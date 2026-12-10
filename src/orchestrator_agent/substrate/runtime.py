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

"""The A2A gRPC server of a substrate runtime, and the bare readiness listener beside it.

Ported from kagent's ``kagent.core.a2a._runtime.A2AServer.listen`` and ``_requests.KAgentGrpcServerCallContextBuilder``.
The SDK's default gRPC call-context builder keeps no request headers, so :class:`HeaderCallContextBuilder` adds them:
the dispatch id the task store forwards to the controller (``x-kagent-dispatch-id``) travels as gRPC metadata, and the
gateway names the caller (``x-user-id``) and the kind of client (``x-kagent-source``) the same way.

:class:`SubstrateRuntime` binds gRPC first and only then opens the readiness port, because the control plane may probe
it and snapshot the runtime the moment it answers. Each successful probe is a wakeup for the store's idle monitor, unless
the runtime is given an ``on_ready`` of its own. Signals belong to the process that owns the runtime: on SIGTERM it
awaits :meth:`SubstrateRuntime.drain_until_suspended`, and cancels that wait on a second SIGTERM.
"""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Awaitable, Callable
from contextlib import suppress

import grpc
import structlog
from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers.grpc_handler import DefaultGrpcServerCallContextBuilder, GrpcHandler
from a2a.types import a2a_pb2, a2a_pb2_grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from orchestrator_agent.substrate.bootstrap import RuntimeSettings
from orchestrator_agent.substrate.env import drain_timeout_seconds
from orchestrator_agent.substrate.handler import SubstrateRequestHandler

logger = structlog.get_logger(__name__)

READINESS_PORT = 8081
# How long a probe may take to send its request line; one that sends nothing is dropped, so it cannot hold shutdown up.
READINESS_READ_TIMEOUT = 5.0
READINESS_REQUEST = b"GET /readyz "
USER_HEADER = "x-user-id"
SOURCE_HEADER = "x-kagent-source"
SOURCE_STATE_KEY = "kagent_source"
STOP_GRACE_SECONDS = 5
A2A_SERVICE_NAME = a2a_pb2.DESCRIPTOR.services_by_name["A2AService"].full_name
# gRPC reads its message size limit as a signed 32-bit integer.
MAX_GRPC_MESSAGE_BYTES = 2**31 - 1
UNLIMITED_GRPC_MESSAGE_BYTES = -1


class GatewayUser(User):
    """The caller the gateway named in ``x-user-id``; the gateway has authenticated it, this runtime does not."""

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id

    @property
    def is_authenticated(self) -> bool:
        return False

    @property
    def user_name(self) -> str:
        return self.user_id


class HeaderCallContextBuilder(DefaultGrpcServerCallContextBuilder):
    """The SDK's call context, plus the request's metadata as ``state["headers"]`` and what the gateway names in it."""

    def build(self, context: grpc.aio.ServicerContext) -> ServerCallContext:
        call_context = super().build(context)
        headers = {key.lower(): value for key, value in context.invocation_metadata() or () if isinstance(value, str)}
        call_context.state["headers"] = headers
        if user_id := headers.get(USER_HEADER):
            call_context.user = GatewayUser(user_id)
        if source := headers.get(SOURCE_HEADER):
            call_context.state[SOURCE_STATE_KEY] = source
        return call_context


def max_receive_message_length(max_content_length: int) -> int:
    """The ``grpc.max_receive_message_length`` for a ``max_content_length``.

    ``0`` (unset) means unlimited, which gRPC spells ``-1``; a larger limit than gRPC can express is clamped to it.
    """
    return min(max_content_length or UNLIMITED_GRPC_MESSAGE_BYTES, MAX_GRPC_MESSAGE_BYTES)


class ReadinessListener:
    """A bare HTTP listener: 200 to ``GET /readyz`` (after ``on_ready``), 404 to anything else.

    It tracks its open connections, so :meth:`close` ends them instead of waiting for clients that may never go away.
    """

    def __init__(self, on_ready: Callable[[], Awaitable[None]], read_timeout: float = READINESS_READ_TIMEOUT) -> None:
        self._on_ready = on_ready
        self._read_timeout = read_timeout
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()
        self._closing = False

    async def start(self, port: int) -> int:
        """Listen on ``port`` and return the port bound; a port of 0 binds a different one per address family."""
        self._server = await asyncio.start_server(self._serve, host=None, port=port)
        sockets = sorted(self._server.sockets, key=lambda sock: sock.family != socket.AF_INET)
        return int(sockets[0].getsockname()[1])

    async def close(self) -> None:
        """Stop accepting, end every open connection, and wait (for as long as a probe may take) for them to go."""
        self._closing = True
        if self._server is None:
            return
        self._server.close()
        for writer in tuple(self._writers):
            writer.close()
        try:
            await asyncio.wait_for(self._server.wait_closed(), self._read_timeout)
        except TimeoutError:
            logger.warning("readiness connections still open at shutdown", open=len(self._writers))

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        try:
            if not self._closing:
                with suppress(ConnectionError):
                    await self._answer(reader, writer)
        finally:
            self._writers.discard(writer)
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async def _answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), self._read_timeout)
        except TimeoutError:
            return  # a probe that sends nothing is just dropped
        ready = request_line.startswith(READINESS_REQUEST)
        if ready:
            await self._on_ready()
        status = b"200 OK" if ready else b"404 Not Found"
        writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
        await writer.drain()


class SubstrateRuntime:
    """Serve ``handler`` over A2A gRPC, then answer readiness probes, from ``__aenter__`` to ``__aexit__``.

    ``grpc_port`` and ``readiness_port`` are the ports actually bound once entered, which is what a port of ``0``
    resolves to. ``on_ready`` is awaited on every successful readiness probe; by default it is the ``on_ready`` of the
    store's idle monitor, the one the store has at the time of the probe. Whatever fails while entering leaves nothing
    running; exiting closes the readiness listener, then reports every service NOT_SERVING, then stops gRPC, then the
    idle monitor's countdown, and a failure in an earlier step never keeps a later one from running.
    """

    def __init__(
        self,
        handler: SubstrateRequestHandler,
        runtime: RuntimeSettings,
        *,
        address: str | None = None,
        readiness_port: int = READINESS_PORT,
        readiness_read_timeout: float = READINESS_READ_TIMEOUT,
        on_ready: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._handler = handler
        self._runtime = runtime
        self._address = address or f"[::]:{runtime.port}"
        self._on_ready = on_ready or self._wake_idle_monitor
        self._readiness_read_timeout = readiness_read_timeout
        self.grpc_port = 0
        self.readiness_port = readiness_port
        self._server: grpc.aio.Server | None = None
        self._health = health.aio.HealthServicer()
        self._readiness: ReadinessListener | None = None

    async def __aenter__(self) -> SubstrateRuntime:
        started = False
        try:
            await self._start()
            started = True
        finally:
            if not started:
                await self._abandon()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._teardown()

    async def _start(self) -> None:
        server = grpc.aio.server(
            options=[("grpc.max_receive_message_length", max_receive_message_length(self._runtime.max_content_length))]
        )
        self._server = server  # from here on a failed start stops it
        a2a_pb2_grpc.add_A2AServiceServicer_to_server(  # type: ignore[no-untyped-call]  # generated, untyped
            GrpcHandler(self._handler, context_builder=HeaderCallContextBuilder()), server
        )
        health_pb2_grpc.add_HealthServicer_to_server(self._health, server)
        await self.set_serving(True)
        self.grpc_port = self._bind(server)
        await server.start()
        self._readiness = ReadinessListener(self._on_ready, self._readiness_read_timeout)
        self.readiness_port = await self._readiness.start(self.readiness_port)

    async def _abandon(self) -> None:
        """Undo a failed start; what fails while doing so is logged, never raised over the failure that caused it."""
        try:
            await self._teardown()
        except Exception:
            logger.exception("cleaning up after a failed substrate runtime start failed")

    async def _teardown(self) -> None:
        try:
            if self._readiness is not None:
                await self._readiness.close()
        finally:
            await self._stop_grpc()

    async def _stop_grpc(self) -> None:
        try:
            # Every service name, the empty one included; a drain may have done so already, which is harmless.
            await self._health.enter_graceful_shutdown()
        finally:
            try:
                if self._server is not None:
                    await self._server.stop(grace=STOP_GRACE_SECONDS)
            finally:
                await self._handler.store.idle.aclose()

    async def _wake_idle_monitor(self) -> None:
        # Resolved per probe: idle reporting may be enabled on the store after this runtime was built.
        await self._handler.store.idle.on_ready()

    def _bind(self, server: grpc.aio.Server) -> int:
        """Bind ``server`` to the address; gRPC reports a failure as a port of 0 or as a ``RuntimeError``."""
        failure = RuntimeError(f"failed to bind A2A gRPC server to {self._address}")
        try:
            port = server.add_insecure_port(self._address)
        except RuntimeError as error:
            raise failure from error
        if port == 0:
            raise failure
        return port

    async def drain_until_suspended(self) -> None:
        """Keep serving after SIGTERM until the control plane suspends this session runtime (rule 7).

        Exiting before the suspension would crash the actor and lose its turn. A runtime without a session identity is
        never suspended, so this returns at once, as it does when the control plane refuses the idle report for good:
        then nothing will suspend the runtime and the process may exit. Otherwise every health service reports
        NOT_SERVING, running work drains (see ``KAgentTaskStore.drain``), and this waits for the suspension, which
        stops the process, until it is cancelled (a second SIGTERM).
        """
        store = self._handler.store
        if not await store.has_session():
            return
        await self._health.enter_graceful_shutdown()
        if not await store.drain(drain_timeout_seconds()):
            return
        await asyncio.Event().wait()

    async def set_serving(self, serving: bool) -> None:
        """Report the A2A service SERVING or NOT_SERVING; a drain reports every service NOT_SERVING instead, for good."""
        status = health_pb2.HealthCheckResponse.SERVING if serving else health_pb2.HealthCheckResponse.NOT_SERVING
        await self._health.set(A2A_SERVICE_NAME, status)
