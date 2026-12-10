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
it and snapshot the runtime the moment it answers. Signals, draining and idle reporting belong to the process that owns
the runtime, not to this server.
"""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Awaitable, Callable
from functools import partial

import grpc
from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers.grpc_handler import DefaultGrpcServerCallContextBuilder, GrpcHandler
from a2a.types import a2a_pb2, a2a_pb2_grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from orchestrator_agent.substrate.bootstrap import RuntimeSettings
from orchestrator_agent.substrate.handler import SubstrateRequestHandler

READINESS_PORT = 8081
READINESS_REQUEST = b"GET /readyz "
USER_HEADER = "x-user-id"
SOURCE_HEADER = "x-kagent-source"
SOURCE_STATE_KEY = "kagent_source"
STOP_GRACE_SECONDS = 5
A2A_SERVICE_NAME = a2a_pb2.DESCRIPTOR.services_by_name["A2AService"].full_name
# gRPC's limit on a received message; what an unset ``max_content_length`` means is "no limit of ours".
MAX_GRPC_MESSAGE_BYTES = 2**31 - 1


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


async def _ignore_readiness() -> None:
    """The ``on_ready`` of a runtime nothing listens to."""


async def _answer_probe(
    on_ready: Callable[[], Awaitable[None]], reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Answer one HTTP request: 200 to ``GET /readyz`` (after ``on_ready``), 404 to anything else."""
    try:
        ready = (await reader.readline()).startswith(READINESS_REQUEST)
        if ready:
            await on_ready()
        status = b"200 OK" if ready else b"404 Not Found"
        writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


class SubstrateRuntime:
    """Serve ``handler`` over A2A gRPC, then answer readiness probes, from ``__aenter__`` to ``__aexit__``.

    ``grpc_port`` and ``readiness_port`` are the ports actually bound once entered, which is what a port of ``0``
    resolves to. ``on_ready`` is awaited on every successful readiness probe.
    """

    def __init__(
        self,
        handler: SubstrateRequestHandler,
        runtime: RuntimeSettings,
        *,
        address: str | None = None,
        readiness_port: int = READINESS_PORT,
        on_ready: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._handler = handler
        self._runtime = runtime
        self._address = address or f"[::]:{runtime.port}"
        self._on_ready = on_ready or _ignore_readiness
        self.grpc_port = 0
        self.readiness_port = readiness_port
        self._server: grpc.aio.Server | None = None
        self._health = health.aio.HealthServicer()
        self._readiness: asyncio.Server | None = None

    async def __aenter__(self) -> SubstrateRuntime:
        server = grpc.aio.server(
            options=[
                ("grpc.max_receive_message_length", min(self._runtime.max_content_length or -1, MAX_GRPC_MESSAGE_BYTES))
            ]
        )
        a2a_pb2_grpc.add_A2AServiceServicer_to_server(  # type: ignore[no-untyped-call]  # generated, untyped
            GrpcHandler(self._handler, context_builder=HeaderCallContextBuilder()), server
        )
        health_pb2_grpc.add_HealthServicer_to_server(self._health, server)
        await self.set_serving(True)
        self.grpc_port = self._bind(server)
        await server.start()
        self._server = server
        try:
            self._readiness = await asyncio.start_server(
                partial(_answer_probe, self._on_ready), host=None, port=self.readiness_port
            )
        except OSError:
            await self._stop()
            raise
        self.readiness_port = self._ipv4_port(self._readiness)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._readiness is not None:
            self._readiness.close()
            await self._readiness.wait_closed()
        await self._stop()

    @staticmethod
    def _ipv4_port(listener: asyncio.Server) -> int:
        """The port of the IPv4 socket, which is what a probe uses; a port of 0 binds a different one per family."""
        sockets = sorted(listener.sockets, key=lambda sock: sock.family != socket.AF_INET)
        return int(sockets[0].getsockname()[1])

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

    async def set_serving(self, serving: bool) -> None:
        """Report the A2A service SERVING, or NOT_SERVING (a runtime that is draining)."""
        status = health_pb2.HealthCheckResponse.SERVING if serving else health_pb2.HealthCheckResponse.NOT_SERVING
        await self._health.set(A2A_SERVICE_NAME, status)

    async def _stop(self) -> None:
        await self.set_serving(False)
        if self._server is not None:
            await self._server.stop(grace=STOP_GRACE_SECONDS)
