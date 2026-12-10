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

"""The ``grpc.aio`` channel to kagent's controller and the service stubs on it.

Ported from kagent's ``kagent.core._grpc.AsyncControllerClient``, reduced to what a substrate runtime uses: the
private TaskStoreService and BootstrapService. Authentication is not the client's concern: kagent's substrate
replaces the placeholder bearer token the callers send with the calling actor's credentials.
"""

from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path
from urllib.parse import urlsplit

import grpc

from orchestrator_agent.substrate.stubs import bootstrap_pb2_grpc, task_store_pb2_grpc

DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_MESSAGE_BYTES = 16 << 20


def target_from_url(url: str) -> tuple[str, bool]:
    """Return the gRPC target of a controller URL and whether it needs TLS.

    The URL is a scheme and an authority only: ``http://host:port`` is plaintext, ``https://host:port`` is TLS.
    """
    parsed = urlsplit(url)
    if not parsed.netloc or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError(f"controller API URL {url!r} must contain only a scheme and authority")
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"controller API URL {url!r} must use http or https")
    return parsed.netloc, parsed.scheme == "https"


def _tls_credentials() -> grpc.ChannelCredentials:
    """TLS credentials trusting ``SSL_CERT_FILE`` when it is set, else gRPC's bundled roots."""
    roots = os.environ.get("SSL_CERT_FILE")
    return grpc.ssl_channel_credentials(root_certificates=Path(roots).read_bytes() if roots else None)


class ControllerClient:
    """One ``grpc.aio`` channel to the controller, opened on first use, with its service stubs.

    Pass ``channel`` to use an existing channel; the client then leaves closing it to the caller.
    """

    def __init__(self, url: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS, channel: grpc.aio.Channel | None = None):
        self.target, self.secure = target_from_url(url)
        self.timeout = timeout
        self._channel = channel
        self._owns_channel = channel is None
        self._closed = False

    @property
    def channel(self) -> grpc.aio.Channel:
        if self._channel is None:
            if self._closed:
                raise RuntimeError("controller gRPC client is closed")
            options = (
                ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            )
            self._channel = (
                grpc.aio.secure_channel(self.target, _tls_credentials(), options=options)
                if self.secure
                else grpc.aio.insecure_channel(self.target, options=options)
            )
        return self._channel

    @cached_property
    def task_store(self) -> task_store_pb2_grpc.TaskStoreServiceStub:
        # The generated stub classes carry no annotations; their methods are typed by the request messages.
        return task_store_pb2_grpc.TaskStoreServiceStub(self.channel)  # type: ignore[no-untyped-call]

    @cached_property
    def bootstrap(self) -> bootstrap_pb2_grpc.BootstrapServiceStub:
        # The generated stub classes carry no annotations; their methods are typed by the request messages.
        return bootstrap_pb2_grpc.BootstrapServiceStub(self.channel)  # type: ignore[no-untyped-call]

    async def aclose(self) -> None:
        """Close the channel if this client opened it; later calls fail instead of reopening it."""
        if self._closed:
            return
        self._closed = True
        if self._owns_channel and self._channel is not None:
            await self._channel.close()
