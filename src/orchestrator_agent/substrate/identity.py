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

"""The person's bearer token of an incoming A2A request, in substrate mode.

Core is called as the person who asked, never as the service (see :mod:`orchestrator_agent.mcp_client`). This module
is the single place that says where the person's token travels in a request: first the request's ``Authorization``
header (``context.call_context.state["headers"]``), then the message metadata ``auth_token`` / ``authToken`` that the
standalone A2A adapter reads. Which carrier a kagent cluster really sets is settled by the first cluster check; when
it is, this is the function to change.

A blank token, a value of more than one word, a scheme other than ``Bearer``, a metadata value that is not a string
and a missing carrier are all "no token here": the next carrier is tried, and then ``None``, so that the caller
fails closed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from a2a.server.agent_execution import RequestContext
from google.protobuf import json_format

__all__ = ["person_token"]

_SCHEME = "bearer"
_METADATA_KEYS = ("auth_token", "authToken")


def _from_header(context: RequestContext) -> str | None:
    state = context.call_context.state if context.call_context is not None else {}
    headers: Any = state.get("headers")
    value = headers.get("authorization") if isinstance(headers, Mapping) else None
    scheme, _, rest = value.strip().partition(" ") if isinstance(value, str) else ("", "", "")
    token = rest.strip()
    # One word: "Bearer abc def" is not a token
    return token if scheme.lower() == _SCHEME and len(token.split()) == 1 else None


def _from_metadata(context: RequestContext) -> str | None:
    message = context.message
    metadata = json_format.MessageToDict(message.metadata) if message is not None else {}
    candidates = (metadata.get(key) for key in _METADATA_KEYS)
    return next((token.strip() for token in candidates if isinstance(token, str) and token.strip()), None)


def person_token(context: RequestContext) -> str | None:
    """The bearer token of the person who sent the request, or ``None`` when the request carries none."""
    return _from_header(context) or _from_metadata(context)
