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

"""A throwaway substrate app for the first cluster check; it goes once the real agent runs in substrate mode.

Run as ``uvicorn orchestrator_agent.substrate.gate:app --host 0.0.0.0 --port 8080``. Each message appends to
``<SUBSTRATE_DATA_DIR>/gate/log.txt``: the message text, the names (never the values) of the request headers with
whether ``authorization`` holds a bearer token, the ``x-user-id``, and the bearer's unverified ``iss``, ``aud`` and
``azp`` claims, and whether a TCP connection to each ``host:port`` in ``GATE_PROBE_HOSTS`` (comma-separated) succeeds.
The task completes with the log's line count, so a restored checkpoint or a fork shows how much of the log it kept. A
message ``sleep <seconds>`` holds its turn open that long after recording it, so a pod deletion mid-turn and a
concurrent send can be tried. A message ``reject`` answers with an event the A2A SDK refuses while the run goes on, so
the SDK fails the task under the run and the runtime stops the run: a turn kagent never sees a settled end for.

A message ``approve`` ends its turn as the agent ends one that waits for the approval of a workflow start: in
``input-required``, with kagent's HITL ``tool_approval_request`` (``adapters.a2a.kagent.request``) for a
``start_workflow`` call, so kagent can be seen to show the approval and to answer it on the same task. A message that
activates kagent's HITL extension or carries metadata adds a ``hitl:`` line: whether the extension is in the request's
``requested_extensions``, the task id, and the shape of the message metadata (its keys, each leaf value given only as
its type), so a ``tool_approval_response`` is seen arriving without anything it holds being written.

The claims tell the person's token from a platform credential: a bearer the gateway or router stamps carries kagent's
issuer, not the person's OIDC provider. Only those three claims are written, each cut to 200 characters; never the
token, its signature or any other claim. A bearer that is not a readable JWT is logged as ``claims=unreadable``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import structlog
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import a2a_pb2
from google.protobuf import json_format
from pydantic_ai.messages import ToolCallPart

from orchestrator_agent.adapters.a2a.kagent import HITL_EXTENSION_URI, request
from orchestrator_agent.form_fill.start import question
from orchestrator_agent.offload import off_loop
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.state import ApprovalStop
from orchestrator_agent.substrate.lifespan import create_substrate_app
from orchestrator_agent.tool_names import START_WORKFLOW_TOOL

logger = structlog.get_logger(__name__)

PROBE_HOSTS_ENV = "GATE_PROBE_HOSTS"
PROBE_TIMEOUT_SECONDS = 3.0
SLEEP_MESSAGE = re.compile(r"sleep (\d+(?:\.\d+)?)")
REJECT_MESSAGE = "reject"
# How long a rejected turn would go on; the runtime stops it as soon as the SDK has refused its event.
REJECT_HOLD_SECONDS = 60.0
APPROVE_MESSAGE = "approve"
# The start the gate asks kagent to show for approval: the shape the agent sends, for a workflow no one can start.
GATE_START = ToolCallPart(START_WORKFLOW_TOOL, {}, tool_call_id="gate-start")
GATE_APPROVAL = ApprovalStop(workflow_key="gate_check")
BEARER_PREFIX = "Bearer "
# The only claims of a bearer the gate writes, each cut to CLAIM_LENGTH characters.
LOGGED_CLAIMS = ("iss", "aud", "azp")
CLAIM_LENGTH = 200
UNREADABLE_CLAIMS = "claims=unreadable"


def _one_line(text: str) -> str:
    return " ".join(text.splitlines())


def _payload(token: str) -> object:
    """The decoded payload segment of a JWT (``header.payload.signature``); never verified, and raises if unreadable."""
    match token.split("."):
        case [_, payload, _]:
            return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        case _:
            raise ValueError("not a JWT")


def _claims(token: str) -> str:
    """The issuer, audience and authorized party a bearer names, or ``claims=unreadable``; never the token itself."""
    try:
        payload = _payload(token)
    except (ValueError, RecursionError):  # bad base64, bad JSON, bad UTF-8, or not three segments
        return UNREADABLE_CLAIMS
    match payload:
        case dict():
            return " ".join(f"{name}={str(payload.get(name, ''))[:CLAIM_LENGTH]!r}" for name in LOGGED_CLAIMS)
        case _:
            return UNREADABLE_CLAIMS


def _header_line(headers: Mapping[str, str]) -> str:
    """The header names and what the gate asks about them; no header value but ``x-user-id`` is written.

    Of a bearer token only its ``iss``, ``aud`` and ``azp`` claims are written, so the person's token can be told from
    a platform credential; the token and its signature never are.
    """
    authorization = headers.get("authorization", "")
    bearer = authorization.startswith(BEARER_PREFIX)
    line = f"headers: {sorted(headers)} bearer={bearer} x-user-id={headers.get('x-user-id', '')!r}"
    return f"{line} {_claims(authorization.removeprefix(BEARER_PREFIX).strip())}" if bearer else line


def _shape(value: object) -> object:
    """``value`` with its keys (sorted) and nesting kept and each leaf replaced by its type's name: never what it holds."""
    match value:
        case dict():
            return {str(key): _shape(item) for key, item in sorted(value.items())}
        case list():
            return [_shape(item) for item in value]
        case _:
            return type(value).__name__


def _hitl_line(context: RequestContext) -> str | None:
    """Whether the call activated kagent's HITL extension, the task id and the metadata's shape; None for neither."""
    requested = HITL_EXTENSION_URI in context.requested_extensions
    metadata = json_format.MessageToDict(context.message.metadata) if context.message is not None else {}
    if not requested and not metadata:
        return None
    return f"hitl: extension={requested} task={context.task_id!r} metadata={_shape(metadata)}"


def _approval_request(context: RequestContext) -> a2a_pb2.TaskStatusUpdateEvent:
    """The pause that asks kagent to show a workflow start for approval, as the agent's A2A adapter sends it."""
    metadata = request(GATE_START, GATE_APPROVAL)
    message = a2a_pb2.Message(
        message_id=str(uuid4()), role=a2a_pb2.ROLE_AGENT, parts=[a2a_pb2.Part(text=question(GATE_APPROVAL))]
    )
    json_format.ParseDict(metadata, message.metadata)
    message.extensions.extend(metadata)  # a payload sits under the URI of the extension that defines it
    return _status(context, a2a_pb2.TASK_STATE_INPUT_REQUIRED, message)


async def _probe(target: str) -> str:
    """Whether a TCP connection to ``host:port`` opens within the timeout; never raises."""
    host, _, port = target.rpartition(":")
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host.strip("[]"), int(port)), PROBE_TIMEOUT_SECONDS)
    except (OSError, OverflowError, TimeoutError, ValueError) as error:
        logger.info("gate probe failed", target=target, error=repr(error))
        return f"probe {target}: failed ({error!r})"
    writer.close()
    try:
        await writer.wait_closed()
    except OSError:
        logger.debug("gate probe connection did not close cleanly", target=target)
    logger.info("gate probe connected", target=target)
    return f"probe {target}: ok"


def _append(path: Path, lines: list[str]) -> int:
    """Append ``lines`` to ``path`` and return how many lines it holds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.writelines(f"{line}\n" for line in lines)
    return len(path.read_text(encoding="utf-8").splitlines())


class EchoExecutor(AgentExecutor):
    """Records each message, its headers and the reachability of ``GATE_PROBE_HOSTS``; completes with the line count."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        headers: Mapping[str, str] = context.call_context.state.get("headers", {})
        targets = [target.strip() for target in os.environ.get(PROBE_HOSTS_ENV, "").split(",") if target.strip()]
        probes = await asyncio.gather(*map(_probe, targets))
        text = context.get_user_input()
        hitl = _hitl_line(context)
        lines = [f"message: {_one_line(text)}", _header_line(headers), *([hitl] if hitl else []), *probes]
        count = await off_loop(_append, agent_settings.SUBSTRATE_DATA_DIR / "gate" / "log.txt", lines)
        logger.info("gate message recorded", lines=count)
        if sleep := SLEEP_MESSAGE.fullmatch(text.strip()):
            await asyncio.sleep(float(sleep.group(1)))
        if text.strip() == REJECT_MESSAGE:
            # A Message after the task exists: the SDK refuses it, fails the task and drops the turn's later events.
            refused = a2a_pb2.Message(message_id=str(uuid4()), role=a2a_pb2.ROLE_AGENT, parts=[a2a_pb2.Part(text="no")])
            await event_queue.enqueue_event(refused)
            await asyncio.sleep(REJECT_HOLD_SECONDS)
        if text.strip() == APPROVE_MESSAGE:
            await event_queue.enqueue_event(_approval_request(context))
            return
        reply = a2a_pb2.Message(
            message_id=str(uuid4()), role=a2a_pb2.ROLE_AGENT, parts=[a2a_pb2.Part(text=f"log.txt has {count} lines")]
        )
        await event_queue.enqueue_event(_status(context, a2a_pb2.TASK_STATE_COMPLETED, reply))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(_status(context, a2a_pb2.TASK_STATE_CANCELED))


def _status(
    context: RequestContext, state: a2a_pb2.TaskState, message: a2a_pb2.Message | None = None
) -> a2a_pb2.TaskStatusUpdateEvent:
    return a2a_pb2.TaskStatusUpdateEvent(
        task_id=context.task_id, context_id=context.context_id, status=a2a_pb2.TaskStatus(state=state, message=message)
    )


app = create_substrate_app(lambda _bootstrap: EchoExecutor(), title="substrate gate")
