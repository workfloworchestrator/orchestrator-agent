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
whether ``authorization`` holds a bearer token and the ``x-user-id``, and whether a TCP connection to each
``host:port`` in ``GATE_PROBE_HOSTS`` (comma-separated) succeeds. The task completes with the log's line count, so a
restored checkpoint or a fork shows how much of the log it kept. A message ``sleep <seconds>`` holds its turn open
that long after recording it, so a pod deletion mid-turn and a concurrent send can be tried.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import structlog
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import a2a_pb2

from orchestrator_agent.offload import off_loop
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.substrate.lifespan import create_substrate_app

logger = structlog.get_logger(__name__)

PROBE_HOSTS_ENV = "GATE_PROBE_HOSTS"
PROBE_TIMEOUT_SECONDS = 3.0
SLEEP_MESSAGE = re.compile(r"sleep (\d+(?:\.\d+)?)")


def _one_line(text: str) -> str:
    return " ".join(text.splitlines())


def _header_line(headers: Mapping[str, str]) -> str:
    """The header names and what the gate asks about them; no header value but ``x-user-id`` is written."""
    bearer = headers.get("authorization", "").startswith("Bearer ")
    return f"headers: {sorted(headers)} bearer={bearer} x-user-id={headers.get('x-user-id', '')!r}"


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
        lines = [f"message: {_one_line(text)}", _header_line(headers), *probes]
        count = await off_loop(_append, agent_settings.SUBSTRATE_DATA_DIR / "gate" / "log.txt", lines)
        logger.info("gate message recorded", lines=count)
        if sleep := SLEEP_MESSAGE.fullmatch(text.strip()):
            await asyncio.sleep(float(sleep.group(1)))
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
