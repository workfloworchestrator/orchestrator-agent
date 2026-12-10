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

"""A2A adapter — exposes the orchestrator agent via the A2A protocol (v1.0).

Uses the ``a2a-sdk`` 1.x server primitives (``AgentExecutor``, ``DefaultRequestHandler`` and the route
factories). The executor drives the plain capabilities-based agent (each run with an MCP session of its
own to core) and collects artifact results + final text.

The endpoint serves A2A 1.0 and, through the SDK's compatibility layer, A2A 0.3: a 0.3 caller gets
everything but workflow forms, which need the HITL extension.

The workflow form-fill skill runs inside the agent as a capability and is answered by a human in the
loop: for a caller that activated kagent's HITL extension, a stop of the skill goes out as an
``input-required`` pause on the task with the questions (or the start to approve) as its payload, and
the human's response comes back as a message carrying the matching payload. No form is opened for any
other caller.

A task that nobody waits for any more is cancelled instead of left running (an LLM step takes minutes, and a
run that goes on holds up the next request of its conversation): when the client of a request disconnects, when
the client cancels the task, and when a newer request for the same conversation arrives (the newest wins). A
task also ends, with the results it has gathered, when it reaches ``A2A_TASK_DEADLINE_SECONDS``.

``A2A_SKILLS`` is static A2A protocol metadata (the agent's advertised skills) and is
unrelated to pydantic-ai capabilities — it just describes what the agent can do.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from a2a.helpers import new_data_part, new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import Event, EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import add_a2a_routes_to_fastapi, create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    CancelTaskRequest,
    GetTaskRequest,
    Message,
    Part,
    SendMessageRequest,
    Task,
    TaskState,
)
from a2a.utils.constants import PROTOCOL_VERSION_0_3, PROTOCOL_VERSION_1_0, TransportProtocol
from a2a.utils.errors import A2AError
from fastapi import FastAPI
from google.protobuf import json_format
from pydantic_ai.messages import ToolReturnPart

from orchestrator_agent.adapters.a2a.kagent import HITL_EXTENSION_DESCRIPTION, HITL_EXTENSION_URI, KagentHitl
from orchestrator_agent.adapters.hitl import HumanInTheLoop
from orchestrator_agent.capabilities.spec import skills_from_specs
from orchestrator_agent.mcp_client import is_no_person_token
from orchestrator_agent.offload import off_loop
from orchestrator_agent.persistence import (
    PostgresStateBackend,
    PostgresStatePersistence,
    StateBackend,
    StatePersistence,
    StoredThread,
)
from orchestrator_agent.scratch import conversation_folder
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.settle_hook import BEFORE_SETTLE_KEY, ON_UNSETTLED_KEY, PERSISTED_KEY
from orchestrator_agent.state import FormInput
from orchestrator_agent.turn import NO_RESULTS, ConversationLocks, OnArtifact, RunIncompleteError, request_key, run_turn

if TYPE_CHECKING:
    from orchestrator_agent.agent import WFOAgent

logger = structlog.get_logger(__name__)


# A client's way of showing a stop, over this protocol: its request in, and out the metadata of the
# ``input-required`` message that pauses the task (the stop's payload, under its extension's URI).
A2AHitl = HumanInTheLoop[RequestContext, dict[str, Any]]

# kagent stamps the chat conversation a call belongs to on every hop (root: the user-facing chat; parent:
# the agent calling us). Its remote-agent tool's own A2A context is not that conversation: by default it
# is one per tool, shared by every chat that tool serves, and with session isolation a new one per call.
_LINEAGE_HEADERS = ("x-kagent-root-context-id", "x-kagent-parent-context-id")

# kagent's remote-agent tool says who is calling: ``agent`` when another agent is. Only an agent can read a
# scratch file (through its sandboxed Python) and only it gets the tables cut down; a person chatting with this
# agent directly keeps whole tables.
_SOURCE_HEADER = "x-kagent-source"
_AGENT_SOURCE = "agent"

# Where the executor leaves the id of the task it runs, on the state of the call it was given: the request
# handler, which holds the same call, cancels the task by it when the client disconnects.
_TASK_ID_STATE_KEY = "wfo_task_id"

# The states of a task whose run is going on: not finished, and not paused for a human.
_RUNNING_STATES = frozenset({TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING})

# Card-level tool description a consuming agent reads. The output-handling note covers only the
# artifact-bearing replies (a result with a pre-rendered table/chart), not every tool call.
AGENT_CARD_DESCRIPTION = (
    "Answers questions about orchestration data and starts workflows by walking the user through their "
    "input forms: ask for one (what, and for which subscription or product). A form is filled by a person "
    "through human-in-the-loop pauses (kagent's HITL extension): the task pauses with the questions of a "
    "form page, and at the end with the start to approve; nothing is started without that approval, and a "
    "caller that does not activate the extension cannot start a workflow. When a paused call returns "
    "before the form is finished, call again to show the next step. When a reply includes a pre-rendered "
    "Markdown table or Mermaid chart, relay that block to the user verbatim, without reformatting or "
    "summarising it."
)


A2A_SKILLS = skills_from_specs()

# How a task ends when the run would have to call Core with no person's token (substrate mode: never the service's).
NO_PERSON_TOKEN_MESSAGE = "No person's token reached the agent; Core is not called as the service."  # noqa: S105 - a message


def _core_database_persistence(**kwargs: Any) -> StatePersistence:
    """The standalone turn's persistence: ``PostgresStatePersistence`` as this module names it when called."""
    return PostgresStatePersistence(**kwargs)


class WFOAgentExecutor(AgentExecutor):
    """AgentExecutor that drives the capabilities-based agent's event stream.

    Consumes the pydantic-ai event stream and publishes A2A events (status updates, artifacts) via the
    ``TaskUpdater`` helper, one turn at a time per context.

    The workflow form-fill skill runs inside the agent as a capability. The executor's part is the
    transport around it — the human-in-the-loop transport of the client that is calling (``adapters.hitl``;
    kagent's extension in ``kagent``, by default the only one): before the run, the conversation's open form and the
    human's response carried by the message go on the run state; after the run, a stop of the skill is
    delivered as an ``input-required`` pause on the task, and anything else as completed text.
    """

    def __init__(
        self,
        agent: "WFOAgent",
        transports: Sequence[A2AHitl] | None = None,
        *,
        state: StateBackend | None = None,
        turns: ConversationLocks | None = None,
        commit_before_settle: bool = False,
        token_reader: Callable[[RequestContext], str | None] | None = None,
    ) -> None:
        """By default the standalone agent's executor; substrate mode passes the rest (see ``app.build_agent_executor``).

        ``state`` is where the conversations' memory lives (default: core's database), ``turns`` which turns of a
        conversation run together (default: ``ConversationLocks``). With ``commit_before_settle`` a turn's memory is
        committed by the task store just before it settles the task (``BEFORE_SETTLE_KEY``), and discarded when it
        cannot (``ON_UNSETTLED_KEY``), instead of right after the run. ``token_reader`` reads the person's token of a
        request; with one, a request without a token fails before the run. Without one, the token is the message's
        ``auth_token`` metadata, and a request without it runs as the service.
        """
        self.agent = agent
        self.transports: Sequence[A2AHitl] = (KagentHitl(),) if transports is None else transports
        self._state: StateBackend = (
            PostgresStateBackend(persistence_factory=_core_database_persistence) if state is None else state
        )
        self._locks = ConversationLocks() if turns is None else turns
        self._commit_before_settle = commit_before_settle
        self._token_reader = token_reader
        self._running: set[str] = set()  # the tasks whose run is in progress
        self._cancel_requested: set[str] = set()  # of those, the ones the client cancelled (the SDK wrote that)

    @staticmethod
    def _conversation(context: RequestContext) -> str:
        """The conversation this call belongs to: what its memory and its open form are keyed on.

        The chat a parent agent forwards with the call when it does (``_LINEAGE_HEADERS``), otherwise the
        A2A context. Keying on the context alone would let one chat continue, or end, another chat's form
        whenever a parent reuses a context across chats, and lose the form when it opens one per call.
        """
        headers = WFOAgentExecutor._headers(context)
        return next((headers[name] for name in _LINEAGE_HEADERS if headers.get(name)), context.context_id or "")

    @staticmethod
    def _headers(context: RequestContext) -> dict[str, str]:
        """The request headers kagent stamps on the call (lowercase names); empty without a call context."""
        return (context.call_context.state.get("headers") or {}) if context.call_context else {}

    def _scratch_root(self, context: RequestContext) -> Path | None:
        """The scratch root when an agent is calling, else ``None``: a person gets the answer without files."""
        return agent_settings.SCRATCH_DIR if self._headers(context).get(_SOURCE_HEADER) == _AGENT_SOURCE else None

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Run the turn. A retry of this request (same conversation, same text) cancels it, as a cancel of the task does.

        Other requests of the conversation (a planner sends several in parallel) run at the same time; each merges
        what it adds to the conversation's memory when it saves. A turn that continues an open form, or carries a
        form response (its answer as data, no text: never taken for a retry), runs alone (see ``_hold``).
        """
        task_id = context.task_id or ""
        if context.call_context is not None:
            context.call_context.state[_TASK_ID_STATE_KEY] = task_id
        self._running.add(task_id)
        try:
            request = request_key(context.get_user_input())
            async with self._locks.turn(
                self._conversation(context), supersede=bool(request), request=request, exclusive=False
            ):
                await self._execute(context, event_queue)
        except asyncio.CancelledError:
            await self._stopped(context, event_queue)
            raise
        finally:
            self._running.discard(task_id)
            self._cancel_requested.discard(task_id)

    async def _stopped(self, context: RequestContext, event_queue: EventQueue) -> None:
        """The task's run was cancelled: log it, and end the task as canceled unless the client's cancel did."""
        task_id, context_id = context.task_id or "", context.context_id or ""
        by_client = task_id in self._cancel_requested
        logger.warning(
            "A2A execute: Task cancelled",
            task_id=task_id,
            reason="the client cancelled the task" if by_client else "a newer request for the conversation, or a stop",
        )
        if not by_client:
            try:
                await TaskUpdater(event_queue, task_id, context_id).cancel()
            except Exception:  # noqa: BLE001 - the queue may be closed already; the cancellation goes on regardless
                logger.debug("A2A execute: cannot publish the cancellation", task_id=task_id, exc_info=True)

    @asynccontextmanager
    async def _hold(
        self, conversation: str, persistence: StatePersistence, *, asks: bool
    ) -> AsyncGenerator[StoredThread | None, None]:
        """Hold the conversation as the turn needs it; the stored thread the turn starts from.

        A turn that ``asks`` something (it has text) runs alongside the conversation's other such turns, unless the
        conversation has a form open: then, like a form response, it runs alone, after the turns before it, so it
        continues the form where the last step left it. Which one is known only once the thread is read, under
        the shared hold; a turn that finds a form open lets go and waits for the conversation to itself.
        """
        if asks:
            async with self._locks.shared(conversation):
                base = await persistence.load_thread()
                if base is None or base.state.form_fill is None:
                    yield base
                    return
        async with self._locks.exclusive(conversation):
            yield await persistence.load_thread()

    async def _execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or ""
        context_id = context.context_id or ""
        conversation = self._conversation(context)
        updater = TaskUpdater(event_queue, task_id, context_id)

        # A new task: the SDK expects it announced before its first status (unless substrate mode's wrapper did).
        if context.current_task is None and not self._announced(context):
            history = [context.message] if context.message is not None else None
            await event_queue.enqueue_event(
                new_task(task_id, context_id, TaskState.TASK_STATE_SUBMITTED, history=history)
            )
        await updater.start_work()

        user_input = context.get_user_input()
        auth_token = (
            self._parse_auth_token(context.message) if self._token_reader is None else self._token_reader(context)
        )
        if self._token_reader is not None and auth_token is None:  # never the service: fail before the run
            logger.warning("A2A execute: no person's token, the task fails", task_id=task_id)
            await updater.failed(message=updater.new_agent_message(parts=[new_text_part(NO_PERSON_TOKEN_MESSAGE)]))
            return
        # The transport of the client that is calling: it asked for native pauses (a form needs them).
        transport = next((t for t in self.transports if t.shows_stops(context)), None)

        run_id = uuid.uuid4()
        # The conversation's memory and open form. A form being filled spans turns: it is what the
        # skill continues, with the human's response to its stop when this message carries one.
        persistence = self._state.open(conversation, run_id)
        try:
            logger.debug("A2A execute: starting", task_id=task_id, user_input=user_input[:100] if user_input else "")

            async with self._hold(conversation, persistence, asks=bool(request_key(user_input))) as base:
                prior_state = base.state if base is not None else None
                session = prior_state.form_fill if prior_state is not None else None
                response = transport.read(session, context) if transport is not None else None
                if isinstance(response, dict):  # the transport answers this message itself
                    await self._send(updater, NO_RESULTS, response)
                    return

                state, final_output = await run_turn(
                    self.agent,
                    self._state.run_session,
                    thread=conversation,
                    run_id=run_id,
                    agent_type="a2a",
                    prior_state=prior_state,
                    user_input=user_input,
                    hitl=transport is not None,
                    form_input=response if isinstance(response, FormInput) else None,
                    auth_token=auth_token,
                    on_artifact=self._publisher(updater),
                    scratch=await off_loop(conversation_folder, conversation, self._scratch_root(context)),
                    deadline=agent_settings.A2A_TASK_DEADLINE_SECONDS or None,
                )

                reply = state.form_reply
                stop = None
                if reply is not None:
                    # The skill's reply, in place of the model's prose and rendered blocks — as a pause when
                    # it is a stop (recorded on the session, so before the snapshot).
                    final_output = transport.words(reply) if transport is not None else reply.text
                    stop = transport.pause(reply, state.form_fill, context) if transport is not None else None

                await persistence.save_turn(state, base)  # merges what other turns saved since ``base``
                await self._commit(context, persistence)
            await self._send(updater, final_output or NO_RESULTS, stop)

        except asyncio.CancelledError:
            await self._discard(context, persistence)  # nothing of a cancelled turn is kept
            raise
        except RunIncompleteError as incomplete:
            await self._discard(context, persistence)
            logger.warning("A2A execute: Task incomplete", task_id=task_id, reason=incomplete.reason)
            await updater.failed(
                message=updater.new_agent_message(
                    parts=[new_text_part(f"Task failed: {incomplete.reason}, and no results were gathered.")]
                )
            )
        except Exception as error:
            await self._discard(context, persistence)
            if is_no_person_token(error):  # Core refused a call without the person's token (substrate mode)
                logger.warning("A2A execute: no person's token for a call to Core, the task fails", task_id=task_id)
                await updater.failed(message=updater.new_agent_message(parts=[new_text_part(NO_PERSON_TOKEN_MESSAGE)]))
                return
            logger.exception("A2A execute: Task failed", task_id=context.task_id)
            await updater.failed(message=updater.new_agent_message(parts=[new_text_part("Task execution failed")]))

    @staticmethod
    def _announced(context: RequestContext) -> bool:
        """Whether substrate mode's settled executor announced the task already (and waited for it to be saved)."""
        return context.call_context is not None and PERSISTED_KEY in context.call_context.state

    async def _commit(self, context: RequestContext, persistence: StatePersistence) -> None:
        """Commit the saved turn now; or, with ``commit_before_settle``, leave it to the task store's hooks."""
        if not self._commit_before_settle:
            await persistence.commit()
            return
        if context.call_context is None:
            raise RuntimeError("a commit before the task settles needs the request's call context")
        context.call_context.state[BEFORE_SETTLE_KEY] = persistence.commit
        context.call_context.state[ON_UNSETTLED_KEY] = persistence.rollback

    @staticmethod
    async def _discard(context: RequestContext, persistence: StatePersistence) -> None:
        """Forget the turn: roll back what it saved, and leave the task store no commit to make."""
        if context.call_context is not None:
            context.call_context.state.pop(BEFORE_SETTLE_KEY, None)
            context.call_context.state.pop(ON_UNSETTLED_KEY, None)
        await persistence.rollback()

    @staticmethod
    async def _send(updater: TaskUpdater, text: str, stop: dict[str, Any] | None) -> None:
        """The turn's answer: completed text, or — as a stop — an ``input-required`` pause carrying its payload."""
        message = updater.new_agent_message(parts=[new_text_part(text)], metadata=stop)
        if stop is None:
            await updater.complete(message=message)
            return
        message.extensions.extend(stop)  # a payload sits under the URI of the extension that defines it
        await updater.requires_input(message)

    @staticmethod
    def _publisher(updater: TaskUpdater) -> OnArtifact:
        """Tool results that carry an artifact go out as A2A artifacts (a data part), as they happen."""

        def data_part(result: ToolReturnPart) -> Part:
            # A large result is parsed and converted to a protobuf value: CPU-bound, so off the event loop.
            return new_data_part(json.loads(result.model_response_str()))

        async def publish(result: ToolReturnPart) -> None:
            await updater.add_artifact(parts=[await off_loop(data_part, result)])

        return publish

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """The client cancelled the task: end it as canceled. The SDK then cancels the run itself."""
        if (task_id := context.task_id or "") in self._running:
            self._cancel_requested.add(task_id)
        updater = TaskUpdater(event_queue, context.task_id or "", context.context_id or "")
        await updater.cancel()

    @staticmethod
    def _parse_auth_token(message: Message | None) -> str | None:
        """Extract a bearer token from message metadata, if any (for MCP forwarding)."""
        metadata = json_format.MessageToDict(message.metadata) if message is not None else {}
        token = metadata.get("auth_token") or metadata.get("authToken")
        return str(token) if token else None


class CancelOnDisconnectRequestHandler(DefaultRequestHandler):
    """The SDK's request handler, that cancels a task whose client left before the answer.

    The SDK lets a task run on when the client that sent the request goes away (a client may reconnect to it).
    Here the client is a calling agent that timed out and will not come back for this task: it sends its next
    request, and the run it abandoned would go on for minutes, producing an answer nobody reads. The SDK does
    not raise the disconnect to the handler (its subscription swallows the cancellation and ends quietly), so a
    request that has ended is checked instead: a task still *working* after the request that waited for it has
    ended was abandoned, and is cancelled, in the background, through the SDK's own cancellation, so its run
    and its state end the way a ``CancelTask`` ends them. A task that finished, or paused for input, is left.

    A request that waits on the response (a stream, or a call that does not ask to return immediately) is
    covered; a client that polls leaves no sign of leaving, and is handled by the time limit and by the newer
    request.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cancellations: set[asyncio.Task[None]] = set()

    async def on_message_send(self, params: SendMessageRequest, context: ServerCallContext) -> Message | Task:
        try:
            return await super().on_message_send(params, context)
        finally:
            if not params.configuration.return_immediately:
                self._cancel_if_abandoned(params, context)

    async def on_message_send_stream(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> AsyncGenerator[Event, None]:
        try:
            async for event in super().on_message_send_stream(params, context):
                yield event
        finally:
            self._cancel_if_abandoned(params, context)

    def _cancel_if_abandoned(self, params: SendMessageRequest, context: ServerCallContext) -> None:
        """Look, in the background, at the task the request ran, and cancel it when nobody waits for it."""
        if not (task_id := context.state.get(_TASK_ID_STATE_KEY) or params.message.task_id):
            return
        check = asyncio.create_task(self._cancel_when_working(task_id, context), name=f"abandoned-task:{task_id}")
        self._cancellations.add(check)
        check.add_done_callback(self._cancellations.discard)

    async def _cancel_when_working(self, task_id: str, context: ServerCallContext) -> None:
        try:
            task = await self.on_get_task(GetTaskRequest(id=task_id), context)
            if task is None or task.status.state not in _RUNNING_STATES:
                return
            logger.warning("A2A client left before the answer: cancelling the task", task_id=task_id)
            await self.on_cancel_task(CancelTaskRequest(id=task_id), context)
        except A2AError as error:  # the task is finished already, or unknown: nothing is left to cancel
            logger.debug("A2A abandoned task needs no cancel", task_id=task_id, reason=type(error).__name__)
        except Exception:
            logger.exception("A2A abandoned task could not be cancelled", task_id=task_id)


class A2AAdapter:
    """Wires the A2A protocol layer and adds routes to a FastAPI app.

    Usage::

        adapter = A2AAdapter(agent, url="http://localhost:8080/")
        adapter.add_routes(app)
    """

    def __init__(self, agent: "WFOAgent", url: str = "") -> None:
        self.agent = agent
        self.executor = WFOAgentExecutor(agent)
        self.agent_card = AgentCard(
            name="WFO Agent",
            description=AGENT_CARD_DESCRIPTION,
            version="1.0.0",
            # One endpoint, both protocol generations: A2A 1.0, and 0.3 for callers that have not moved yet
            # (kagent before 1.0). The SDK adds the legacy card fields for the 0.3 interface.
            supported_interfaces=[
                AgentInterface(url=url, protocol_binding=TransportProtocol.JSONRPC.value, protocol_version=version)
                for version in (PROTOCOL_VERSION_1_0, PROTOCOL_VERSION_0_3)
            ],
            capabilities=AgentCapabilities(
                streaming=True,
                extensions=[
                    AgentExtension(uri=HITL_EXTENSION_URI, description=HITL_EXTENSION_DESCRIPTION, required=False)
                ],
            ),
            skills=A2A_SKILLS,
            default_input_modes=["application/json"],
            default_output_modes=["text/markdown", "application/json"],
        )
        self.request_handler = CancelOnDisconnectRequestHandler(
            agent_executor=self.executor, task_store=InMemoryTaskStore(), agent_card=self.agent_card
        )

    def add_routes(self, app: FastAPI) -> None:
        """Add the agent card and the JSON-RPC endpoint to a FastAPI app."""
        add_a2a_routes_to_fastapi(
            app,
            agent_card_routes=create_agent_card_routes(self.agent_card),
            jsonrpc_routes=create_jsonrpc_routes(self.request_handler, rpc_url="/", enable_v0_3_compat=True),
        )
