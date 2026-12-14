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

"""One turn of a conversation, as the protocol adapters that carry workflow forms run it.

A2A and chat completions differ in how a request arrives and how the answer leaves. What happens in
between is the same, and is here: one turn at a time per conversation (``ConversationLocks``; a retry of a
request takes the place of the older attempt that is still running), and the agent run on the
conversation's memory and open form, with the human's response as the form-fill skill's input
(``run_turn``), within an optional time limit that ends it with the results it has gathered. Loading the state, reading the response out of the request, recording a
stop and snapshotting stay with the adapter: they are its transport's, or must happen in its order.
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import structlog
from orchestrator.core.db.models import AgentRunTable
from pydantic_ai import DeferredToolResults
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    PartDeltaEvent,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.run import AgentRunResultEvent
from sqlalchemy.orm import Session

from orchestrator_agent.agent import new_deps
from orchestrator_agent.artifacts import QueryArtifact, RenderedBlock, ToolArtifact
from orchestrator_agent.form_fill import session as fs
from orchestrator_agent.form_fill.ledger import bind_conversation
from orchestrator_agent.form_fill.pages import approval
from orchestrator_agent.form_fill.start import answer, pending_start
from orchestrator_agent.mcp_client import bind_outbound_token
from orchestrator_agent.offload import off_loop
from orchestrator_agent.persistence import dump_messages, load_messages
from orchestrator_agent.scratch import SavedFile, Skipped, cut_down, file_line, not_saved_line, save_result
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.state import ApprovalStop, FormPhase, SearchState

if TYPE_CHECKING:
    from orchestrator_agent.agent import WFOAgent

logger = structlog.get_logger(__name__)

NO_RESULTS = "No results"  # what an adapter answers when a run produced no text

# What leads the answer of a run that ended before the model wrote one: the caller must not take the blocks that
# follow for the complete answer.
_INCOMPLETE_NOTE = (
    "Incomplete result: the run stopped because {reason}, so there is no summary. The results below are what "
    "the queries returned until then; treat them as partial."
)

# Called with each tool result that carries an artifact, as it happens (a transport that can deliver one).
OnArtifact = Callable[[ToolReturnPart], Awaitable[None]]


class _Gate:
    """Who may run in one conversation: any number of shared turns, or one exclusive turn and nothing else.

    A waiting exclusive turn goes first: shared turns that arrive after it wait behind it, so a form is never starved
    by a stream of parallel requests.
    """

    def __init__(self) -> None:
        self._changed = asyncio.Condition()
        self._shared = 0
        self._exclusive = False
        self._waiting_exclusive = 0

    @asynccontextmanager
    async def shared(self) -> AsyncGenerator[None, None]:
        async with self._changed:
            await self._changed.wait_for(lambda: not self._exclusive and not self._waiting_exclusive)
            self._shared += 1
        try:
            yield
        finally:
            async with self._changed:
                self._shared -= 1
                self._changed.notify_all()

    @asynccontextmanager
    async def exclusive(self) -> AsyncGenerator[None, None]:
        async with self._changed:
            self._waiting_exclusive += 1
            try:
                await self._changed.wait_for(lambda: not self._exclusive and not self._shared)
            finally:
                self._waiting_exclusive -= 1
                self._changed.notify_all()
            self._exclusive = True
        try:
            yield
        finally:
            async with self._changed:
                self._exclusive = False
                self._changed.notify_all()


class ConversationLocks:
    """Which turns of a conversation may run together.

    The state is loaded, changed and snapshotted per request, and a caller may send several messages for one
    conversation at once (a planner fanning out). Turns that only ask something run together (``shared``): each
    merges what it adds to the conversation's memory when it saves (``PostgresStatePersistence.save_turn``). A turn
    that continues an open form runs alone (``exclusive``): a form step must see the step before it. A
    conversation's bookkeeping lives only while a turn of it runs or waits.

    A caller that gives up on a request (a timeout) and sends it again for the same conversation leaves the
    first turn running: making the retry wait for it means waiting for an answer nobody reads any more. A
    turn that ``supersede``s takes the place of the turns of its conversation that ask the same ``request``
    and are still running or waiting: they are cancelled, and it starts as soon as they have unwound.

    Only a retry supersedes. A conversation can legitimately have several different requests at once; those do
    not cancel each other.
    """

    def __init__(self) -> None:
        self._gates: defaultdict[str, _Gate] = defaultdict(_Gate)
        self._users: Counter[str] = Counter()
        self._tasks: defaultdict[str, list[tuple[asyncio.Task[Any], str]]] = defaultdict(list)

    def __len__(self) -> int:
        """The conversations with a turn running or waiting."""
        return len(self._users)

    @asynccontextmanager
    async def turn(
        self, conversation: str, *, supersede: bool = False, request: str = "", exclusive: bool = True
    ) -> AsyncGenerator[None, None]:
        """Take part in the conversation for one turn; holding it alone when ``exclusive``.

        ``request`` is what the turn asks, in a form that is equal for a retry of the same request (see
        :func:`request_key`). With ``supersede``, the older turns of the conversation with an equal
        ``request`` are cancelled; the others are left running. Without ``exclusive`` the turn takes no hold: it
        takes ``shared`` or ``exclusive`` itself once it knows which it needs.
        """
        me = asyncio.current_task()
        retried = self._cancel_retried(conversation, me, request) if supersede else []
        self._users[conversation] += 1
        if me is not None:
            self._tasks[conversation].append((me, request))
        try:
            if retried:  # the retry goes on once they are gone, so it starts from what they left
                await asyncio.wait(retried)
            async with self.exclusive(conversation) if exclusive else nullcontext():
                yield
        finally:
            if me is not None:
                self._tasks[conversation].remove((me, request))
            self._users[conversation] -= 1
            if not self._users[conversation]:
                del self._users[conversation]
                self._gates.pop(conversation, None)
                self._tasks.pop(conversation, None)

    def shared(self, conversation: str) -> Any:
        """Run alongside the conversation's other shared turns (inside ``turn``)."""
        return self._gates[conversation].shared()

    def exclusive(self, conversation: str) -> Any:
        """Run alone in the conversation (inside ``turn``)."""
        return self._gates[conversation].exclusive()

    def _cancel_retried(self, conversation: str, me: asyncio.Task[Any] | None, request: str) -> list[asyncio.Task[Any]]:
        """Cancel the turns of ``conversation`` that run or wait on the same ``request``, other than the one of ``me``."""
        others = [(task, asked) for task, asked in self._tasks.get(conversation, []) if task is not me]
        retried = [task for task, asked in others if asked == request]
        for task in retried:
            task.cancel()
        if retried:
            logger.warning(
                "A newer request supersedes the running turn(s) of the conversation: cancelled them",
                conversation=conversation,
                decision="superseded",
                reason="the newer request is a retry: the same request text",
                cancelled=len(retried),
            )
        if len(others) > len(retried):
            logger.info(
                "A newer request of the conversation asks something else than the running turn(s): left running",
                conversation=conversation,
                decision="kept",
                reason="a different request text: not a retry, so the older turns keep running",
                running=len(others) - len(retried),
            )
        return retried


class SingleSessionTurns(ConversationLocks):
    """The turns of a substrate Session: one at a time, so no turn supersedes, waits for or shares with another.

    The Session's one active turn is serialised by the substrate's settled executor (a send while a turn runs is
    refused), so there is nothing to gate here: ``turn`` takes no hold and cancels nothing, and ``shared`` and
    ``exclusive`` hold nothing.
    """

    @asynccontextmanager
    async def turn(
        self, conversation: str, *, supersede: bool = False, request: str = "", exclusive: bool = True
    ) -> AsyncGenerator[None, None]:
        yield

    def shared(self, conversation: str) -> Any:
        return nullcontext()

    def exclusive(self, conversation: str) -> Any:
        return nullcontext()


def request_key(text: str | None) -> str:
    """The form of a request's text in which a retry equals the request it retries: whitespace-normalised."""
    return " ".join((text or "").split())


class RunIncompleteError(Exception):
    """The run ended without an answer (a time limit, or the model returned nothing usable) and gathered no results."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def waiting_start(state: SearchState | None) -> tuple[ToolCallPart, ApprovalStop] | None:
    """The start a conversation waits on, with what a person is shown to approve; None when it waits on none."""
    if state is None or (session := state.form_fill) is None or session.status != FormPhase.CONFIRMING:
        return None
    call = pending_start(load_messages(state.message_history) or [])
    return (call, approval(session)) if call is not None else None


def settle(
    state: SearchState, call: ToolCallPart, read: tuple[DeferredToolResults | None, bool], words: str
) -> DeferredToolResults | None:
    """The person's decision on the waiting start, to go on with (``run_turn``'s ``approval``); None for none.

    ``read`` is the decision as the client carried it. When it carried none, ``words`` the person sent
    instead decline the start for now. An outright rejection closes the form here, in code.
    """
    decided, rejected = read
    if decided is None and words:
        decided, rejected = answer(call, False, words)
    if rejected and state.form_fill is not None:
        fs.close(state.form_fill)
        state.form_fill = None
    return decided


async def run_turn(
    agent: "WFOAgent",
    db_session: Session | None,
    *,
    thread: str,
    run_id: UUID,
    agent_type: str,
    prior_state: SearchState | None,
    user_input: str,
    hitl: bool,
    auth_token: str | None,
    on_artifact: OnArtifact | None = None,
    approval: DeferredToolResults | None = None,
    scratch: Path | None = None,
    deadline: float | None = None,
) -> tuple[SearchState, str]:
    """Run the agent for one turn of ``thread``; the run's state and its answer.

    The run is recorded in ``db_session`` (None: it is not recorded), the conversation's earlier turns are
    replayed as its message history, and its open form is continued. ``hitl`` says the caller can show a person
    an approval: a start needs one, and the caller shows it when the run stops for it. ``approval`` is the
    person's decision on the start the thread waits on: the run then goes on from that call, without a new
    message. The answer is the agent's prose plus the deterministically rendered chart/table blocks. The caller
    snapshots the state.

    ``scratch`` is the conversation's scratch folder (see :mod:`orchestrator_agent.scratch`; its name is the
    conversation's id): the rows of the final tool round are saved there, and the answer names the files.

    The run is bound to ``thread`` (``form_fill.ledger.bind_conversation``): a start ledger records the run's
    approved start under it.

    ``deadline`` is the longest the run may take, in seconds (None: no limit). A run that reaches it, or
    that ends because the model returned nothing usable, answers with the results it has gathered, marked as
    incomplete; with none to show it raises ``RunIncompleteError``.
    """
    deps = new_deps(user_input=user_input)
    deps.state.run_id = run_id
    if db_session is not None:  # a backend without run records (the files of substrate mode) passes None
        db_session.add(AgentRunTable(run_id=run_id, thread_id=thread, agent_type=agent_type))
        db_session.commit()

    deps.state.hitl = hitl
    deps.state.form_fill = prior_state.form_fill if prior_state is not None else None
    # The memory the turn is snapshotted with when the run ends without a result of its own (see ``_run_model``).
    deps.state.message_history = list(prior_state.message_history) if prior_state is not None else []
    # Multi-turn memory: the caller only needs to send the latest user turn.
    message_history = await off_loop(load_messages, prior_state.message_history if prior_state else [])

    with bind_outbound_token(auth_token), bind_conversation(thread):
        output = await _run_model(agent, user_input, deps, message_history, on_artifact, approval, scratch, deadline)
    return deps.state, output


@dataclass
class _ToolRounds:
    """The tool results of a run, grouped by tool round, each with its rendered block.

    A round is the tool results produced between two model responses; the model sees one round before it
    decides on the next, so a probe (a schema check, an aggregation over every location) and the query
    it prepared are different rounds. The event stream has no explicit round marker, but a tool call that
    follows a tool result can only come from a new model response, which is where a round starts.

    A result is kept with its block: the block of a non-empty query result, ``None`` for any other result.
    """

    rounds: list[list[tuple[ToolReturnPart, str | None]]] = field(default_factory=lambda: [[]])
    _has_results: bool = False

    def call(self) -> None:
        """A tool call was made: after results it is the first of a new round."""
        if self._has_results:
            self.rounds.append([])
            self._has_results = False

    def result(self, part: object) -> None:
        """A tool result arrived; a non-empty query result brings its block to the current round."""
        self._has_results = True
        match part:
            case ToolReturnPart(metadata=QueryArtifact(total_results=n, rendered_block=RenderedBlock() as block)) if n:
                self.rounds[-1].append((part, block.to_markdown()))
            case ToolReturnPart():
                self.rounds[-1].append((part, None))

    def final_round(self) -> list[tuple[ToolReturnPart, str | None]]:
        """The results, each with its block, of the last round that has a block; empty when none has."""
        return next((r for r in reversed(self.rounds) if any(block is not None for _, block in r)), [])

    def final_blocks(self) -> list[str]:
        """The blocks of the last round that has any, each once, in order."""
        return list(dict.fromkeys(block for _, block in self.final_round() if block is not None))

    def final_results(self) -> list[ToolReturnPart]:
        """The tool results of the same round ``final_blocks`` takes its blocks from."""
        return [part for part, _ in self.final_round()]


async def _stream(
    agent: "WFOAgent",
    user_input: str,
    deps: Any,
    message_history: list[ModelMessage] | None,
    on_artifact: OnArtifact | None,
    tool_rounds: _ToolRounds,
    approval: DeferredToolResults | None = None,
) -> str:
    """Stream the run's events: artifacts go out as they happen, results are noted in ``tool_rounds``; the prose.

    With an ``approval`` the run goes on from the start call the thread waits on, without a new prompt.
    """
    final_output = ""
    prompt = None if approval is not None else user_input
    async with agent.run_stream_events(
        prompt, deps=deps, message_history=message_history, deferred_tool_results=approval
    ) as events:
        async for event in events:
            match event:
                case FunctionToolCallEvent():
                    tool_rounds.call()
                case FunctionToolResultEvent(part=ToolReturnPart(metadata=ToolArtifact()) as result):
                    if on_artifact is not None:
                        await on_artifact(result)
                    tool_rounds.result(result)
                case FunctionToolResultEvent(part=result):
                    tool_rounds.result(result)
                case AgentRunResultEvent():
                    final_output = str(event.result.output)
                    deps.state.message_history = await off_loop(dump_messages, event.result.all_messages())
                    deps.state.turn_messages = await off_loop(dump_messages, event.result.new_messages())
                case PartDeltaEvent():
                    pass
                case _:
                    logger.debug("Agent run: event", event_type=type(event).__name__)
    return final_output


async def _run_model(
    agent: "WFOAgent",
    user_input: str,
    deps: Any,
    message_history: list[ModelMessage] | None,
    on_artifact: OnArtifact | None,
    approval: DeferredToolResults | None = None,
    scratch: Path | None = None,
    deadline: float | None = None,
) -> str:
    """Stream one model run: artifacts go out as they happen; the prose plus rendered blocks is returned.

    With a ``scratch`` folder, the rows of the results behind those blocks are saved there as well, and the
    blocks are followed by what the calling agent needs to read them.

    A run that reaches ``deadline`` (seconds; None: no limit), or whose model returns nothing usable once its
    retries are used up, ends there: the answer is a note that it is incomplete followed by the blocks of the
    results gathered so far, or ``RunIncompleteError`` when there are none.
    """
    final_output = ""
    stopped: str | None = None
    tool_rounds = _ToolRounds()
    limit = asyncio.timeout(deadline)
    try:
        async with limit:
            final_output = await _stream(agent, user_input, deps, message_history, on_artifact, tool_rounds, approval)
    except UnexpectedModelBehavior as exc:
        logger.warning("Agent run ended without an answer: the model returned nothing usable", error=str(exc))
        stopped = "the model returned no usable answer"
    except TimeoutError:
        if not limit.expired():
            raise
        logger.warning("Agent run ended without an answer: the time limit was reached", deadline_seconds=deadline)
        stopped = f"the time limit of {deadline:g} seconds was reached"
    # Append chart/table blocks after the agent's prose. The agent only sees raw data (no ToolReturn.content
    # relay), so it just summarises — the adapter guarantees the block appears. Only the non-empty blocks of
    # the last round that produced any are appended: earlier rounds are the model probing (a schema, a
    # grouping over every location) on its way to the real query, and their tables would bury the answer.
    # ``on_artifact`` has already seen every artifact, so a client that renders them itself loses nothing.
    blocks = await _reply_blocks(tool_rounds, scratch)
    if stopped is not None:
        if not blocks:
            raise RunIncompleteError(stopped)
        final_output = _INCOMPLETE_NOTE.format(reason=stopped)
    if blocks:
        final_output = final_output.rstrip() + "\n\n" + "\n\n".join(blocks)
    return final_output


async def _reply_blocks(tool_rounds: _ToolRounds, scratch: Path | None) -> list[str]:
    """What follows the agent's prose: the blocks of the final round, and where their rows were saved.

    A result that was saved has its table cut down when it is long and is followed by the line that names its
    file, or by the line that says it was too large. A result that could not be saved is shown as it is.
    """
    final = tool_rounds.final_round()
    saves = [await _save(scratch, part) for part, _ in final]
    conversation = scratch.name if scratch is not None else ""
    shown = dict.fromkeys((block, saved) for (_, block), saved in zip(final, saves, strict=True))
    return [segment for block, saved in shown for segment in _segments(block, saved, conversation)]


def _segments(block: str | None, saved: SavedFile | Skipped | None, conversation: str) -> list[str]:
    """The reply text of one result: its block (cut down when its rows are saved) and the line about its file."""
    shown = [] if block is None else [block]
    virtual_dir = agent_settings.SCRATCH_VIRTUAL_DIR
    match saved:
        case SavedFile():
            max_rows, preview_rows = (
                agent_settings.SCRATCH_REPLY_TABLE_MAX_ROWS,
                agent_settings.SCRATCH_REPLY_PREVIEW_ROWS,
            )
            return [
                *(cut_down(text, saved, virtual_dir, max_rows, preview_rows) for text in shown),
                file_line(conversation, virtual_dir, saved),
            ]
        case Skipped():
            return [*shown, not_saved_line(saved)]
        case _:
            return shown


async def _save(scratch: Path | None, part: ToolReturnPart) -> SavedFile | Skipped | None:
    """Save the rows of ``part`` in ``scratch``; ``None`` when there is nothing to save or it failed (logged).

    Saving is best-effort: whatever goes wrong, the answer is the one there would be without a scratch folder.
    """
    if scratch is None:
        return None
    try:
        return await off_loop(save_result, scratch, part.tool_name, part.content, agent_settings.SCRATCH_MAX_FILE_BYTES)
    except Exception as exc:  # noqa: BLE001 - a failed save must never change or fail the answer
        logger.error("Cannot save the tool result", conversation=scratch.name, tool_name=part.tool_name, error=str(exc))
        return None


__all__ = [
    "NO_RESULTS",
    "ConversationLocks",
    "OnArtifact",
    "RunIncompleteError",
    "request_key",
    "run_turn",
    "settle",
    "waiting_start",
]
