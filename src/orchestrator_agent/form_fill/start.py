# Copyright 2019-2026 SURF, GÉANT.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The start that waits for the person: which call it is, and what the model is told when they did not approve.

The start is the framework's tool approval (``skill.start``). Every route that can show an approval needs the
same two things around it: the ``start_workflow`` call a thread waits on, and the words the call's result
carries when the person rejected the start or wrote something instead of deciding. With a start ledger
(substrate mode), a denial of a call that had already started the workflow says so instead (``truthful``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic_ai import DeferredToolResults, ToolDenied
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

from orchestrator_agent.form_fill import session as fs
from orchestrator_agent.form_fill.ledger import STARTED, StartLedger, checked
from orchestrator_agent.state import ApprovalStop, SearchState
from orchestrator_agent.tool_names import START_WORKFLOW_TOOL

# What the model is told, as the result of the start that was waiting, when the person did not approve it.
REJECTED = "The person rejected the start. The form is closed and nothing was started."
NOT_APPROVED = "Not approved: nothing was started. The person wants to talk about it first and wrote:"
# What the model is told instead when the call the person did not approve had already started, or tried to start, the
# workflow (its start ledger has a record: substrate mode, after a turn that made the start was rolled back).
ALREADY_STARTED = (
    "The person did not approve this start, but it had already been made: the orchestrator started process "
    "{process_id} for it earlier. The agent cannot undo that, so the rejection did not stop it. The form is closed. "
    "Tell the person, and do not offer to start the workflow again."
)
WROTE = "With the rejection the person wrote:"
OUTCOME_UNKNOWN_DENIED = (
    "The person did not approve this start, but it had already been attempted, and whether the orchestrator started "
    "the workflow is unknown. The form is closed. Tell the person to check the workflow's processes in the "
    "orchestrator; do not offer to start it again before they have."
)


def pending_start(history: Sequence[ModelMessage]) -> ToolCallPart | None:
    """The ``start_workflow`` call the thread waits on: the last one, while it has no result yet."""
    answered = {
        part.tool_call_id
        for message in history
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    calls = [
        part
        for message in history
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart) and part.tool_name == START_WORKFLOW_TOOL
    ]
    return calls[-1] if calls and calls[-1].tool_call_id not in answered else None


def answer(call: ToolCallPart, approved: bool, words: str = "") -> tuple[DeferredToolResults, bool]:
    """A person's decision on the waiting start as the call's result, and whether it rejects the start outright.

    Not approving with words declines the start for now: the model reads them and acts on them. Not
    approving without a word rejects it, and the caller closes the form.
    """
    if approved:
        return DeferredToolResults(approvals={call.tool_call_id: True}), False
    told = f"{NOT_APPROVED} {words!r}" if words else REJECTED
    return DeferredToolResults(approvals={call.tool_call_id: ToolDenied(told)}), not words


async def truthful(
    ledger: StartLedger,
    conversation: str,
    waiting: tuple[ToolCallPart, ApprovalStop],
    decided: DeferredToolResults,
    state: SearchState,
) -> DeferredToolResults:
    """The person's decision on the ``waiting`` start, unless it denies a start the call made already (or may have).

    A denial of a call the ledger has a record of cannot stop that start; the model is told the start was made (with
    its process) or that its outcome is unknown, and the form closes. A denial without a record, and an approval, are
    left as they are. What the person wrote with the rejection is kept. A record that cannot be read, or names another
    workflow, raises: the turn fails, so a person cannot reject a start whose record is unreadable either.
    """
    call, stop = waiting
    denied = decided.approvals.get(call.tool_call_id)
    if not isinstance(denied, ToolDenied):
        return decided
    record = checked(await ledger.get(conversation, call.tool_call_id), stop.workflow_key)
    if record is None:
        return decided
    if state.form_fill is not None:  # an outright rejection closed it already
        fs.close(state.form_fill)
        state.form_fill = None
    told = (
        ALREADY_STARTED.format(process_id=record.process_id or "(core gave no id)")
        if record.status == STARTED
        else OUTCOME_UNKNOWN_DENIED
    )
    # What the person wrote with the rejection still reaches the model.
    wrote = denied.message.removeprefix(NOT_APPROVED).strip() if denied.message.startswith(NOT_APPROVED) else ""
    return DeferredToolResults(approvals={call.tool_call_id: ToolDenied(f"{told} {WROTE} {wrote}" if wrote else told)})


def question(stop: ApprovalStop) -> str:
    """What a person is asked at the start, for a client that shows it in words."""
    return f"Start workflow {stop.workflow_key} with these values?"


def listed(stop: ApprovalStop) -> str:
    """The values the workflow starts with, one per line, for a client that shows them as text."""
    shown = {
        name: value if isinstance(value, str) else json.dumps(value, default=str) for name, value in stop.values.items()
    }
    return "\n".join(f"- {name}: {value}" for name, value in shown.items())


__all__ = [
    "ALREADY_STARTED",
    "NOT_APPROVED",
    "OUTCOME_UNKNOWN_DENIED",
    "REJECTED",
    "answer",
    "listed",
    "pending_start",
    "question",
    "truthful",
]
