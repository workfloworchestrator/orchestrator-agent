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

"""The workflow form-fill skill: the state machine behind the page tools, the approval and the start.

A form is filled by the model in conversation with the person: it reads their words into the current
page and submits it (``submit``), searches a long list (``search``), brings an earlier page back
(``restart``) or ends the form (``cancel``). Everything that must not be the model's is here, in code:
which page is current and which pages core accepted (``session``), what a page's schema fills by itself
(``pages.obvious``), what the person is shown to approve (``approval``), and the start itself (``start``),
which runs only once they approved. Core's own validation is the only validation: it also refuses a
searched field's value that its options tool did not offer.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import structlog
from orchestrator.core.schemas.mcp_tools import GetWorkflowFormOptionsRequest, WorkflowFormOptions, WorkflowFormPage
from orchestrator.core.schemas.process import ProcessIdSchema
from orchestrator.core.schemas.workflow import WorkflowSchema
from pydantic import TypeAdapter, ValidationError
from pydantic_ai import ApprovalRequired, ModelRetry
from pydantic_forms.core import FormFieldError

from orchestrator_agent.form_fill import session as fs
from orchestrator_agent.form_fill.ledger import (
    STARTED,
    StartLedger,
    StartLedgerError,
    StartRecord,
    StartRecordExistsError,
    bound_conversation,
    checked,
    ledger_digest,
)
from orchestrator_agent.form_fill.model import fields_of, options_of
from orchestrator_agent.form_fill.pages import CallTool, approval, describe, fillable, obvious, page_of, searched
from orchestrator_agent.mcp_client import caller_key, is_no_person_token
from orchestrator_agent.state import SUBSCRIPTION_ID, FormFillSession, FormPhase, SearchState
from orchestrator_agent.tool_names import (
    CREATE_WORKFLOW_TOOL,
    GET_WORKFLOW_FORM_OPTIONS_TOOL,
    JSON_DATA_PARAM,
    LIST_WORKFLOWS_TOOL,
    WORKFLOW_KEY_PARAM,
)

logger = structlog.get_logger(__name__)

# Core's tool results are validated with core's own response models (the agent depends on orchestrator-core),
# and its tool arguments are built from core's request models — nothing here spells out a field of either.
_WORKFLOW_LIST: TypeAdapter[list[WorkflowSchema]] = TypeAdapter(list[WorkflowSchema])
_WORKFLOWS_TTL = 300.0  # seconds a caller's workflow catalogue is cached
_CATALOGUES = 64  # the callers whose catalogue is kept at most (the least recently used goes first)

_LedgerKey = tuple[StartLedger, str, str]  # where a start is recorded: the ledger, the conversation, the tool call

MAX_FOUND = 50  # options a search answers with; a list that fits comes whole, for the model to pick from
COMPLETE_NOTE = "Every page is accepted. Call start_workflow now: it asks the person to approve the start."
CANNOT_APPROVE = "this client cannot approve a start, so nothing was started"
# What the model is told when the approved start was attempted before and core's answer never arrived.
OUTCOME_UNKNOWN = (
    "This start was attempted before, and whether the orchestrator started the workflow is unknown; nothing was "
    "started now. The form is closed."
)
OUTCOME_UNKNOWN_NOTE = (
    "Tell the person to check the workflow's processes in the orchestrator before asking to start it again; do not "
    "offer to start it until they have."
)
# Added to what the model is told of a failed start whose attempt the ledger keeps (substrate mode).
OUTCOME_UNKNOWN_AFTER_FAILURE = (
    "The start may nevertheless have reached the orchestrator: whether it started the workflow is unknown. Tell the "
    "person to check the workflow's processes in the orchestrator before asking to start it again; do not offer to "
    "start it until they have."
)
# What the model is told when the start could not be recorded ahead (substrate mode): it was not made.
NOT_RECORDED = "The start could not be recorded, so it was not made: nothing was started."
NOT_RECORDED_NOTE = (
    "Tell the person the workflow was not started. If this keeps happening, an operator has to look at the agent's "
    "volume (it must be writable and allow hard links)."
)


@dataclass
class FormFillSkill:
    # Where the approved starts are recorded ahead, so the same approval replayed never calls core; None: not recorded.
    ledger: StartLedger | None = None
    # Core's catalogue as each caller was shown it (``mcp_client.caller_key``: a hash, never the token), with when it
    # was fetched; the least recently used is let go past ``_CATALOGUES``.
    _catalogues: OrderedDict[str, tuple[float, dict[str, str]]] = dc_field(
        default_factory=OrderedDict, init=False, repr=False
    )

    # --- core's catalogue ---------------------------------------------------

    async def workflows(self, call_tool: CallTool) -> dict[str, str]:
        """Core's workflows, tasks included, as ``{key: description}``, as core shows them to the caller.

        Core authorises per person, so the catalogue is cached per caller (the person whose token is bound, or the
        service), briefly: one person's catalogue never decides another's key check.
        """
        caller, now = caller_key(), time.monotonic()
        cached = self._catalogues.get(caller)
        if cached is not None and now - cached[0] < _WORKFLOWS_TTL:
            self._catalogues.move_to_end(caller)
            return cached[1]
        listed = _WORKFLOW_LIST.validate_python(await call_tool(LIST_WORKFLOWS_TOOL, {}))
        catalogue = {wf.name: wf.description or wf.name for wf in listed}
        self._catalogues[caller] = (now, catalogue)
        self._catalogues.move_to_end(caller)
        if len(self._catalogues) > _CATALOGUES:
            self._catalogues.popitem(last=False)
        return catalogue

    # --- the page tools ----------------------------------------------------------------------------

    async def open(
        self, state: SearchState, call_tool: CallTool, workflow_key: str, subscription_id: str | None = None
    ) -> dict[str, Any]:
        """Open the form the model handed off: its first page from core; what the model is told about it.

        A subscription the model passed on is submitted by code where the first page asks for one (every
        modify and terminate workflow's), so core's verdict on it is the first thing the model sees.
        """
        session = FormFillSession(workflow_key=workflow_key)
        try:
            first = await page_of(call_tool, workflow_key, [])
        except ModelRetry as exc:  # core refuses the workflow itself
            return {"status": "refused", "reason": str(exc)}
        state.form_fill = session
        if first.complete:
            fs.opened(session, None)
            return {"status": "complete", "workflow": workflow_key, "note": COMPLETE_NOTE}
        page = first
        fs.opened(session, page)
        logger.info("Form-fill opened by the model", workflow=workflow_key, subscription_id=subscription_id)
        if subscription_id and any(f.name == SUBSCRIPTION_ID and fillable(f) for f in fields_of(page)):
            return {
                "workflow": workflow_key,
                **await self.submit(session, call_tool, {SUBSCRIPTION_ID: subscription_id}),
            }
        return {"status": "opened", "workflow": workflow_key, "page": describe(page)}

    async def submit(self, session: FormFillSession, call_tool: CallTool, values: Mapping[str, Any]) -> dict[str, Any]:
        """Submit the current page with ``values``: core's verdict on it, and the page that follows.

        What the model sent for fields the page does not have is dropped (and said). What the page fills
        by itself goes in on top.
        """
        page = fs.current(session)
        if page is None:
            return {"error": "The form is complete: nothing to submit. Use restart_from_page to change a page."}
        specs = {field.name: field for field in fields_of(page) if fillable(field)}
        given = {name: value for name, value in values.items() if name in specs}
        ignored = [name for name in values if name not in specs]
        submitted = {**given, **obvious(page)}
        try:
            verdict = await page_of(call_tool, session.workflow_key, [*session.page_inputs, submitted])
        except ModelRetry as exc:  # no verdict on the page: core refuses, or is in trouble
            return {
                "status": "refused",
                "reason": str(exc),
                "note": "Tell the person; try again only if it was a passing failure.",
            }
        if verdict.status == "rejected":
            fs.rejected(session, submitted, verdict.errors)
            return _rejected(page, verdict.errors, ignored)
        if verdict.complete:
            fs.accepted(session, submitted, verdict.labels, None)
            return {"status": "complete", "note": COMPLETE_NOTE}
        fs.accepted(session, submitted, verdict.labels, verdict)
        result: dict[str, Any] = {"status": "accepted", "next_page": describe(verdict)}
        return {**result, "ignored": ignored} if ignored else result

    async def search(
        self, session: FormFillSession, call_tool: CallTool, field: str, words: str, limit: int = MAX_FOUND
    ) -> dict[str, Any]:
        """The options of a field of the current page that the words fit (the first ones, for none).

        A long list is searched by core's options tool; a short one is given whole. A field without
        options says what it takes instead.
        """
        page = fs.current(session)
        if page is None:
            return {"error": "The form is complete: no page to search."}
        properties = (page.schema_ or {}).get("properties") or {}
        spec = next((f for f in fields_of(page) if f.name == field and fillable(f)), None)
        prop = properties.get(field)
        if spec is None or not isinstance(prop, Mapping):
            fields = sorted(f.name for f in fields_of(page) if fillable(f))
            return {"error": f"No field {field!r} on this page. Its fields: {fields}."}
        if searched(prop):
            request = GetWorkflowFormOptionsRequest(
                workflow_key=session.workflow_key,
                page_inputs=session.page_inputs,
                field=field,
                search=words.strip() or None,
                page_values=session.draft,
                limit=limit,
            )
            try:
                answer = await call_tool(GET_WORKFLOW_FORM_OPTIONS_TOOL, request.model_dump())
            except ModelRetry as exc:  # core says why it has none: a field it depends on, a source it cannot read
                return {"error": str(exc)}
            found = WorkflowFormOptions.model_validate(answer)
            if not found.options:
                return {
                    "field": field,
                    "options": [],
                    "note": "No option contains those words: try fewer or other words.",
                }
            return {"field": field, "options": _options(found.options), "truncated": found.total > len(found.options)}
        if options := options_of(spec):  # a short list: all of it is in the page's schema already
            return {"field": field, "options": _options(options[:limit]), "total": len(options)}
        return {"field": field, "note": f"{spec.title} has no option list: it takes a {spec.kind}."}

    async def restart(self, session: FormFillSession, call_tool: CallTool, page: Any) -> dict[str, Any]:
        """Page ``page`` (an accepted one) is current again, as core now describes it; what came after it is dropped."""
        try:
            index = int(page)
        except (TypeError, ValueError):
            return {"error": "page must be the number of an accepted page."}
        if not 0 <= index < len(session.page_inputs):
            return {"error": f"No accepted page {index}: the accepted pages are 0 to {len(session.page_inputs) - 1}."}
        kept = session.page_inputs[:index]
        try:
            verdict = await page_of(call_tool, session.workflow_key, kept)
        except ModelRetry as exc:
            return {"status": "refused", "reason": str(exc)}
        if verdict.complete:  # the form no longer has that page: it is complete as it stands
            fs.restarted(session, index, None)
            return {"status": "complete", "note": COMPLETE_NOTE}
        restarted = verdict
        fs.restarted(session, index, restarted)
        if verdict.status == "rejected":
            fs.rejected(session, {}, verdict.errors)
        return {
            "status": "restarted",
            "page": describe(restarted),
            "note": "Submit it again with the corrected values; the pages after it are filled again.",
        }

    def cancel(self, state: SearchState) -> dict[str, Any]:
        """End the form: nothing was started, the session is dropped."""
        if state.form_fill is not None:
            fs.close(state.form_fill)
        state.form_fill = None
        return {"status": "cancelled", "note": "Nothing was started. Tell the person in one line."}

    # --- the start, which the person approves --------------------------------------------------------

    async def start(
        self, state: SearchState, call_tool: CallTool, *, approved: bool, call_id: str | None = None
    ) -> dict[str, Any]:
        """Start the workflow with exactly the accepted pages, once the person approved; what the model is told.

        Unapproved, the call stops the run for the person's decision (``ApprovalRequired``, with what a
        client shows). A caller that cannot show an approval gets the form closed as prepared. When core
        refuses the start on a page, that page is current again with core's verdict, for the model to fix
        with the person. After any other failure whether core started the process is unknown, and after
        an answer the form is done whatever the answer looks like: in both cases it closes. A call refused because no
        person's token reached the agent (``is_no_person_token``; only once ``forbid_service_token_for_runs`` was
        called) sent nothing to core: it is raised, so the run fails and the form stays as it was.

        With a ``ledger`` (substrate mode) the start is recorded ahead (``form_fill.ledger``), so the same call
        approved again, after the turn that made it was rolled back, never calls core: it is told the first start's
        result, or that its outcome is unknown. The call's record decides first; a record that cannot be read, or
        names another workflow, fails the run (``StartLedgerError``). Without one, ``attempting`` is written before
        ``create_workflow`` is called, and when it cannot be written nothing is started. A process core answered
        makes it ``started``. Only a call that never left the agent (no person's token) removes it: any other failure
        (core's refusal included, and a timeout, a dropped connection, an error after core created the process, a
        cancellation) leaves it, since whether core started the process cannot be told from the error.
        """
        session = state.form_fill
        if session is None or session.status != FormPhase.CONFIRMING:
            return {"error": "The form is not complete yet: fill and submit its pages first."}
        if not state.hitl:
            prepared = approval(session).model_dump(mode="json")
            fs.close(session)
            state.form_fill = None
            return {"status": "prepared", "reason": CANNOT_APPROVE, **prepared}
        if not approved:
            raise ApprovalRequired(metadata=approval(session).model_dump(mode="json"))
        key = self._ledger_key(call_id)
        if key is not None and (told := await _recorded_ahead(*key, state, session)) is not None:
            return told
        args = {WORKFLOW_KEY_PARAM: session.workflow_key, JSON_DATA_PARAM: session.page_inputs}
        try:
            result = await call_tool(CREATE_WORKFLOW_TOOL, args)
        except Exception as exc:
            if is_no_person_token(exc):  # nothing reached core: the run fails, as every call without the person does
                # Nothing left the agent, so nothing was started: the same call may start again. This rests on one
                # token per MCP session: a session is opened with the person's token or not at all, so the refusal
                # comes from opening one, before any request of this call is sent.
                if key is not None:
                    await _forget(*key)
                raise
            told = await self._failed(state, session, call_tool, exc)
            # With a ledger the attempt is kept: core may have started the process whatever the error said.
            return {**told, "warning": OUTCOME_UNKNOWN_AFTER_FAILURE} if key is not None else told
        fs.close(session)
        state.form_fill = None
        started = _started(result, session.workflow_key)
        if key is not None:
            await _record_started(*key, StartRecord.started(session.workflow_key, started))
        return started

    async def _failed(
        self, state: SearchState, session: FormFillSession, call_tool: CallTool, exc: Exception
    ) -> dict[str, Any]:
        """What the model is told of a start that failed: a page core rejects again, or a failed start (form closed)."""
        # An error from core: if its verdict now rejects a page, that page is open again. The verdict is read again
        # only to say so: when it cannot be read, the start is failed and the form closes, as for any other failure
        # (a ``ModelRetry`` from the read let through would make the model try the start again, as a new call).
        verdict = await _verdict_after(call_tool, session) if isinstance(exc, ModelRetry) else None
        if verdict is not None and verdict.status == "rejected":
            return self._refused(session, verdict)
        logger.exception("Form-fill: create_workflow failed", workflow=session.workflow_key)
        fs.close(session)
        state.form_fill = None
        return {"status": "failed", "reason": str(exc) or type(exc).__name__}

    def _ledger_key(self, call_id: str | None) -> _LedgerKey | None:
        """Where this start is recorded (the ledger, the conversation, the tool call); None without a ledger."""
        if self.ledger is None:
            return None
        conversation = bound_conversation()
        if not conversation or not call_id:  # a start the ledger could not find again is not made at all
            raise StartLedgerError("a start with a ledger needs the conversation and the tool call: nothing is started")
        return self.ledger, conversation, call_id

    def _refused(self, session: FormFillSession, verdict: WorkflowFormPage) -> dict[str, Any]:
        """Core refused the start on a page: that page is current again, with core's verdict on it."""
        index = min(verdict.page, len(session.page_inputs) - 1) if session.page_inputs else 0
        values = session.page_inputs[index] if index < len(session.page_inputs) else {}
        page = session.pages[index] if index < len(session.pages) else verdict  # as seen, with its options
        fs.restarted(session, index, page)
        fs.rejected(session, values, verdict.errors)
        return _rejected(page, verdict.errors, [])


# The updates of a started record that a cancellation of their turn left running (``_record_started``).
_RECORDING: set[asyncio.Future[None]] = set()


async def _verdict_after(call_tool: CallTool, session: FormFillSession) -> WorkflowFormPage | None:
    """Core's verdict on the accepted pages after a failed start; None when it cannot be read (logged)."""
    try:
        return await page_of(call_tool, session.workflow_key, session.page_inputs)
    except Exception as exc:  # noqa: BLE001 - after a failed start the form closes, whatever this read does
        logger.warning(
            "Form-fill: the pages could not be read again after the failed start; the form closes",
            workflow=session.workflow_key,
            error=type(exc).__name__,
        )
        return None


def _close(state: SearchState, session: FormFillSession) -> None:
    fs.close(session)
    state.form_fill = None


async def _recorded_ahead(
    ledger: StartLedger, conversation: str, call_id: str, state: SearchState, session: FormFillSession
) -> dict[str, Any] | None:
    """Before the start: the call's record, or an ``attempting`` one written now; None when the start may go on.

    With a record already (``started``, or ``attempting``) the form closes and the model is told what it says. A record
    that cannot be read, or names another workflow, raises (``StartLedgerError``). When the attempt cannot be
    written, nothing is started, and the form stays complete.
    """
    made = checked(await ledger.get(conversation, call_id), session.workflow_key)
    if made is None:
        try:
            await ledger.put(conversation, call_id, StartRecord.attempting(session.workflow_key))
        except StartRecordExistsError:  # another turn on this volume wrote it since: that record decides
            made = checked(await ledger.get(conversation, call_id), session.workflow_key)
            made = made or StartRecord.attempting(session.workflow_key)
        except Exception as exc:  # noqa: BLE001 - a start that could not be recorded ahead is not made
            _log_ledger_error("the start could not be recorded ahead; nothing is started", conversation, call_id, exc)
            return {"status": "failed", "reason": NOT_RECORDED, "note": NOT_RECORDED_NOTE}
        else:
            return None
    _close(state, session)
    return _replayed(made, conversation, call_id)


def _replayed(record: StartRecord, conversation: str, call_id: str) -> dict[str, Any]:
    """What the model is told when the call it approved again has a record: the start's result, or that it is unknown."""
    logger.warning(
        "Form-fill: this approved start has a record already; nothing is started",
        record=record.status,
        conversation=ledger_digest(conversation),
        call=ledger_digest(call_id),
    )
    if record.status == STARTED:
        return dict(record.result or {"status": "started", "process_id": record.process_id})
    return {"status": "unknown", "reason": OUTCOME_UNKNOWN, "note": OUTCOME_UNKNOWN_NOTE}


async def _forget(ledger: StartLedger, conversation: str, call_id: str) -> None:
    """Remove the attempt of a call that never left the agent; a failure leaves it (a replay then says: unknown)."""
    try:
        await ledger.delete(conversation, call_id)
    except Exception as exc:  # noqa: BLE001 - nothing was sent: a leftover attempt only refuses a replay
        _log_ledger_error("the attempt that was never sent could not be removed", conversation, call_id, exc)


async def _record_started(ledger: StartLedger, conversation: str, call_id: str, record: StartRecord) -> None:
    """Record the start core answered, shielded: a cancellation of the turn now does not stop the record.

    The cancellation goes on at once (the record may wait for a busy worker thread); the record is written after it.
    """

    async def put() -> None:
        try:
            await ledger.put(conversation, call_id, record)
        except Exception as exc:  # noqa: BLE001 - core started the process: its result goes back whatever the record did
            _log_ledger_error(
                "the started workflow could not be recorded; a replay of this start will be refused as unknown",
                conversation,
                call_id,
                exc,
            )

    update = asyncio.ensure_future(put())
    _RECORDING.add(update)
    update.add_done_callback(_RECORDING.discard)
    await asyncio.shield(update)


def _log_ledger_error(what: str, conversation: str, call_id: str, error: Exception) -> None:
    """Log a ledger failure by the ids' hashes, the error's type and, for an OS error, its errno and reason."""
    logger.error(
        f"Form-fill: {what}",
        conversation=ledger_digest(conversation),
        call=ledger_digest(call_id),
        error=type(error).__name__,
        errno=getattr(error, "errno", None),
        reason=getattr(error, "strerror", None),  # the OS's words for it (no path: the filename is not logged)
    )


def _started(result: Any, workflow: str) -> dict[str, Any]:
    """What the model is told of a start core answered: it started, whatever the answer looks like."""
    try:
        return {"status": "started", "process_id": str(ProcessIdSchema.model_validate(result).id)}
    except ValidationError:  # core answered, so it started; what it answered goes back as it came
        logger.error("Form-fill: create_workflow answered without a process id", workflow=workflow)
        return {"status": "started", "answer": str(result)}


def _rejected(page: WorkflowFormPage, errors: Sequence[FormFieldError], ignored: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "rejected",
        "page": page.page,
        "errors": [{"field": ".".join(str(part) for part in error.loc), "message": error.msg} for error in errors],
        "note": "Fix what is named from what the person said, or ask them.",
    }
    return {**result, "ignored": list(ignored)} if ignored else result


def _options(options: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"value": option.value, "label": option.label} for option in options]


__all__ = ["CANNOT_APPROVE", "COMPLETE_NOTE", "MAX_FOUND", "CallTool", "FormFillSkill"]
