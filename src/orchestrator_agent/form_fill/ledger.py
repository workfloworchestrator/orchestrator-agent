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

"""The starts a conversation made, kept apart from its memory: a replayed approval never calls core again.

The start of a workflow is the one write the agent makes to core. Where a turn's memory can be discarded after the
turn ran (substrate mode discards it when kagent's task does not settle), the memory may go back to "waiting for the
person's approval" after core already started the process; approving the start shown again would then start a second
one. A *start ledger* keeps, under the conversation and the tool call, a record written ahead of the start and apart
from the memory:

- before ``create_workflow`` is called, an ``attempting`` record (the start is not made without it);
- once core answered with a process, a ``started`` record with the result the model was told;
- once the call is known never to have left the agent (no person's token), no record (the same call may start again).

Any other failure leaves ``attempting``: core's refusal, a timeout, a dropped connection and an error after core
created the process all arrive as the same kinds of error, so whether core started the process cannot be told from
it. The same call approved again finds the record: ``started`` gives the model the same result, ``attempting`` says
the outcome is unknown and the person must check core. Neither calls core. A new request is a new tool call, which
the ledger does not stop: the failed start that kept its attempt told the model the start may have reached core and
the person must check it first. A rejection of a call with a record says the start was made, or may have been
(``form_fill.start``).

This module is the neutral part: the record, the protocol a ledger implements, and the conversation the running turn
belongs to (``bind_conversation``, bound by ``turn.run_turn``). The skill takes no ledger by default (standalone
mode); substrate mode gives it one on its durable volume (``substrate.start_ledger.FileStartLedger``).
"""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, model_validator

ATTEMPTING: Final = "attempting"
STARTED: Final = "started"


class StartRecord(BaseModel):
    """A start being made or made: what a replay needs, and nothing else (no token, no value the result does not hold)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["attempting", "started"]
    workflow_key: str  # the workflow the call starts: a replay of another workflow under this call is an error
    process_id: str | None = None  # the process core started; None while attempting, or when core's answer had none
    result: dict[str, Any] | None = None  # exactly what the start returned to the model, once started
    recorded_at: datetime

    @model_validator(mode="after")
    def _consistent(self) -> StartRecord:
        """An ``attempting`` record has no process or result; a ``started`` one has its result. Else: unreadable."""
        if self.status == ATTEMPTING and (self.process_id is not None or self.result is not None):
            raise ValueError("an attempting record holds no process and no result")
        if self.status == STARTED and self.result is None:
            raise ValueError("a started record holds the result the model was told")
        return self

    @classmethod
    def attempting(cls, workflow_key: str) -> StartRecord:
        return cls(status=ATTEMPTING, workflow_key=workflow_key, recorded_at=datetime.now(UTC))

    @classmethod
    def started(cls, workflow_key: str, result: dict[str, Any]) -> StartRecord:
        process = result.get("process_id")
        return cls(
            status=STARTED,
            workflow_key=workflow_key,
            process_id=str(process) if process is not None else None,
            result=result,
            recorded_at=datetime.now(UTC),
        )


class StartLedger(Protocol):
    """Where the starts are recorded, under the conversation and the tool call that made each."""

    async def get(self, conversation: str, call_id: str) -> StartRecord | None:
        """The start this call made in this conversation; None when it made none. Raises when it cannot tell."""
        ...

    async def put(self, conversation: str, call_id: str, record: StartRecord) -> None:
        """Record the start this call is making or made, durably, before the start goes on.

        An ``attempting`` record is written only where there is none: with one there already, this raises
        ``StartRecordExistsError`` (another turn on the same volume is making, or made, the start).
        """
        ...

    async def delete(self, conversation: str, call_id: str) -> None:
        """Forget the call's record, durably: the call never left the agent. No record: nothing to do."""
        ...


class StartLedgerError(Exception):
    """The ledger cannot tell whether a start was made already: the start is not made, and the turn fails."""


class StartRecordExistsError(StartLedgerError):
    """An ``attempting`` record was to be written where the call has a record already: that record decides."""


def checked(record: StartRecord | None, workflow_key: str) -> StartRecord | None:
    """The record, when it is one of this workflow; a record of another workflow under the same call is an error."""
    if record is not None and record.workflow_key != workflow_key:
        raise StartLedgerError("the start record of this tool call names another workflow: nothing is started")
    return record


def ledger_digest(value: str) -> str:
    """The SHA-256 of an id (a lone surrogate is encoded, not refused): what a ledger names and logs, never the id."""
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


_conversation: contextvars.ContextVar[str | None] = contextvars.ContextVar("wfo_conversation", default=None)


@contextmanager
def bind_conversation(conversation: str | None) -> Generator[None, None, None]:
    """The conversation the code in the block (and the tasks it starts) runs a turn of; ``None`` for none."""
    reset = _conversation.set(conversation)
    try:
        yield
    finally:
        _conversation.reset(reset)


def bound_conversation() -> str | None:
    """The conversation bound by :func:`bind_conversation`; None outside a turn."""
    return _conversation.get()


__all__ = [
    "ATTEMPTING",
    "STARTED",
    "StartLedger",
    "StartLedgerError",
    "StartRecord",
    "StartRecordExistsError",
    "bind_conversation",
    "bound_conversation",
    "checked",
    "ledger_digest",
]
