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

"""The starts a conversation made, kept apart from its memory: a replayed approval does not start a workflow twice.

The start of a workflow is the one write the agent makes to core. Where a turn's memory can be discarded after the
turn ran (substrate mode discards it when kagent's task does not settle), the memory may go back to "waiting for the
person's approval" after core already started the process; approving the start shown again would then start a second
one. A *start ledger* records each start the moment core answered it, under the conversation and the tool call that
made it, independent of the memory; the start finds the record when the same call is approved again, and gives the
model the same result without calling core.

This module is the neutral part: the record, the protocol a ledger implements, and the conversation the running turn
belongs to (``bind_conversation``, bound by ``turn.run_turn``). The skill takes no ledger by default (standalone
mode); substrate mode gives it one on its durable volume (``substrate.start_ledger.FileStartLedger``).
"""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


class StartRecord(BaseModel):
    """A start core answered: what a replay needs, and nothing else (no token, no value the result does not hold)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    process_id: str | None  # the process core started; None when its answer had no process id
    result: dict[str, Any]  # exactly what the start returned to the model
    recorded_at: datetime


class StartLedger(Protocol):
    """Where the starts are recorded, under the conversation and the tool call that made each."""

    async def get(self, conversation: str, call_id: str) -> StartRecord | None:
        """The start this call made in this conversation; None when it made none. Raises when it cannot tell."""
        ...

    async def put(self, conversation: str, call_id: str, record: StartRecord) -> None:
        """Record the start this call made, durably, before the start returns."""
        ...


class StartLedgerError(Exception):
    """The ledger cannot tell whether a start was made already: the start is not made, and the turn fails."""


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
    "StartLedger",
    "StartLedgerError",
    "StartRecord",
    "bind_conversation",
    "bound_conversation",
    "ledger_digest",
]
