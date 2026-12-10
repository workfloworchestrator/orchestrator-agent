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

"""The conversations' memory as files on the Actor's durable ``/data`` volume (substrate mode).

kagent checkpoints and forks the volume, so memory kept there comes back with a restored Session. Each conversation is
one file, ``<root>/orchestrator-agent/conversations/<sha256 of the conversation key>.json``, holding the state as
the Postgres snapshot holds it (``persistence.snapshot_data``), so older shapes load through ``read_state``. The hash is
the whole name: whatever the key holds (a slash, a NUL, ten thousand characters), it can neither leave the folder nor
share a file with another key.

A turn is saved in two steps, so a checkpoint never sees half a turn: ``save_turn`` writes the state to a staged file
beside the target (``<hash>.staged-<run id>``, synced), and ``commit`` renames it over the target (atomic on one
filesystem). Nothing reads a staged file: one left behind by a crash between the two steps is ignored, and removed
by the next save of that conversation. A Session has one active turn, so there is nothing to merge.

A file that cannot be read (truncated, empty, not a state any more) is moved aside as ``<name>.corrupt-<n>``, never
overwritten and never deleted; the conversation starts empty and an error names the conversation's hash and the reason.
The file operations block, so they run off the event loop.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import structlog
from pydantic import ValidationError

from orchestrator_agent.offload import off_loop
from orchestrator_agent.persistence import StatePersistence, StoredThread, snapshot_data
from orchestrator_agent.state import SearchState

__all__ = ["AGENT_TYPE", "FileStateBackend", "FileStatePersistence"]

logger = structlog.get_logger(__name__)

# The route that wrote the state, as a thread the A2A adapter saved (the only route of substrate mode).
AGENT_TYPE = "a2a"
_STAGED = ".staged-"
_PRIVATE_DIRECTORY = 0o700
_PRIVATE_FILE = 0o600


def conversation_digest(conversation: str) -> str:
    """The file name stem of a conversation: the sha256 of its UTF-8 key (a lone surrogate is encoded, not refused)."""
    return hashlib.sha256(conversation.encode("utf-8", errors="surrogatepass")).hexdigest()


class _UnreadableError(Exception):
    """A state file that does not hold a state."""


def _read_document(raw: bytes) -> dict[str, Any]:
    """The file's JSON object, with a state in it; raises ``_UnreadableError`` (reason only, no content) otherwise."""
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError) as error:  # not JSON, not UTF-8, or nested past what the parser takes
        raise _UnreadableError(f"not valid JSON ({type(error).__name__})") from error
    match document:
        case {"state": dict(), "sequence": int(sequence), "agent_type": str(), "updated_at": str()} if (
            type(sequence) is int and sequence >= 0  # a bool is an int to the match, and not a count
        ):
            return document
        case _:
            raise _UnreadableError("not the shape of a stored state")


def _validated(data: dict[str, Any]) -> SearchState:
    """The stored state as the model reads it today.

    Tolerant as ``persistence.read_state`` is: the search cache (``query``) is let go when it is what no longer reads.
    A state that still fails raises with the names of the fields and the kinds of error, never what the fields held
    (a pydantic error message embeds the input).
    """
    try:
        return SearchState.model_validate(data)
    except ValidationError:
        pass
    try:
        return SearchState.model_validate({key: value for key, value in data.items() if key != "query"})
    except ValidationError as error:
        problems = sorted(
            {f"{(entry['loc'] or ('state',))[0]}: {entry['type']}" for entry in error.errors(include_input=False)}
        )
        raise _UnreadableError(f"the state no longer validates ({'; '.join(problems)})") from None


def _updated_at(document: dict[str, Any]) -> datetime:
    try:
        parsed = datetime.fromisoformat(document["updated_at"])
    except ValueError as error:
        raise _UnreadableError("updated_at is not a timestamp") from error
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _make_private(directory: Path) -> None:
    """Create the directory for the runtime alone (it holds conversations); one that exists is left as it is."""
    try:
        directory.mkdir(mode=_PRIVATE_DIRECTORY)
    except FileExistsError:
        return
    directory.chmod(_PRIVATE_DIRECTORY)  # the umask may have taken bits off; the mode is the one asked for


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _quarantine(target: Path) -> Path:
    """Move the file aside as ``<name>.corrupt-<n>``, the first ``n`` that overwrites nothing; where it went."""
    destination = next(
        candidate
        for n in itertools.count(1)
        if not (candidate := target.with_name(f"{target.name}.corrupt-{n}")).exists()
    )
    target.rename(destination)
    return destination


class FileStatePersistence:
    """One conversation's state in a file under ``root``; one turn (``run_id``) of it."""

    def __init__(self, root: Path, conversation: str, run_id: UUID) -> None:
        self.conversation = conversation
        self.run_id = run_id
        self._digest = conversation_digest(conversation)
        self._folder = root / "orchestrator-agent" / "conversations"
        self._target = self._folder / f"{self._digest}.json"
        self._staged = self._folder / f"{self._digest}{_STAGED}{run_id.hex}"
        self._sequence = 0
        self._has_staged = False

    async def load_thread(self) -> StoredThread | None:
        """The conversation's committed state; None when there is none, or when its file was unreadable (moved aside)."""
        thread = await off_loop(self._read)
        if thread is not None:
            self._sequence = thread[1] + 1
        return thread[0] if thread is not None else None

    async def save_turn(self, state: SearchState, base: StoredThread | None) -> SearchState:
        """Stage the turn's state, next to the target and synced; visible to no one until ``commit``."""
        document = await off_loop(snapshot_data, state, self._sequence) | {
            "agent_type": AGENT_TYPE,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        await off_loop(self._stage, document)
        self._has_staged = True
        return state

    async def commit(self) -> None:
        """Make the staged turn the conversation's state; nothing staged (or already committed): nothing to do."""
        if self._has_staged:
            await off_loop(self._publish)
            self._has_staged = False

    async def rollback(self) -> None:
        """Remove the staged turn; nothing staged: nothing to do."""
        await off_loop(self._discard)
        self._has_staged = False

    def _read(self) -> tuple[StoredThread, int] | None:
        try:
            raw = self._target.read_bytes()
        except FileNotFoundError:
            return None
        try:
            return self._thread(raw)
        except _UnreadableError as error:
            moved_to = _quarantine(self._target)
            logger.error(
                "A stored conversation could not be read; it is moved aside and the conversation starts empty",
                conversation=self._digest,
                reason=str(error),
                moved_to=moved_to.name,
            )
            return None

    def _thread(self, raw: bytes) -> tuple[StoredThread, int]:
        document = _read_document(raw)
        state = _validated(document["state"])
        thread = StoredThread(
            thread_id=self.conversation,
            agent_type=document["agent_type"],
            updated_at=_updated_at(document),
            state=state,
        )
        return thread, document["sequence"]

    def _stale(self) -> list[Path]:
        """The staged files of this conversation that an earlier, crashed turn left behind."""
        return list(self._folder.glob(f"{self._digest}{_STAGED}*"))

    def _stage(self, document: dict[str, Any]) -> None:
        _make_private(self._folder.parent)
        _make_private(self._folder)
        for leftover in self._stale():  # one active turn per session: whatever is staged is a crash's leftover
            leftover.unlink(missing_ok=True)
        descriptor = os.open(self._staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _PRIVATE_FILE)
        with os.fdopen(descriptor, "wb") as staged:
            staged.write(json.dumps(document).encode("utf-8"))
            staged.flush()
            os.fsync(staged.fileno())

    def _publish(self) -> None:
        os.replace(self._staged, self._target)
        _fsync_directory(self._folder)

    def _discard(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._staged.unlink()


class FileStateBackend:
    """The conversations' memory as files under ``root`` (``SUBSTRATE_DATA_DIR``); it keeps no run records."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def open(self, conversation: str, run_id: UUID) -> StatePersistence:
        return FileStatePersistence(self.root, conversation, run_id)

    @property
    def run_session(self) -> None:
        return None
