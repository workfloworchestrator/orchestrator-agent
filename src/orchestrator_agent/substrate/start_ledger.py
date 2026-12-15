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

"""The workflows the agent starts, as files on the durable ``/data`` volume (substrate mode's start ledger).

A turn whose kagent task does not settle keeps no memory (``task_store``'s ``ON_UNSETTLED`` rollback), also when it
already started a workflow in core: the memory is back at "waiting for approval", and the start is shown again. This
ledger is what keeps that second approval from starting a second process (``form_fill.ledger``). Its record is written
ahead, before ``create_workflow`` is called (``attempting``, only where the call has no record), and replaced once core
answered with a process (``started``); it is removed only when the call never left the agent. It is not part of the
turn's memory, so no rollback touches it.

One file per start: ``<root>/orchestrator-agent/started/<sha256 of the conversation>/<sha256 of the tool call
id>.json``, holding the ``StartRecord`` (its status, the workflow, the process id and the result the model was told,
when). The hashes are the whole names, so an id can neither leave the folder nor share a file with another.
Directories are ``0700`` and files ``0600``, set explicitly whatever the umask; each folder on the way is synced into
its parent on every write. A file is written to a temporary file beside it and synced; an ``attempting`` record is then
linked to its name (a hard link never replaces a file, so ``/data`` must allow hard links), a ``started`` one renamed
over it; then the directory is synced. A reader sees the whole record or none; a temporary file a crash left behind is
never read.
Nothing is logged but the hashes. The files of started workflows are never removed: a restored or forked volume brings
back the ledger together with the memory it belongs to. The file operations block, so they run off the event loop.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import structlog
from pydantic import ValidationError

from orchestrator_agent.form_fill.ledger import (
    ATTEMPTING,
    StartLedgerError,
    StartRecord,
    StartRecordExistsError,
    ledger_digest,
)
from orchestrator_agent.offload import off_loop
from orchestrator_agent.substrate.files import PRIVATE_FILE, fsync_directory, make_private

__all__ = ["FileStartLedger"]

logger = structlog.get_logger(__name__)

_TEMPORARY = ".tmp-"


class FileStartLedger:
    """The starts recorded under ``root`` (``SUBSTRATE_DATA_DIR``), one file each."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._agent_folder = root / "orchestrator-agent"
        self._folder = self._agent_folder / "started"

    async def get(self, conversation: str, call_id: str) -> StartRecord | None:
        """The start this call made in this conversation; None when none is recorded.

        Raises ``StartLedgerError`` when the record cannot be read or is not one: whether the start was made is then
        unknown, and it must not be made again blindly.
        """
        return await off_loop(self._read, ledger_digest(conversation), ledger_digest(call_id))

    async def put(self, conversation: str, call_id: str, record: StartRecord) -> None:
        """Record the start, durably: once this returns, the record survives a crash and a restore of the volume."""
        await off_loop(self._write, ledger_digest(conversation), ledger_digest(call_id), record)

    async def delete(self, conversation: str, call_id: str) -> None:
        """Remove the call's record, durably; none: nothing to do."""
        await off_loop(self._delete, ledger_digest(conversation), ledger_digest(call_id))

    def _target(self, conversation: str, call: str) -> Path:
        return self._folder / conversation / f"{call}.json"

    def _read(self, conversation: str, call: str) -> StartRecord | None:
        try:
            raw = self._target(conversation, call).read_bytes()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise StartLedgerError(
                f"the start record {conversation}/{call} cannot be read ({type(error).__name__}): nothing is started"
            ) from error
        try:
            return StartRecord.model_validate_json(raw)
        except ValidationError:  # the error would quote the content: only its name goes on
            raise StartLedgerError(
                f"the start record {conversation}/{call} is not a record: nothing is started"
            ) from None

    def _write(self, conversation: str, call: str, record: StartRecord) -> None:
        target = self._target(conversation, call)
        for folder in (self._agent_folder, self._folder, target.parent):
            make_private(folder)
            # A folder is an entry of its parent, synced as a file's rename is: each time, since a sync that failed
            # or was cut short when the folder was made is not known to have happened.
            fsync_directory(folder.parent)
        temporary = target.with_name(f"{target.name}{_TEMPORARY}{uuid4().hex}")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE)
            with os.fdopen(descriptor, "wb") as written:
                os.fchmod(written.fileno(), PRIVATE_FILE)  # the umask may have taken bits off
                written.write(record.model_dump_json().encode("utf-8"))
                written.flush()
                os.fsync(written.fileno())
            if record.status == ATTEMPTING:  # only where the call has no record: a link never replaces a file
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    raise StartRecordExistsError(f"the start record {conversation}/{call} exists already") from None
                temporary.unlink()
            else:
                os.replace(temporary, target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        # From here the record is in place. A failure to sync the folder (or a cancellation of the turn while this
        # runs) makes the start report "not recorded, nothing started" for an attempt that is on disk: a replay of the
        # call then says "outcome unknown", which is false but safe.
        fsync_directory(target.parent)
        logger.info("A start is recorded", record=record.status, conversation=conversation, call=call)

    def _delete(self, conversation: str, call: str) -> None:
        target = self._target(conversation, call)
        try:
            target.unlink()
        except FileNotFoundError:
            return
        fsync_directory(target.parent)
        logger.info("A start's record is removed: the call never left the agent", conversation=conversation, call=call)
