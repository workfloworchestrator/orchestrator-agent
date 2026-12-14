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

"""The workflows the agent started, as files on the durable ``/data`` volume (substrate mode's start ledger).

A turn whose kagent task does not settle keeps no memory (``task_store``'s ``ON_UNSETTLED`` rollback), also when it
already started a workflow in core: the memory is back at "waiting for approval", and the start is shown again. This
ledger is what keeps that second approval from starting a second process (``form_fill.ledger``). It is written the
moment core answered the start, before the start returns, and it is not part of the turn's memory: no rollback touches
it.

One file per started workflow: ``<root>/orchestrator-agent/started/<sha256 of the conversation>/<sha256 of the tool
call id>.json``, holding the ``StartRecord`` (the process id, the result the model was told, when). The hashes are the
whole names, so an id can neither leave the folder nor share a file with another. Directories are ``0700`` and files
``0600``, set explicitly whatever the umask. A file is written to a temporary file beside it, synced, renamed over the
target and the directory synced, so a reader sees the whole record or none; a temporary file a crash left behind is
never read. Nothing is logged but the hashes. The files are never removed: a restored or forked volume brings back the
ledger together with the memory it belongs to. The file operations block, so they run off the event loop.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import structlog
from pydantic import ValidationError

from orchestrator_agent.form_fill.ledger import StartLedgerError, StartRecord, ledger_digest
from orchestrator_agent.offload import off_loop
from orchestrator_agent.substrate.state_store import _fsync_directory, _make_private

__all__ = ["FileStartLedger"]

logger = structlog.get_logger(__name__)

_PRIVATE_FILE = 0o600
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
        _make_private(self._agent_folder)
        _make_private(self._folder)
        _make_private(target.parent)
        temporary = target.with_name(f"{target.name}{_TEMPORARY}{uuid4().hex}")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _PRIVATE_FILE)
            with os.fdopen(descriptor, "wb") as written:
                os.fchmod(written.fileno(), _PRIVATE_FILE)  # the umask may have taken bits off
                written.write(record.model_dump_json().encode("utf-8"))
                written.flush()
                os.fsync(written.fileno())
            os.replace(temporary, target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        _fsync_directory(target.parent)
        logger.info("A started workflow is recorded", conversation=conversation, call=call)
