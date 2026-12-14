"""The start ledger on the volume (``FileStartLedger``) and the form-fill start that uses it.

What the start does with a ledger: it records the start core answered under the conversation and the tool call, and
the same call approved again gets the recorded result back without a second start. What the ledger is on disk:
hashed names, private modes whatever the umask, atomic writes, nothing but hashes in the logs.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import json
import stat
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from orchestrator_agent.form_fill import build_form_fill_skill
from orchestrator_agent.form_fill.ledger import (
    StartLedgerError,
    StartRecord,
    bind_conversation,
    ledger_digest,
)
from orchestrator_agent.form_fill.skill import FormFillSkill
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.state import FormFillSession, FormPhase, SearchState
from orchestrator_agent.substrate.start_ledger import FileStartLedger
from orchestrator_agent.tool_names import CREATE_WORKFLOW_TOOL
from tests.substrate_fakes import within

PAGES = [{"customer_id": "c-1"}]


class Core:
    """Core's ``create_workflow``: a new process each time; what it was asked to start."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    async def __call__(self, name: str, args: dict[str, Any]) -> Any:
        assert name == CREATE_WORKFLOW_TOOL
        self.created.append(args)
        return {"id": str(uuid4())}


def confirming() -> SearchState:
    session = FormFillSession(workflow_key="create_port", status=FormPhase.CONFIRMING, page_inputs=list(PAGES))
    return SearchState(hitl=True, form_fill=session)


async def start(skill: FormFillSkill, core: Core, conversation: str | None, call_id: str | None) -> dict[str, Any]:
    """The approved start of a complete form, in ``conversation``, by the tool call ``call_id``."""
    with bind_conversation(conversation):
        return await within(skill.start(confirming(), core, approved=True, call_id=call_id))


def record(result: dict[str, Any] | None = None) -> StartRecord:
    told = result or {"status": "started", "process_id": str(uuid4())}
    return StartRecord(process_id=told.get("process_id"), result=told, recorded_at=datetime.now(UTC))


def files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


# --- what the start does with the ledger ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "then", "processes"),
    [
        pytest.param(("chat-1", "call-1"), ("chat-1", "call-1"), 1, id="the-same-call-again-starts-nothing"),
        pytest.param(("chat-1", "call-1"), ("chat-1", "call-2"), 2, id="another-call-in-the-conversation-starts"),
        pytest.param(("chat-1", "call-1"), ("chat-2", "call-1"), 2, id="the-same-call-id-in-another-conversation"),
    ],
)
async def test_a_start_is_made_once_per_conversation_and_tool_call(
    tmp_path: Path, first: tuple[str, str], then: tuple[str, str], processes: int
) -> None:
    skill, core = FormFillSkill(ledger=FileStartLedger(tmp_path)), Core()

    told_first = await start(skill, core, *first)
    told_then = await start(skill, core, *then)

    assert len(core.created) == processes
    assert (told_then == told_first) is (processes == 1)
    assert told_first["status"] == told_then["status"] == "started"


async def test_the_record_survives_a_restart(tmp_path: Path) -> None:
    core = Core()
    told = await start(FormFillSkill(ledger=FileStartLedger(tmp_path)), core, "chat-1", "call-1")

    # A new process: a new skill and ledger, on the same volume.
    again = await start(FormFillSkill(ledger=FileStartLedger(tmp_path)), core, "chat-1", "call-1")

    assert again == told and len(core.created) == 1


async def test_a_replay_closes_the_form_as_the_start_did(tmp_path: Path) -> None:
    skill, core = FormFillSkill(ledger=FileStartLedger(tmp_path)), Core()
    await start(skill, core, "chat-1", "call-1")
    state = confirming()

    with bind_conversation("chat-1"):
        await within(skill.start(state, core, approved=True, call_id="call-1"))

    assert state.form_fill is None and len(core.created) == 1


class BrokenLedger:
    """A ledger whose reads or writes fail."""

    def __init__(self, *, read: bool = True, write: bool = True) -> None:
        self.read, self.write = read, write
        self.records: dict[tuple[str, str], StartRecord] = {}

    async def get(self, conversation: str, call_id: str) -> StartRecord | None:
        if not self.read:
            raise StartLedgerError("the start record cannot be read: nothing is started")
        return self.records.get((conversation, call_id))

    async def put(self, conversation: str, call_id: str, made: StartRecord) -> None:
        if not self.write:
            raise OSError("the volume is full")
        self.records[(conversation, call_id)] = made


async def test_a_ledger_that_cannot_tell_fails_the_start_and_core_is_not_called() -> None:
    core, state = Core(), confirming()

    with bind_conversation("chat-1"), pytest.raises(StartLedgerError):
        await within(FormFillSkill(ledger=BrokenLedger(read=False)).start(state, core, approved=True, call_id="c-1"))

    assert core.created == []
    assert state.form_fill is not None and state.form_fill.status == FormPhase.CONFIRMING


async def test_a_record_that_fails_after_the_start_still_returns_the_start_and_says_so_loudly() -> None:
    core, state = Core(), confirming()

    with capture_logs() as logs, bind_conversation("chat-1"):
        told = await within(
            FormFillSkill(ledger=BrokenLedger(write=False)).start(state, core, approved=True, call_id="call-1")
        )

    assert told["status"] == "started" and len(core.created) == 1 and state.form_fill is None
    [error] = [entry for entry in logs if entry["log_level"] == "error"]
    assert "twice" in error["event"] and error["error"] == "OSError"
    assert (error["conversation"], error["call"]) == (ledger_digest("chat-1"), ledger_digest("call-1"))


@pytest.mark.parametrize(
    ("conversation", "call_id"),
    [
        pytest.param(None, "call-1", id="outside-a-turn"),
        pytest.param("chat-1", None, id="without-a-tool-call"),
        pytest.param("", "call-1", id="a-blank-conversation"),
    ],
)
async def test_a_start_the_ledger_could_not_find_again_is_not_made(
    tmp_path: Path, conversation: str | None, call_id: str | None
) -> None:
    core = Core()

    with pytest.raises(StartLedgerError):
        await start(FormFillSkill(ledger=FileStartLedger(tmp_path)), core, conversation, call_id)

    assert core.created == [] and files(tmp_path) == []


# --- standalone mode: no ledger, nothing written, nothing changed ---------------------------------------------------


async def test_without_a_ledger_nothing_is_written_and_every_approval_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_settings, "SUBSTRATE_DATA_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    skill, core = build_form_fill_skill(), Core()

    first = await start(skill, core, "chat-1", "call-1")
    second = await start(skill, core, "chat-1", "call-1")
    without_either = await within(skill.start(confirming(), core, approved=True))

    assert skill.ledger is None
    assert len(core.created) == 3 and first != second and without_either["status"] == "started"
    assert list(tmp_path.iterdir()) == []


# --- the ledger on disk ----------------------------------------------------------------------------------------------


@pytest.fixture
def umask() -> Iterator[None]:
    """Restores the process's umask after a test that changes it."""
    previous = os.umask(0o022)
    os.umask(previous)
    yield
    os.umask(previous)


@pytest.mark.parametrize("mask", [pytest.param(0o000, id="umask-0"), pytest.param(0o277, id="umask-277")])
@pytest.mark.usefixtures("umask")
async def test_the_record_is_private_whatever_the_umask(tmp_path: Path, mask: int) -> None:
    os.umask(mask)

    await within(FileStartLedger(tmp_path).put("chat-1", "call-1", record()))

    started = tmp_path / "orchestrator-agent" / "started"
    folders = [tmp_path / "orchestrator-agent", started, started / ledger_digest("chat-1")]
    assert [stat.S_IMODE(folder.stat().st_mode) for folder in folders] == [0o700] * 3
    [written] = files(tmp_path)
    assert stat.S_IMODE(written.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "hostile",
    [
        pytest.param("../../x", id="a-path"),
        pytest.param("a\x00b", id="a-nul"),
        pytest.param("x" * 10_000, id="ten-thousand-characters"),
        pytest.param("café-\U0001f600-\udc80", id="unicode-and-a-lone-surrogate"),
    ],
)
async def test_hostile_ids_are_hashed_into_the_folder(tmp_path: Path, hostile: str) -> None:
    ledger = FileStartLedger(tmp_path)
    made = record()

    await within(ledger.put(hostile, hostile, made))

    [written] = files(tmp_path)
    started = tmp_path / "orchestrator-agent" / "started"
    assert written == started / ledger_digest(hostile) / f"{ledger_digest(hostile)}.json"
    assert await within(ledger.get(hostile, hostile)) == made
    assert await within(ledger.get(hostile, "other")) is None


async def test_the_record_holds_the_result_and_nothing_else(tmp_path: Path) -> None:
    told = {"status": "started", "process_id": "7c1f0e5a-2b3d-4c6e-8f90-a1b2c3d4e5f6"}

    await within(FileStartLedger(tmp_path).put("chat-1", "call-1", record(told)))

    [written] = files(tmp_path)
    document = json.loads(written.read_bytes())
    assert set(document) == {"process_id", "result", "recorded_at"}
    assert (document["process_id"], document["result"]) == (told["process_id"], told)


async def test_a_leftover_temporary_file_is_never_read(tmp_path: Path) -> None:
    ledger = FileStartLedger(tmp_path)
    folder = tmp_path / "orchestrator-agent" / "started" / ledger_digest("chat-1")
    folder.mkdir(parents=True)
    (folder / f"{ledger_digest('call-1')}.json.tmp-crashed").write_bytes(b"{half a rec")

    nothing = await within(ledger.get("chat-1", "call-1"))
    made = record()
    await within(ledger.put("chat-1", "call-1", made))

    assert nothing is None
    assert await within(ledger.get("chat-1", "call-1")) == made


async def test_a_reader_never_sees_a_record_being_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The record is written and synced beside the target, then renamed over it: never written in place."""
    target = tmp_path / "orchestrator-agent" / "started" / ledger_digest("chat-1") / f"{ledger_digest('call-1')}.json"
    seen_at_sync: list[bool] = []
    real_fsync = os.fsync

    def observed_fsync(descriptor: int) -> None:
        seen_at_sync.append(target.exists())
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", observed_fsync)

    await within(FileStartLedger(tmp_path).put("chat-1", "call-1", record()))

    assert seen_at_sync[0] is False  # the record's own sync: the target did not exist yet
    assert seen_at_sync[-1] is True  # the folder's sync, after the rename
    assert files(tmp_path) == [target]


async def test_a_write_that_fails_leaves_no_record_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_replace(source: Any, target: Any) -> None:
        raise OSError("the rename failed")

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="the rename failed"):
        await within(FileStartLedger(tmp_path).put("chat-1", "call-1", record()))

    assert files(tmp_path) == []


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param("garbage", id="not-a-record"),
        pytest.param("truncated", id="truncated"),
        pytest.param("a-folder", id="a-folder-in-its-place"),
    ],
)
async def test_a_record_that_cannot_be_read_is_an_error_not_a_start_never_made(tmp_path: Path, damage: str) -> None:
    ledger = FileStartLedger(tmp_path)
    await within(ledger.put("chat-1", "call-1", record()))
    [written] = files(tmp_path)
    match damage:
        case "garbage":
            written.write_bytes(b"\xff\xfe not json")
        case "truncated":
            written.write_bytes(written.read_bytes()[:20])
        case "a-folder":
            written.unlink()
            written.mkdir()

    with pytest.raises(StartLedgerError) as raised:
        await within(ledger.get("chat-1", "call-1"))

    assert "chat-1" not in str(raised.value) and ledger_digest("call-1") in str(raised.value)


async def test_the_logs_name_the_hashes_never_the_ids_or_the_record(tmp_path: Path) -> None:
    skill, core = FormFillSkill(ledger=FileStartLedger(tmp_path)), Core()

    with capture_logs() as logs:
        told = await start(skill, core, "chat-secret", "call-secret")
        await start(skill, core, "chat-secret", "call-secret")

    shown = json.dumps(logs, default=str)
    assert logs and "chat-secret" not in shown and "call-secret" not in shown
    assert told["process_id"] not in shown
    assert ledger_digest("chat-secret") in shown and ledger_digest("call-secret") in shown
