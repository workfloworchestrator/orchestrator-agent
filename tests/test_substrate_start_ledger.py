"""The start ledger on the volume (``FileStartLedger``) and the form-fill start that uses it.

What the start does with a ledger: before ``create_workflow`` it records an ``attempting`` record under the
conversation and the tool call; core's answer makes it ``started`` (a process) or removes it (core started nothing),
and an answer that never came leaves it. The same call approved again gets the recorded result back, or is told the
outcome is unknown, and core is not called. What the ledger is on disk: hashed names, private modes whatever the
umask, atomic writes, new folders synced into their parents, nothing but hashes in the logs.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
import errno
import json
import socket
import stat
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from orchestrator.core.schemas.mcp_tools import WorkflowFormPage
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ModelRetry, ToolDenied
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.ui import StateDeps
from pydantic_forms.core import FormFieldError
from structlog.testing import capture_logs

from orchestrator_agent import offload
from orchestrator_agent.form_fill import FormFillCapability, build_form_fill_skill
from orchestrator_agent.form_fill.ledger import (
    StartLedgerError,
    StartRecord,
    StartRecordExistsError,
    bind_conversation,
    ledger_digest,
)
from orchestrator_agent.form_fill.skill import (
    NOT_RECORDED,
    NOT_RECORDED_NOTE,
    OUTCOME_UNKNOWN,
    OUTCOME_UNKNOWN_AFTER_FAILURE,
    FormFillSkill,
)
from orchestrator_agent.form_fill.start import REJECTED, truthful
from orchestrator_agent.mcp_client import (
    NoPersonTokenError,
    bind_outbound_token,
    build_core_toolset,
    forbid_service_token_for_runs,
    is_no_person_token,
)
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.state import ApprovalStop, FormFillSession, FormPhase, SearchState
from orchestrator_agent.substrate import start_ledger as start_ledger_module
from orchestrator_agent.substrate.start_ledger import FileStartLedger
from orchestrator_agent.tool_names import (
    CREATE_WORKFLOW_TOOL,
    GET_WORKFLOW_FORM_TOOL,
    START_WORKFLOW_FORM_TOOL,
    START_WORKFLOW_TOOL,
)
from tests.substrate_fakes import ended, within

PAGES = [{"customer_id": "c-1"}]
WORKFLOW = "create_port"
# The client's read timeout per request on the wire: short, and long enough for a loaded machine to open the session.
READ_TIMEOUT = 2.0
SERVER_START = 10.0  # how long the fake core may take to start serving


class Core:
    """Core's ``create_workflow``: a new process each time, or ``fail`` raised; and its form tool, for a refusal.

    ``seen_attempt`` notes, for each ``create_workflow``, whether its record was ``attempting`` on disk right then.
    """

    def __init__(self, fail: Callable[[], BaseException] | None = None, root: Path | None = None) -> None:
        self.fail = fail
        self.root = root
        self.created: list[dict[str, Any]] = []
        self.calls: list[str] = []
        self.seen_attempt: list[bool] = []

    async def __call__(self, name: str, args: dict[str, Any]) -> Any:
        self.calls.append(name)
        if name == GET_WORKFLOW_FORM_TOOL:  # the start's verdict on its pages after a refusal: no page rejected
            return WorkflowFormPage(page=0, complete=True, status="complete").model_dump(mode="json", by_alias=True)
        assert name == CREATE_WORKFLOW_TOOL
        if self.root is not None:
            self.seen_attempt.append(on_disk(self.root, "chat-1", "call-1") == "attempting")
        if self.fail is not None:
            raise self.fail()
        self.created.append(args)
        return {"id": str(uuid4())}


def confirming(workflow: str = WORKFLOW) -> SearchState:
    session = FormFillSession(workflow_key=workflow, status=FormPhase.CONFIRMING, page_inputs=list(PAGES))
    return SearchState(hitl=True, form_fill=session)


async def start(
    skill: FormFillSkill, core: Any, conversation: str | None, call_id: str | None, workflow: str = WORKFLOW
) -> dict[str, Any]:
    """The approved start of a complete form, in ``conversation``, by the tool call ``call_id``."""
    with bind_conversation(conversation):
        return await within(skill.start(confirming(workflow), core, approved=True, call_id=call_id))


def record(result: dict[str, Any] | None = None) -> StartRecord:
    return StartRecord.started(WORKFLOW, result or {"status": "started", "process_id": str(uuid4())})


def files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def record_file(root: Path, conversation: str, call_id: str) -> Path:
    started = root / "orchestrator-agent" / "started"
    return started / ledger_digest(conversation) / f"{ledger_digest(call_id)}.json"


def on_disk(root: Path, conversation: str, call_id: str) -> str | None:
    """The status of the call's record on disk; None without one."""
    target = record_file(root, conversation, call_id)
    return str(json.loads(target.read_bytes())["status"]) if target.exists() else None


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


async def test_the_attempt_is_on_disk_before_core_is_called_and_becomes_the_start(tmp_path: Path) -> None:
    core = Core(root=tmp_path)

    told = await start(FormFillSkill(ledger=FileStartLedger(tmp_path)), core, "chat-1", "call-1")

    assert core.seen_attempt == [True]  # the attempt was durable when core received the start
    document = json.loads(record_file(tmp_path, "chat-1", "call-1").read_bytes())
    assert (document["status"], document["workflow_key"], document["result"]) == ("started", WORKFLOW, told)
    assert document["process_id"] == told["process_id"]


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


def _refused_by_core() -> BaseException:
    return ModelRetry("Workflow create_port cannot be started: core refused it")


def _no_persons_token() -> BaseException:
    return NoPersonTokenError("no person's token reached the agent; Core is not called as the service")


async def test_a_start_that_never_left_the_agent_forgets_its_attempt_and_may_start_again(tmp_path: Path) -> None:
    ledger = FileStartLedger(tmp_path)

    outcome = await ended(_start_in(FormFillSkill(ledger=ledger), Core(fail=_no_persons_token)))
    attempt_after = on_disk(tmp_path, "chat-1", "call-1")
    retried = await start(FormFillSkill(ledger=ledger), Core(), "chat-1", "call-1")

    assert outcome.exception() is not None  # the run fails, as every call without the person does
    assert attempt_after is None  # the attempt is gone: nothing was sent, so nothing was started
    assert retried["status"] == "started"  # the same call, approved again, starts
    assert on_disk(tmp_path, "chat-1", "call-1") == "started"


def _connection_reset() -> BaseException:
    return ConnectionResetError("the connection to core was reset")


def _timed_out() -> BaseException:
    return TimeoutError("core did not answer in time")


def _client_failure() -> BaseException:
    return RuntimeError("Client failed: the stream ended")


@pytest.mark.parametrize(
    "fail",
    [
        pytest.param(_refused_by_core, id="core-refused-the-start"),
        pytest.param(_connection_reset, id="connection-reset"),
        pytest.param(_timed_out, id="timeout"),
        pytest.param(_client_failure, id="no-answer-from-core"),
    ],
)
async def test_any_failure_of_a_call_that_was_sent_leaves_the_attempt_and_a_replay_starts_nothing(
    tmp_path: Path, fail: Callable[[], BaseException]
) -> None:
    ledger, core = FileStartLedger(tmp_path), Core()

    first = await start(FormFillSkill(ledger=ledger), Core(fail=fail), "chat-1", "call-1")
    replayed = await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1")

    assert first["status"] == "failed"  # as the start without a ledger says it
    assert first["warning"] == OUTCOME_UNKNOWN_AFTER_FAILURE  # and that it may have reached core all the same
    assert on_disk(tmp_path, "chat-1", "call-1") == "attempting"
    assert replayed["status"] == "unknown" and replayed["reason"] == OUTCOME_UNKNOWN
    assert "check" in replayed["note"]
    assert core.calls == []  # the replay did not call core


async def test_a_page_core_rejects_after_a_refused_start_leaves_the_attempt(tmp_path: Path) -> None:
    """Core's verdict on a page after the refusal may itself come from the process the start created: kept."""
    ledger = FileStartLedger(tmp_path)

    async def rejecting(name: str, args: dict[str, Any]) -> Any:
        if name == CREATE_WORKFLOW_TOOL:
            raise ModelRetry("Workflow create_port cannot be started: the port is in use")
        errors = [FormFieldError(loc=["port"], msg="The port is in use", type="value_error")]
        page = WorkflowFormPage(page=0, complete=False, status="rejected", title="Port", schema={}, errors=errors)
        return page.model_dump(mode="json", by_alias=True)

    state = confirming()
    told = await within(_start_in(FormFillSkill(ledger=ledger), rejecting, state))

    assert told["status"] == "rejected"  # what the start without a ledger tells the model
    assert told["warning"] == OUTCOME_UNKNOWN_AFTER_FAILURE  # and that the start may have reached core all the same
    assert state.form_fill is not None and state.form_fill.status == FormPhase.GATHERING
    assert on_disk(tmp_path, "chat-1", "call-1") == "attempting"


async def _start_in(skill: FormFillSkill, core: Any, state: SearchState | None = None) -> dict[str, Any]:
    with bind_conversation("chat-1"):
        return await skill.start(state or confirming(), core, approved=True, call_id="call-1")


async def test_a_start_cancelled_while_core_answers_leaves_the_attempt(tmp_path: Path) -> None:
    ledger, core = FileStartLedger(tmp_path), Core()
    entered, never = asyncio.Event(), asyncio.Event()

    async def hanging(name: str, args: dict[str, Any]) -> Any:
        entered.set()
        await never.wait()

    turn = asyncio.ensure_future(_start_in(FormFillSkill(ledger=ledger), hanging))
    await within(entered.wait())
    turn.cancel()
    cancelled = await ended(turn)
    replayed = await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1")

    assert cancelled.cancelled()
    assert replayed["status"] == "unknown" and core.calls == []


async def test_a_cancel_right_after_core_answered_still_records_the_start(tmp_path: Path) -> None:
    """The reviewer's probe: core answered, then the turn is cancelled while the record waits for a busy worker."""
    ledger, core = FileStartLedger(tmp_path), Core()
    answered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    busy: list[Awaitable[Any]] = []

    async def answering(name: str, args: dict[str, Any]) -> Any:
        result = await core(name, args)
        # Other turns' heavy work holds every worker thread now, so the record has to wait for one.
        busy.extend(loop.run_in_executor(offload._pool, release.wait) for _ in range(offload.OFFLOAD_THREADS))
        answered.set()
        return result

    turn = asyncio.ensure_future(_start_in(FormFillSkill(ledger=ledger), answering))
    await within(answered.wait())
    await asyncio.sleep(0.05)  # the start is now waiting for a worker thread to write its record
    turn.cancel()
    cancelled = await ended(turn)
    release.set()
    await within(asyncio.gather(*busy))
    await within(_settled(tmp_path))
    replayed = await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1")

    assert cancelled.cancelled()
    assert len(core.created) == 1  # the replay started nothing
    assert replayed["status"] == "started"  # and the start core answered was recorded, cancel or not


async def _settled(root: Path) -> None:
    while on_disk(root, "chat-1", "call-1") != "started":
        await asyncio.sleep(0.01)


class BrokenLedger:
    """A ledger kept in memory whose reads, or writes of a record of one status, fail."""

    def __init__(self, *, read: bool = True, failing: str = "") -> None:
        self.read, self.failing = read, failing
        self.records: dict[tuple[str, str], StartRecord] = {}

    async def get(self, conversation: str, call_id: str) -> StartRecord | None:
        if not self.read:
            raise StartLedgerError("the start record cannot be read: nothing is started")
        return self.records.get((conversation, call_id))

    async def put(self, conversation: str, call_id: str, made: StartRecord) -> None:
        if made.status == self.failing:
            raise OSError("the volume is full")
        self.records[(conversation, call_id)] = made

    async def delete(self, conversation: str, call_id: str) -> None:
        self.records.pop((conversation, call_id), None)


async def test_a_ledger_that_cannot_tell_fails_the_start_and_core_is_not_called() -> None:
    core, state = Core(), confirming()

    with bind_conversation("chat-1"), pytest.raises(StartLedgerError):
        await within(FormFillSkill(ledger=BrokenLedger(read=False)).start(state, core, approved=True, call_id="c-1"))

    assert core.calls == []
    assert state.form_fill is not None and state.form_fill.status == FormPhase.CONFIRMING


async def test_an_attempt_that_cannot_be_recorded_starts_nothing_and_says_so() -> None:
    core, state = Core(), confirming()

    with capture_logs() as logs, bind_conversation("chat-1"):
        told = await within(
            FormFillSkill(ledger=BrokenLedger(failing="attempting")).start(state, core, approved=True, call_id="c-1")
        )

    assert told["status"] == "failed" and told["reason"] == NOT_RECORDED
    assert core.calls == []
    assert state.form_fill is not None and state.form_fill.status == FormPhase.CONFIRMING  # nothing to decide yet
    [error] = [entry for entry in logs if entry["log_level"] == "error"]
    assert "nothing is started" in error["event"] and error["error"] == "OSError"
    assert (error["conversation"], error["call"]) == (ledger_digest("chat-1"), ledger_digest("c-1"))


async def test_a_start_that_cannot_be_recorded_as_started_returns_it_and_a_replay_is_refused() -> None:
    core, ledger = Core(), BrokenLedger(failing="started")

    with capture_logs() as logs:
        told = await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1")
    replayed = await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1")

    assert told["status"] == "started" and len(core.created) == 1  # the process exists: its result goes back
    [error] = [entry for entry in logs if entry["log_level"] == "error"]
    assert "refused as unknown" in error["event"] and error["error"] == "OSError"
    assert (error["conversation"], error["call"]) == (ledger_digest("chat-1"), ledger_digest("call-1"))
    # The attempt is left, so the replay is refused, never started a second time.
    assert replayed["status"] == "unknown" and len(core.created) == 1


async def test_a_record_of_another_workflow_under_the_call_fails_the_start(tmp_path: Path) -> None:
    ledger, core = FileStartLedger(tmp_path), Core()
    await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1", workflow="modify_port")

    with pytest.raises(StartLedgerError, match="another workflow"):
        await start(FormFillSkill(ledger=ledger), core, "chat-1", "call-1", workflow=WORKFLOW)

    assert len(core.created) == 1


WAITING = (ToolCallPart(START_WORKFLOW_TOOL, {}, tool_call_id="call-1"), ApprovalStop(workflow_key=WORKFLOW))


async def test_an_approval_is_left_as_it_is_and_the_ledger_is_not_read() -> None:
    approved = DeferredToolResults(approvals={"call-1": True})

    told = await within(truthful(BrokenLedger(read=False), "chat-1", WAITING, approved, confirming()))

    assert told is approved


async def test_a_denial_of_a_call_recorded_for_another_workflow_fails_the_turn(tmp_path: Path) -> None:
    ledger = FileStartLedger(tmp_path)
    await within(ledger.put("chat-1", "call-1", StartRecord.attempting("modify_port")))
    denied = DeferredToolResults(approvals={"call-1": ToolDenied(REJECTED)})

    with pytest.raises(StartLedgerError, match="another workflow"):
        await within(truthful(ledger, "chat-1", WAITING, denied, confirming()))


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

    assert core.calls == [] and files(tmp_path) == []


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
    assert set(document) == {"status", "workflow_key", "process_id", "result", "recorded_at"}
    assert (document["status"], document["workflow_key"]) == ("started", WORKFLOW)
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


async def test_every_record_write_syncs_each_folder_into_its_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[Path] = []
    monkeypatch.setattr(start_ledger_module, "fsync_directory", synced.append)
    ledger = FileStartLedger(tmp_path)
    agent = tmp_path / "orchestrator-agent"
    conversation = agent / "started" / ledger_digest("chat-1")

    await within(ledger.put("chat-1", "call-1", record()))
    first = list(synced)
    synced.clear()
    await within(ledger.put("chat-1", "call-2", record()))

    # Each folder on the way is synced into its parent every time (a sync cut short when it was made is not known to
    # have happened), and then the record's own entry.
    every_time = [tmp_path, agent, agent / "started", conversation]
    assert first == synced == every_time


async def test_a_record_removed_is_gone_durably_and_removing_none_is_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = FileStartLedger(tmp_path)
    await within(ledger.put("chat-1", "call-1", StartRecord.attempting(WORKFLOW)))
    synced: list[Path] = []
    monkeypatch.setattr(start_ledger_module, "fsync_directory", synced.append)

    await within(ledger.delete("chat-1", "call-1"))
    await within(ledger.delete("chat-1", "call-1"))

    assert await within(ledger.get("chat-1", "call-1")) is None and files(tmp_path) == []
    assert synced == [record_file(tmp_path, "chat-1", "call-1").parent]  # once: the second found nothing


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


# --- the failures as they arrive on the wire: a real MCP server, called as the skill calls core ---------------------


@dataclass
class WireCore:
    """A real MCP server (as core's ``/mcp`` is) whose ``create_workflow`` fails the way ``mode`` says."""

    url: str
    server: uvicorn.Server
    mode: str = ""
    created: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)


@pytest.fixture
def wire_core() -> Iterator[WireCore]:
    port = _free_port()
    app = FastMCP("fake-core", stateless_http=False)
    server = uvicorn.Server(uvicorn.Config(app.streamable_http_app(), host="127.0.0.1", port=port, log_level="error"))
    core = WireCore(f"http://127.0.0.1:{port}/mcp", server)

    @app.tool()
    async def create_workflow(workflow_key: str, json_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        core.calls.append(CREATE_WORKFLOW_TOOL)
        if core.mode == "refused":  # core's own refusal: nothing is created
            raise ValueError("Workflow create_port cannot be started: related subscriptions are not insync")
        process = str(uuid4())
        core.created.append(process)  # the process is stored here (core's commit), whatever follows
        match core.mode:
            case "timeout":
                await asyncio.sleep(READ_TIMEOUT * 10)  # the answer comes long after the client's read timeout
            case "dropped":
                server.should_exit = server.force_exit = True  # the server goes away with the request in flight
                await asyncio.sleep(1.0)
            case (
                "error-after-create"
            ):  # core's engine fails after the commit: a 500, which its tool turns into an error
                raise ValueError("500 Internal Server Error: the engine failed after the process was stored")
        return {"id": process}

    @app.tool()
    async def get_workflow_form(
        workflow_key: str, page_inputs: list[dict[str, Any]] | None = None, verdict: str = "result"
    ) -> dict[str, Any]:
        core.calls.append(GET_WORKFLOW_FORM_TOOL)
        return WorkflowFormPage(page=0, complete=True, status="complete").model_dump(mode="json", by_alias=True)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + SERVER_START
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    if not server.started:
        server.should_exit = True
        pytest.fail(f"the fake core did not start within {SERVER_START} s")
    yield core
    server.should_exit = server.force_exit = True
    thread.join(timeout=5)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _over_the_wire(skill: FormFillSkill, toolset: MCPToolset[Any], told: list[dict[str, Any]]) -> None:
    """The approved start, calling core as the capability does (the toolset's ``direct_call_tool``); into ``told``."""
    async with toolset:
        told.append(await _start_in(skill, toolset.direct_call_tool))


@pytest.mark.parametrize(
    ("mode", "created"),
    [
        # The start's re-read of its pages after the error may time out as well (a loaded machine): the form closes
        # as a failed start all the same.
        pytest.param("timeout", 1, id="the-read-timed-out"),
        # Core is gone for the start's re-read of its pages too: the form closes as a failed start all the same.
        pytest.param("dropped", 1, id="the-connection-closed-mid-request"),
        pytest.param("error-after-create", 1, id="core-500-after-the-create"),
        pytest.param("refused", 0, id="core-refused-and-created-nothing"),
    ],
)
async def test_a_start_that_reached_core_and_failed_on_the_wire_is_never_replayed(
    tmp_path: Path, wire_core: WireCore, mode: str, created: int
) -> None:
    ledger = FileStartLedger(tmp_path)
    wire_core.mode = mode
    toolset: MCPToolset[Any] = MCPToolset(wire_core.url, read_timeout=READ_TIMEOUT)

    told: list[dict[str, Any]] = []
    with capture_logs():
        closed = await ended(_over_the_wire(FormFillSkill(ledger=ledger), toolset, told))
    calls_before_the_replay = list(wire_core.calls)
    replayed = await within(_start_in(FormFillSkill(ledger=ledger), Core()))

    # A failed start, never an error out of the start: a ``ModelRetry`` would be a retry in a real run (the model
    # calls the start again, as a new call), another error a failed run.
    [first] = told
    assert first["status"] == "failed" and first["warning"] == OUTCOME_UNKNOWN_AFTER_FAILURE
    # Only closing the session of a server that went away fails, and not with a retry.
    assert not isinstance(closed.exception(), ModelRetry)
    assert (closed.exception() is None) is (mode != "dropped")
    assert len(wire_core.created) == created
    assert on_disk(tmp_path, "chat-1", "call-1") == "attempting"
    assert replayed["status"] == "unknown" and replayed["reason"] == OUTCOME_UNKNOWN
    assert wire_core.calls == calls_before_the_replay  # the replay sent core nothing


async def test_a_start_refused_before_it_left_the_agent_on_the_wire_forgets_its_attempt(
    tmp_path: Path, wire_core: WireCore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("orchestrator_agent.mcp_client.agent_settings.WFO_CORE_MCP_URL", wire_core.url)
    monkeypatch.setattr("orchestrator_agent.auth.agent_settings.OAUTH2_OUTBOUND_ACTIVE", False)
    forbid_service_token_for_runs()
    ledger, toolset = FileStartLedger(tmp_path), build_core_toolset()

    refused = await ended(_start_in(FormFillSkill(ledger=ledger), toolset.direct_call_tool))
    attempt_after = on_disk(tmp_path, "chat-1", "call-1")
    with bind_outbound_token("token-A"):
        retried = await within(_start_in(FormFillSkill(ledger=ledger), toolset.direct_call_tool))

    assert is_no_person_token(cast(BaseException, refused.exception()))
    assert attempt_after is None  # nothing was sent: the attempt is gone
    assert retried["status"] == "started" and len(wire_core.created) == 1


# --- records that cannot be what they say, and a record that exists already ----------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            b'{"process_id":"p-1","result":{"status":"started"},"recorded_at":"2026-12-13T10:00:00Z"}', id="old-shape"
        ),
        pytest.param(b"", id="empty"),
        pytest.param(b'{"status":"att', id="truncated"),
        pytest.param(
            b'{"status":"done","workflow_key":"create_port","recorded_at":"2026-12-13T10:00:00Z"}', id="unknown-status"
        ),
        pytest.param(
            b'{"status":"started","workflow_key":"create_port","recorded_at":"2026-12-13T10:00:00Z"}',
            id="started-without-a-result",
        ),
        pytest.param(
            b'{"status":"attempting","workflow_key":"create_port","process_id":"p-9","result":{"status":"started"},'
            b'"recorded_at":"2026-12-13T10:00:00Z"}',
            id="attempting-with-a-result",
        ),
    ],
)
async def test_a_record_that_is_not_a_consistent_one_fails_the_start_and_core_is_not_called(
    tmp_path: Path, raw: bytes
) -> None:
    target = record_file(tmp_path, "chat-1", "call-1")
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    core = Core()

    with pytest.raises(StartLedgerError):
        await start(FormFillSkill(ledger=FileStartLedger(tmp_path)), core, "chat-1", "call-1")

    assert core.calls == []


async def test_an_attempt_is_written_only_where_the_call_has_no_record(tmp_path: Path) -> None:
    ledger = FileStartLedger(tmp_path)
    await within(ledger.put("chat-1", "call-1", StartRecord.attempting(WORKFLOW)))

    with pytest.raises(StartRecordExistsError):
        await within(ledger.put("chat-1", "call-1", StartRecord.attempting(WORKFLOW)))
    await within(ledger.put("chat-1", "call-1", record()))  # a started record replaces the attempt

    assert on_disk(tmp_path, "chat-1", "call-1") == "started"
    assert len(files(tmp_path)) == 1  # no temporary file is left by the refused attempt


class RacedLedger(FileStartLedger):
    """A ledger on which another turn writes the call's attempt between this start's read and its own write."""

    async def get(self, conversation: str, call_id: str) -> StartRecord | None:
        found = await super().get(conversation, call_id)
        if found is None and not getattr(self, "raced", False):
            self.raced = True
            await super().put(conversation, call_id, StartRecord.attempting(WORKFLOW))
        return found


async def test_an_attempt_another_turn_wrote_first_decides_and_core_is_not_called(tmp_path: Path) -> None:
    core = Core()

    told = await start(FormFillSkill(ledger=RacedLedger(tmp_path)), core, "chat-1", "call-1")

    assert told["status"] == "unknown" and core.calls == []


async def test_a_denial_cannot_be_given_while_the_calls_record_cannot_be_read() -> None:
    denied = DeferredToolResults(approvals={"call-1": ToolDenied(REJECTED)})

    with pytest.raises(StartLedgerError):
        await within(truthful(BrokenLedger(read=False), "chat-1", WAITING, denied, confirming()))


# --- a page re-read that fails after a failed start: the form closes, and no new approval is asked for -------------


class CommitsThenFails:
    """Core whose ``create_workflow`` commits the process and then errors, and whose page re-read errors too."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.broken = False

    async def direct_call_tool(self, name: str, args: dict[str, Any], **_: Any) -> Any:
        match name:
            case "list_workflows":
                when = "2026-01-01T00:00:00Z"
                return [
                    {
                        "name": WORKFLOW,
                        "description": WORKFLOW,
                        "target": "CREATE",
                        "workflow_id": str(uuid4()),
                        "created_at": when,
                    }
                ]
            case "get_workflow_form" if self.broken:
                raise ModelRetry("Connection closed")  # as the MCP client reports a session that went away
            case "get_workflow_form":
                return WorkflowFormPage(page=0, complete=True, status="complete").model_dump(mode="json", by_alias=True)
            case "create_workflow":
                self.created.append(str(uuid4()))  # core committed the process
                self.broken = True
                raise ModelRetry("500 Internal Server Error")  # and then answered with an error
        raise AssertionError(f"unexpected core tool {name}")


@dataclass
class AsksAgain:
    """A model that opens the form and starts it, and takes up a retry of the start by calling it again.

    Told of the start, it notes the tools it is still offered and answers in words.
    """

    told: list[Any] = field(default_factory=list)
    offered_after: list[str] = field(default_factory=list)

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        parts = last.parts if isinstance(last, ModelRequest) else []
        started = [part for part in parts if isinstance(part, (ToolReturnPart, RetryPromptPart))]
        match started:
            case [ToolReturnPart(tool_name=name, content=content)] if name == START_WORKFLOW_TOOL:
                self.told.append(content)
                self.offered_after = sorted(tool.name for tool in info.function_tools)
                return ModelResponse(parts=[TextPart("The start failed.")])
            case [RetryPromptPart(tool_name=name)] if name == START_WORKFLOW_TOOL:  # the start asked to be retried
                return ModelResponse(parts=[ToolCallPart(START_WORKFLOW_TOOL, {})])
            case [ToolReturnPart(tool_name=name)] if name == START_WORKFLOW_FORM_TOOL:
                return ModelResponse(parts=[ToolCallPart(START_WORKFLOW_TOOL, {})])
        return ModelResponse(parts=[ToolCallPart(START_WORKFLOW_FORM_TOOL, {"workflow_key": WORKFLOW})])


@pytest.mark.parametrize("ledger", [pytest.param(True, id="substrate"), pytest.param(False, id="standalone")])
async def test_a_failed_start_whose_pages_cannot_be_read_again_closes_the_form_and_asks_no_new_approval(
    tmp_path: Path, ledger: bool
) -> None:
    """Standalone cannot refuse a replay of the same approval (it has no ledger), but no new approval is asked for."""
    core, model = CommitsThenFails(), AsksAgain()
    skill = FormFillSkill(ledger=FileStartLedger(tmp_path) if ledger else None)
    agent: Agent[StateDeps[SearchState], str | DeferredToolRequests] = Agent(
        FunctionModel(model),
        deps_type=StateDeps[SearchState],
        output_type=[str, DeferredToolRequests],
        capabilities=[FormFillCapability(skill, cast(Any, core))],
    )
    deps = StateDeps(SearchState(hitl=True))

    with bind_conversation("chat-1"), capture_logs():
        paused = await within(agent.run("start create_port", deps=deps))
        assert isinstance(paused.output, DeferredToolRequests)
        [call] = paused.output.approvals
        approved = DeferredToolResults(approvals={call.tool_call_id: True})
        ended_run = await within(
            agent.run(message_history=paused.all_messages(), deps=deps, deferred_tool_results=approved)
        )

    assert isinstance(ended_run.output, str)  # no new approval was asked for
    assert len(core.created) == 1
    assert deps.state.form_fill is None and START_WORKFLOW_TOOL not in model.offered_after  # nothing to start again
    [told] = model.told
    assert told["status"] == "failed"
    assert (told.get("warning") == OUTCOME_UNKNOWN_AFTER_FAILURE) is ledger  # standalone tells it as before


async def test_a_volume_without_hard_links_starts_nothing_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(source: Any, target: Any) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    core = Core()

    with capture_logs() as logs:
        told = await start(FormFillSkill(ledger=FileStartLedger(tmp_path)), core, "chat-1", "call-1")

    assert (told["status"], told["reason"], told["note"]) == ("failed", NOT_RECORDED, NOT_RECORDED_NOTE)
    assert "hard links" in told["note"] and core.calls == [] and files(tmp_path) == []
    [error] = [entry for entry in logs if entry["log_level"] == "error"]
    assert (error["error"], error["errno"], error["reason"]) == (
        "PermissionError",
        errno.EPERM,
        "Operation not permitted",
    )
    assert "chat-1" not in json.dumps(error) and "call-1" not in json.dumps(error)
