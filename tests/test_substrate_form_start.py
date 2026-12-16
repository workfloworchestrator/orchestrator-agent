"""The start of a workflow in substrate mode, with the real form-fill skill in a real agent run, over gRPC.

Everything around the model is real: a pydantic-ai ``Agent`` with the ``FormFillCapability`` (its handoff, its page
tools and its start), ``WFOAgentExecutor`` with the file backend, inside the ``SettledExecutor`` and
``SubstrateRequestHandler``, over a ``KAgentTaskStore`` on the fake controller (``tests.test_substrate_agent.serve``).
The model is a script (open the form, then start it), and core is a fake that counts the processes it started.

The start ledger (``FileStartLedger`` on the same volume) is what keeps an approval replayed after a failed boundary
from starting a workflow twice: the boundary's rollback takes the memory back to the pause, but not the ledger.
"""

# ruff: noqa: F811 - the tests take the fixtures imported from tests.test_substrate_agent (serve) as parameters

from __future__ import annotations

import json
import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import grpc
import pytest
from a2a.types import a2a_pb2
from google.protobuf import json_format
from orchestrator.core.schemas.mcp_tools import WorkflowFormPage
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.ui import StateDeps
from structlog.testing import capture_logs

from orchestrator_agent.adapters.a2a.adapter import NO_PERSON_TOKEN_MESSAGE
from orchestrator_agent.adapters.a2a.kagent import HITL_EXTENSION_URI
from orchestrator_agent.form_fill import FormFillCapability, FormFillSkill
from orchestrator_agent.form_fill.ledger import ledger_digest
from orchestrator_agent.form_fill.start import REJECTED, pending_start
from orchestrator_agent.persistence import load_messages
from orchestrator_agent.state import SearchState
from orchestrator_agent.substrate.start_ledger import FileStartLedger
from orchestrator_agent.tool_names import START_WORKFLOW_FORM_TOOL, START_WORKFLOW_TOOL
from tests.substrate_fakes import ended, fake_controller, within
from tests.test_substrate_agent import (  # noqa: F401 - data_dir, identity and serve are fixtures
    ACTIVATES_HITL,
    AUTHORIZED,
    COMPLETED,
    FAILED,
    INPUT_REQUIRED,
    PERSISTENCE_FAILED,
    Served,
    _wrapped_no_person_token,
    data_dir,
    identity,
    serve,
    staged_files,
    state_file,
)

WORKFLOW = "create_port"
HITL = AUTHORIZED + ACTIVATES_HITL


# --- core and the model ------------------------------------------------------------------------------------------


@dataclass
class FakeCore:
    """Core's form tools for a form that is complete at once; every ``create_workflow`` it received.

    ``refuse_start`` is raised by ``create_workflow`` instead of starting anything.
    """

    created: list[dict[str, Any]] = field(default_factory=list)
    refuse_start: Exception | None = None

    async def direct_call_tool(self, name: str, args: dict[str, Any], **_: Any) -> Any:
        match name:
            case "list_workflows":
                return [
                    {
                        "name": WORKFLOW,
                        "description": "Create a port",
                        "target": "CREATE",
                        "workflow_id": "0a6c2b8e-8d9c-4b16-9c5e-1e8a2c6d3f01",
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ]
            case "get_workflow_form":
                return WorkflowFormPage(page=0, complete=True, status="complete").model_dump(mode="json", by_alias=True)
            case "create_workflow" if self.refuse_start is not None:
                raise self.refuse_start
            case "create_workflow":
                self.created.append(args)
                return {"id": str(uuid4())}  # each process its own id: a second start is told apart from the first
        raise AssertionError(f"unexpected core tool {name}")


@dataclass
class ScriptedModel:
    """Opens the form, then starts it; once the start answered, says so. Notes each start result it was given.

    With ``again`` it opens a form once more after each start, so the turn ends waiting on another start.
    """

    again: bool = False
    told: list[Any] = field(default_factory=list)

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        answered = (
            [part for part in last.parts if isinstance(part, ToolReturnPart)] if isinstance(last, ModelRequest) else []
        )
        match answered:
            case [ToolReturnPart(tool_name=name, content=content)] if name == START_WORKFLOW_TOOL:
                self.told.append(content)
                if self.again:
                    return ModelResponse(parts=[ToolCallPart(START_WORKFLOW_FORM_TOOL, {"workflow_key": WORKFLOW})])
                return ModelResponse(parts=[TextPart(f"The start answered: {content}")])
            case [ToolReturnPart(tool_name=name)] if name == START_WORKFLOW_FORM_TOOL:
                return ModelResponse(parts=[ToolCallPart(START_WORKFLOW_TOOL, {})])
        return ModelResponse(parts=[ToolCallPart(START_WORKFLOW_FORM_TOOL, {"workflow_key": WORKFLOW})])


def form_agent(core: FakeCore, model: ScriptedModel, skill: FormFillSkill | None = None) -> Any:
    """The agent as ``build_agent`` makes it for the form: the skill as a capability, core reached through it."""
    capability = FormFillCapability(skill or FormFillSkill(), cast(Any, core))

    async def streamed(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        """The scripted response as a streaming model sends it; a call's id is the framework's to make up."""
        for index, part in enumerate(model(messages, info).parts):
            match part:
                case TextPart(content=text):
                    yield text
                case ToolCallPart(tool_name=name, args=args):
                    yield {index: DeltaToolCall(name=name, json_args=json.dumps(args or {}))}

    return Agent(
        FunctionModel(model, stream_function=streamed),
        deps_type=StateDeps[SearchState],
        output_type=[str, DeferredToolRequests],
        capabilities=[capability],
    )


def waiting_call(response: a2a_pb2.SendMessageResponse) -> str:
    """The id of the tool call an ``input-required`` pause asks the person to approve."""
    request = json_format.MessageToDict(response.task.status.message.metadata)[HITL_EXTENSION_URI]
    [tool] = request["tools"]
    assert tool["name"] == START_WORKFLOW_TOOL
    return str(tool["id"])


def approving(call_id: str) -> dict[str, Any]:
    """The person's approval of the call, as kagent's HITL extension carries it."""
    return {HITL_EXTENSION_URI: {"type": "tool_approval_response", "approvals": [{"id": call_id, "approved": True}]}}


async def paused(served: Served) -> tuple[a2a_pb2.SendMessageResponse, str]:
    """The first turn: the form is opened and complete, and the run stops on the start for the person's approval."""
    response = await within(served.send("start create_port", HITL, context_id="chat-1"))
    assert response.task.status.state == INPUT_REQUIRED
    return response, waiting_call(response)


# --- a start refused for lack of the person's token fails the task -------------------------------------------------


async def test_a_start_refused_without_a_persons_token_fails_the_task_and_rolls_back(serve: Callable[..., Any]) -> None:
    """The executor turns the refusal into its clear failure, from inside the approved start as from anywhere else."""
    core, model = FakeCore(), ScriptedModel()

    async with serve(form_agent(core, model)) as served:
        pause, call_id = await paused(served)
        at_the_pause = state_file(served.data_dir, "chat-1").read_bytes()
        core.refuse_start = _wrapped_no_person_token()
        refused = await within(
            served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id))
        )

    assert (refused.task.id, refused.task.status.state) == (pause.task.id, FAILED)
    assert refused.task.status.message.parts[0].text == NO_PERSON_TOKEN_MESSAGE
    assert core.created == [] and model.told == []  # nothing started, and the model was never told of a start
    # The turn is rolled back: the memory is the pause's, still waiting for the decision.
    assert "rollback" in served.faults.steps()
    assert [step for step in served.faults.steps() if step == "commit"] == ["commit"]  # the pause's commit only
    assert state_file(served.data_dir, "chat-1").read_bytes() == at_the_pause
    assert staged_files(served.data_dir) == []


# --- the effect ledger: a replayed approval after a failed boundary does not start twice ----------------------------


def ledgered(data_dir: Path) -> FormFillSkill:
    """The skill as ``build_agent_executor`` makes it: its starts recorded on the volume."""
    return FormFillSkill(ledger=FileStartLedger(data_dir))


def recording(
    serve: Callable[..., Any], core: FakeCore, model: ScriptedModel, data_dir: Path, controller: Any = None
) -> Any:
    """The runtime as ``build_agent_executor`` makes it: one ledger, the skill's and the executor's."""
    skill = ledgered(data_dir)
    return serve(form_agent(core, model, skill), None, controller, start_ledger=skill.ledger)


def recorded(data_dir: Path, call_id: str) -> Path:
    """The ledger's file of the start ``call_id`` made in the conversation ``chat-1``."""
    return data_dir / "orchestrator-agent" / "started" / ledger_digest("chat-1") / f"{ledger_digest(call_id)}.json"


def the_boundary(boundary: a2a_pb2.TaskState, approved: str) -> Callable[[Any], bool]:
    """The approved turn's boundary save: completed, or a pause for a start other than the one approved."""

    def matches(request: Any) -> bool:
        status = request.task.status
        if status.state != boundary:
            return False
        if boundary != INPUT_REQUIRED:
            return True
        tools = json_format.MessageToDict(status.message.metadata).get(HITL_EXTENSION_URI, {}).get("tools", [])
        return [tool["id"] for tool in tools] not in ([], [approved])

    return matches


async def approve(served: Served, task_id: str, call_id: str) -> a2a_pb2.SendMessageResponse:
    return await within(served.send("", HITL, context_id="chat-1", task_id=task_id, carries=approving(call_id)))


@pytest.mark.parametrize(
    "restarted", [pytest.param(False, id="same-runtime"), pytest.param(True, id="after-a-restart")]
)
@pytest.mark.parametrize(
    "boundary",
    [pytest.param(COMPLETED, id="completed-boundary"), pytest.param(INPUT_REQUIRED, id="input-required-boundary")],
)
async def test_an_approval_replayed_after_a_failed_boundary_does_not_start_twice(
    serve: Callable[..., Any], data_dir: Path, boundary: a2a_pb2.TaskState, restarted: bool
) -> None:
    core, model = FakeCore(), ScriptedModel(again=boundary == INPUT_REQUIRED)

    async with fake_controller() as controller, AsyncExitStack() as runtime:
        served = await runtime.enter_async_context(recording(serve, core, model, data_dir, controller))
        pause, call_id = await paused(served)
        at_the_pause = state_file(data_dir, "chat-1").read_bytes()
        served.fake.fail_when("UpdateTask", grpc.StatusCode.ABORTED, the_boundary(boundary, call_id))

        failed = await ended(
            served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id))
        )
        await within(served.faults.rolled_back.wait())
        after_the_failure = state_file(data_dir, "chat-1").read_bytes(), staged_files(data_dir)
        started_once = list(core.created)
        if restarted:  # a new process: a new runtime, agent, skill and ledger, on the same volume and controller
            await runtime.aclose()
            served = await runtime.enter_async_context(recording(serve, core, model, data_dir, controller))

        shown_again = await within(served.send("well?", HITL, context_id="chat-1", task_id=pause.task.id))
        replayed = await approve(served, pause.task.id, waiting_call(shown_again))

    # The approved turn started the process, then its boundary failed: the memory went back to the pause.
    assert isinstance(failed.exception(), grpc.aio.AioRpcError)
    assert cast(grpc.aio.AioRpcError, failed.exception()).details() == PERSISTENCE_FAILED
    assert len(started_once) == 1
    assert after_the_failure == (at_the_pause, [])
    # The ledger kept the start: it is not part of the memory, so no rollback took it back.
    assert recorded(data_dir, call_id).exists()
    # The same start is shown again: the same tool call, from the memory of the pause.
    assert shown_again.task.status.state == INPUT_REQUIRED and waiting_call(shown_again) == call_id
    # Approving it again starts nothing: the model is told what it was told the first time.
    assert core.created == started_once
    assert len(model.told) == 2 and model.told[1] == model.told[0]
    assert model.told[0]["status"] == "started"
    if boundary == COMPLETED:
        assert replayed.task.status.state == COMPLETED
    else:  # the turn went on to the next start, which waits for its own approval
        assert replayed.task.status.state == INPUT_REQUIRED and waiting_call(replayed) != call_id


async def test_without_a_ledger_a_replayed_approval_starts_a_second_process(serve: Callable[..., Any]) -> None:
    """What the ledger closes (and standalone mode, which has none, keeps): the same call approved again starts again."""
    core, model = FakeCore(), ScriptedModel()

    async with serve(form_agent(core, model)) as served:
        pause, call_id = await paused(served)
        served.fake.fail_when("UpdateTask", grpc.StatusCode.ABORTED, the_boundary(COMPLETED, call_id))
        await ended(served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id)))
        await within(served.faults.rolled_back.wait())
        shown_again = await within(served.send("well?", HITL, context_id="chat-1", task_id=pause.task.id))
        await approve(served, pause.task.id, waiting_call(shown_again))

    assert waiting_call(shown_again) == call_id
    assert len(core.created) == 2 and model.told[0] != model.told[1]
    assert not (served.data_dir / "orchestrator-agent" / "started").exists()


async def test_an_approved_start_runs_once_is_recorded_and_each_turn_settles_once(
    serve: Callable[..., Any], data_dir: Path
) -> None:
    core, model = FakeCore(), ScriptedModel()

    async with recording(serve, core, model, data_dir) as served:
        pause, call_id = await paused(served)
        done = await approve(served, pause.task.id, call_id)
        calls = served.fake.calls

    assert done.task.status.state == COMPLETED
    assert len(core.created) == 1 and len(model.told) == 1
    record = json.loads(recorded(data_dir, call_id).read_bytes())
    assert record["result"] == model.told[0] and record["process_id"] == model.told[0]["process_id"]
    assert state_file(data_dir, "chat-1").exists() and staged_files(data_dir) == []
    assert [call[:2] for call in calls if call[0] == "SettleTask"] == [("SettleTask", pause.task.id)] * 2


async def test_a_ledger_that_cannot_be_read_fails_the_replay_without_calling_core(
    serve: Callable[..., Any], data_dir: Path
) -> None:
    core, model = FakeCore(), ScriptedModel()

    async with recording(serve, core, model, data_dir) as served:
        pause, call_id = await paused(served)
        at_the_pause = state_file(data_dir, "chat-1").read_bytes()
        served.fake.fail_when("UpdateTask", grpc.StatusCode.ABORTED, the_boundary(COMPLETED, call_id))
        await ended(served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id)))
        await within(served.faults.rolled_back.wait())
        recorded(data_dir, call_id).write_bytes(b"{not a record")
        with capture_logs() as logs:  # the failure as logged, not rendered (a traceback through the run is long)
            refused = await approve(served, pause.task.id, call_id)

    assert refused.task.status.state == FAILED
    assert [entry["event"] for entry in logs if entry["log_level"] == "error"] == ["A2A execute: Task failed"]
    assert len(core.created) == 1 and len(model.told) == 1  # no second start, and the model was not run on
    assert state_file(data_dir, "chat-1").read_bytes() == at_the_pause  # still waiting for the decision


# --- any failure of the approving turn after the start: the approval comes back ------------------------------------


@dataclass
class FailingAfterTheStart(ScriptedModel):
    """The model provider fails once it was given the start's result: the turn fails after core started the process."""

    fail_once: bool = True

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        told = (
            [part for part in last.parts if isinstance(part, ToolReturnPart)] if isinstance(last, ModelRequest) else []
        )
        if self.fail_once and [part.tool_name for part in told] == [START_WORKFLOW_TOOL]:
            self.fail_once = False
            self.told.append(told[0].content)
            raise RuntimeError("the model provider failed after the start")
        return super().__call__(messages, info)


@pytest.mark.parametrize(
    ("ledger", "processes"),
    [
        pytest.param(True, 1, id="substrate-with-the-ledger-starts-once"),
        pytest.param(False, 2, id="without-a-ledger-the-approval-shown-again-starts-again"),
    ],
)
async def test_a_turn_that_fails_after_its_start_shows_the_approval_again(
    serve: Callable[..., Any], data_dir: Path, ledger: bool, processes: int
) -> None:
    """Not only a failed boundary: any failure of the approving turn after the start rolls the memory back."""
    core, model = FakeCore(), FailingAfterTheStart()
    runtime = recording(serve, core, model, data_dir) if ledger else serve(form_agent(core, model))

    with capture_logs():  # the failed run is logged with its traceback: captured, not rendered
        async with runtime as served:
            pause, call_id = await paused(served)
            failed = await approve(served, pause.task.id, call_id)
            shown_again = await within(served.send("well?", HITL, context_id="chat-1"))
            again = await approve(served, shown_again.task.id, waiting_call(shown_again))

    assert failed.task.status.state == FAILED
    assert waiting_call(shown_again) == call_id  # the memory went back to the pause
    assert again.task.status.state == COMPLETED
    assert len(core.created) == processes
    assert (model.told[1] == model.told[0]) is ledger  # with the ledger, the model is told the first start


# --- a rejection of a start that was already made tells the truth -------------------------------------------------


def deciding(call_id: str, reason: str) -> dict[str, Any]:
    """The person's rejection of the call, with or without a reason, as kagent's HITL extension carries it."""
    approval = {"id": call_id, "approved": False, "rejection_reason": reason}
    return {HITL_EXTENSION_URI: {"type": "tool_approval_response", "approvals": [approval]}}


def committed_state(data_dir: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(state_file(data_dir, "chat-1").read_bytes())
    return document["state"]


@pytest.mark.parametrize("reason", [pytest.param("", id="rejected"), pytest.param("make it 1G", id="with-a-reason")])
@pytest.mark.parametrize(
    ("before", "told"),
    [
        pytest.param("started", "had already been made: the orchestrator started process", id="after-a-recorded-start"),
        pytest.param("unknown", "whether the orchestrator started the workflow is unknown", id="after-an-attempt"),
    ],
)
async def test_a_rejection_of_a_start_made_already_says_so(
    serve: Callable[..., Any], data_dir: Path, before: str, told: str, reason: str
) -> None:
    core, model = FakeCore(), ScriptedModel()

    with capture_logs():
        async with recording(serve, core, model, data_dir) as served:
            pause, call_id = await paused(served)
            if before == "unknown":  # core's answer never arrives: the attempt stays
                core.refuse_start = RuntimeError("the connection to core was reset")
            served.fake.fail_when("UpdateTask", grpc.StatusCode.ABORTED, the_boundary(COMPLETED, call_id))
            await ended(served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id)))
            await within(served.faults.rolled_back.wait())
            core.refuse_start = None
            rejected = await within(
                served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=deciding(call_id, reason))
            )

    record = json.loads(recorded(data_dir, call_id).read_bytes())
    denial = model.told[-1]
    assert rejected.task.status.state == COMPLETED
    assert told in denial and "nothing was started" not in denial
    assert (reason in denial) if reason else ("wrote" not in denial)  # the person's own words still reach the model
    if before == "started":
        assert record["process_id"] in denial  # the process the person has to know about
    assert len(core.created) == (1 if before == "started" else 0)  # the rejection called core for nothing
    # The form is closed and nothing waits: no second start can come from it.
    after = committed_state(data_dir)
    assert after["form_fill"] is None
    assert pending_start(load_messages(after["message_history"]) or []) is None


@pytest.mark.parametrize("ledger", [pytest.param(True, id="with-a-ledger"), pytest.param(False, id="standalone")])
async def test_a_rejection_with_no_record_is_told_as_before(
    serve: Callable[..., Any], data_dir: Path, ledger: bool
) -> None:
    core, model = FakeCore(), ScriptedModel()
    runtime = recording(serve, core, model, data_dir) if ledger else serve(form_agent(core, model))

    async with runtime as served:
        pause, call_id = await paused(served)
        await within(served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=deciding(call_id, "")))

    assert model.told == [REJECTED] and core.created == []


async def test_without_a_ledger_a_rejection_after_a_rolled_back_start_still_says_nothing_was_started(
    serve: Callable[..., Any],
) -> None:
    """Standalone has no ledger (pinned): its rejection text cannot know about a start a rolled-back turn made."""
    core, model = FakeCore(), ScriptedModel()

    with capture_logs():
        async with serve(form_agent(core, model)) as served:
            pause, call_id = await paused(served)
            served.fake.fail_when("UpdateTask", grpc.StatusCode.ABORTED, the_boundary(COMPLETED, call_id))
            await ended(served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id)))
            await within(served.faults.rolled_back.wait())
            await within(
                served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=deciding(call_id, ""))
            )

    assert len(core.created) == 1 and model.told[-1] == REJECTED
