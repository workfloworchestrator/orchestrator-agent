"""The start of a workflow in substrate mode, with the real form-fill skill in a real agent run, over gRPC.

Everything around the model is real: a pydantic-ai ``Agent`` with the ``FormFillCapability`` (its handoff, its page
tools and its start), ``WFOAgentExecutor`` with the file backend, inside the ``SettledExecutor`` and
``SubstrateRequestHandler``, over a ``KAgentTaskStore`` on the fake controller (``tests.test_substrate_agent.serve``).
The model is a script (open the form, then start it), and core is a fake that counts the processes it started.
"""

# ruff: noqa: F811 - the tests take the fixtures imported from tests.test_substrate_agent (serve) as parameters

from __future__ import annotations

import json
import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, cast

from a2a.types import a2a_pb2
from google.protobuf import json_format
from orchestrator.core.schemas.mcp_tools import WorkflowFormPage
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.ui import StateDeps

from orchestrator_agent.adapters.a2a.adapter import NO_PERSON_TOKEN_MESSAGE
from orchestrator_agent.adapters.a2a.kagent import HITL_EXTENSION_URI
from orchestrator_agent.form_fill import FormFillCapability, FormFillSkill
from orchestrator_agent.state import SearchState
from orchestrator_agent.tool_names import START_WORKFLOW_FORM_TOOL, START_WORKFLOW_TOOL
from tests.test_substrate_agent import (  # noqa: F401 - data_dir, identity and serve are fixtures
    ACTIVATES_HITL,
    AUTHORIZED,
    FAILED,
    INPUT_REQUIRED,
    Served,
    _wrapped_no_person_token,
    data_dir,
    identity,
    serve,
    staged_files,
    state_file,
)

WORKFLOW = "create_port"
PROCESS_ID = "7c1f0e5a-2b3d-4c6e-8f90-a1b2c3d4e5f6"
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
                return {"id": PROCESS_ID}
        raise AssertionError(f"unexpected core tool {name}")


@dataclass
class ScriptedModel:
    """Opens the form, then starts it; once the start answered, says so. Notes each start result it was given."""

    told: list[Any] = field(default_factory=list)

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        answered = (
            [part for part in last.parts if isinstance(part, ToolReturnPart)] if isinstance(last, ModelRequest) else []
        )
        match answered:
            case [ToolReturnPart(tool_name=name, content=content)] if name == START_WORKFLOW_TOOL:
                self.told.append(content)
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
    response = await served.send("start create_port", HITL, context_id="chat-1")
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
        refused = await served.send("", HITL, context_id="chat-1", task_id=pause.task.id, carries=approving(call_id))

    assert (refused.task.id, refused.task.status.state) == (pause.task.id, FAILED)
    assert refused.task.status.message.parts[0].text == NO_PERSON_TOKEN_MESSAGE
    assert core.created == [] and model.told == []  # nothing started, and the model was never told of a start
    # The turn is rolled back: the memory is the pause's, still waiting for the decision.
    assert "rollback" in served.faults.steps()
    assert [step for step in served.faults.steps() if step == "commit"] == ["commit"]  # the pause's commit only
    assert state_file(served.data_dir, "chat-1").read_bytes() == at_the_pause
    assert staged_files(served.data_dir) == []
