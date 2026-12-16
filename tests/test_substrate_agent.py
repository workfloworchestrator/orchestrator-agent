"""The agent as a substrate runtime's executor: its turns over gRPC, their memory on ``/data``, and who Core sees.

The agent's turn is stubbed as in ``tests/test_concurrent_requests.py`` (a scripted event stream); everything around it is
real: ``WFOAgentExecutor`` with the file backend, inside the ``SettledExecutor`` and ``SubstrateRequestHandler``, over a
``KAgentTaskStore`` on :class:`tests.substrate_fakes.FakeTaskStoreService`, served by a ``SubstrateRuntime`` on
ephemeral local ports. ``tmp_path`` is ``SUBSTRATE_DATA_DIR``.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import grpc
import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueueLegacy
from a2a.types import Message, Part, Role, SendMessageRequest, Task, a2a_pb2, a2a_pb2_grpc
from a2a.utils.errors import InternalError
from fastapi import FastAPI
from google.protobuf import json_format
from orchestrator.core.db import WrappedDatabase
from pydantic_ai import DeferredToolResults
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.run import AgentRunResultEvent

from orchestrator_agent import app as app_module
from orchestrator_agent import mcp_client
from orchestrator_agent.adapters.a2a.adapter import NO_PERSON_TOKEN_MESSAGE, WFOAgentExecutor
from orchestrator_agent.adapters.a2a.kagent import HITL_EXTENSION_URI
from orchestrator_agent.form_fill.ledger import StartLedger
from orchestrator_agent.form_fill.start import pending_start, question
from orchestrator_agent.mcp_client import NoPersonTokenError
from orchestrator_agent.persistence import (
    PostgresStateBackend,
    StatePersistence,
    dump_messages,
    load_messages,
    snapshot_data,
)
from orchestrator_agent.security import AuthMiddleware
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.settle_hook import BEFORE_SETTLE_KEY, ON_UNSETTLED_KEY, PERSISTED_KEY
from orchestrator_agent.state import ApprovalStop, FormFillSession, FormPhase, SearchState
from orchestrator_agent.substrate import lifespan as lifespan_module
from orchestrator_agent.substrate import task_store as task_store_module
from orchestrator_agent.substrate.bootstrap import RuntimeSettings
from orchestrator_agent.substrate.controller import ControllerClient
from orchestrator_agent.substrate.handler import SubstrateRequestHandler
from orchestrator_agent.substrate.identity import person_token
from orchestrator_agent.substrate.runtime import SubstrateRuntime
from orchestrator_agent.substrate.start_ledger import FileStartLedger
from orchestrator_agent.substrate.state_store import FileStateBackend, FileStatePersistence, conversation_digest
from orchestrator_agent.substrate.task_store import FAILED_SAVE_KEY, NATIVE_SETTLED_KEY, KAgentTaskStore
from orchestrator_agent.tool_names import START_WORKFLOW_TOOL
from orchestrator_agent.turn import ConversationLocks, SingleSessionTurns
from tests.conftest import mock_event_stream
from tests.substrate_fakes import EchoExecutor, FakeTaskStoreService, fake_controller, within, yield_to_the_loop

SESSION_ID = str(uuid4())
LOOPBACK = "127.0.0.1"
TOKEN = "person-token-1"
CARD = a2a_pb2.AgentCard(name="wfo-search", description="Searches the orchestrator.", version="1.0.0")
RUNTIME = RuntimeSettings(
    control_plane_url="http://controller:8083", gateway_url="http://gateway:8084", name="wfo", namespace="ns"
)
AUTHORIZED = (("authorization", f"Bearer {TOKEN}"),)
# The gRPC deadline of a call to the runtime: past the tests' own bound (``substrate_fakes.TIMEOUT``), which then fails
# the test first, with its own message.
SEND_DEADLINE = 30.0
# A caller that can show a person the start to approve: it activated kagent's HITL extension on the call.
ACTIVATES_HITL = (("a2a-extensions", HITL_EXTENSION_URI),)
FORM_WORKFLOW, START_CALL, STARTED = "create_port", "call-start-1", "Started create_port."


# --- the stubbed agent turn ----------------------------------------------------------------------------------------


@dataclass
class _Result:
    """What ``turn._stream`` reads of a run's result: its output and its messages (a real history, for memory)."""

    output: str
    messages: list[ModelMessage]

    def all_messages(self) -> list[ModelMessage]:
        return self.messages

    def new_messages(self) -> list[ModelMessage]:
        return self.messages[-2:]


@dataclass
class StubAgent:
    """Answers each question with ``Answer to: <question>``; records what each run got, and can hang, fail or pause.

    With ``pause`` the run stops on ``start_workflow``, as the form-fill skill's run does when a form is complete: the
    form waits in ``confirming`` and the run's history ends with the start call, unanswered, which the executor sends
    as an ``input-required`` pause. A run given the person's decision (``deferred_tool_results``) goes on from that
    call: it answers it, and the form is over. Each call records the form open when it started.
    """

    hang: asyncio.Event | None = None
    error: Exception | None = None
    pause: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)

    @asynccontextmanager
    async def run_stream_events(self, question: str | None, **kwargs: Any) -> AsyncIterator[Any]:
        state = kwargs["deps"].state
        form = state.form_fill
        self.calls.append({"question": question, "form_at_start": form.model_copy() if form else None, **kwargs})
        self.started.set()
        if self.hang is not None:
            await self.hang.wait()
        if self.error is not None:
            raise self.error
        answer, request, response = self._turn(state, question, kwargs.get("deferred_tool_results"))
        history = [*(kwargs.get("message_history") or []), ModelRequest(parts=request), ModelResponse(parts=response)]
        yield mock_event_stream(AgentRunResultEvent(result=_Result(answer, history)))  # type: ignore[arg-type]

    def _turn(
        self, state: SearchState, question: str | None, decided: DeferredToolResults | None
    ) -> tuple[str, list[ModelRequestPart], list[ModelResponsePart]]:
        """The run's answer and the messages it adds: the request it was given, and the model's response."""
        if decided is not None:  # the person decided on the start the run stopped on: the run goes on from that call
            state.form_fill = None
            return STARTED, [ToolReturnPart(START_WORKFLOW_TOOL, STARTED, tool_call_id=START_CALL)], [TextPart(STARTED)]
        if self.pause:  # the form is complete: the run stops on ``start_workflow``, for the person's approval
            state.form_fill = FormFillSession(workflow_key=FORM_WORKFLOW, status=FormPhase.CONFIRMING)
            start = ToolCallPart(START_WORKFLOW_TOOL, {}, tool_call_id=START_CALL)
            return "", [UserPromptPart(question or "")], [start]
        answer = f"Answer to: {question}"
        return answer, [UserPromptPart(question or "")], [TextPart(answer)]


def _wrapped_no_person_token() -> Exception:
    """How the MCP client raises the refusal: FastMCP's RuntimeError with the NoPersonTokenError as its cause."""
    try:
        raise NoPersonTokenError("no person's token reached the agent; Core is not called as the service")
    except NoPersonTokenError as refused:
        wrapped = RuntimeError("Client failed to connect: refused")
        wrapped.__cause__ = refused
        return wrapped


# --- the file backend, observed --------------------------------------------------------------------------------------


@dataclass
class Faults:
    """What the recorded persistence does: log each step, fail a commit, or hold after staging.

    Each step is logged with the number of controller calls made by then, which orders it among them.
    """

    rpc_calls: list[tuple[Any, ...]]
    log: list[tuple[str, int]] = field(default_factory=list)
    fail_commit: bool = False
    hold_after_staging: asyncio.Event | None = None
    staged: asyncio.Event = field(default_factory=asyncio.Event)
    rolled_back: asyncio.Event = field(default_factory=asyncio.Event)

    def record(self, step: str) -> None:
        self.log.append((step, len(self.rpc_calls)))

    def steps(self) -> list[str]:
        return [step for step, _ in self.log]


class RecordedPersistence(FileStatePersistence):
    def __init__(self, root: Path, conversation: str, run_id: UUID, faults: Faults) -> None:
        super().__init__(root, conversation, run_id)
        self.faults = faults

    async def save_turn(self, state: SearchState, base: Any) -> SearchState:
        saved = await super().save_turn(state, base)
        self.faults.record("save_turn")
        self.faults.staged.set()
        if self.faults.hold_after_staging is not None:
            await self.faults.hold_after_staging.wait()
        return saved

    async def commit(self) -> None:
        self.faults.record("commit")
        if self.faults.fail_commit:
            raise OSError("the volume is gone")
        await super().commit()

    async def rollback(self) -> None:
        self.faults.record("rollback")
        await super().rollback()
        self.faults.rolled_back.set()


class RecordedBackend(FileStateBackend):
    def __init__(self, root: Path, faults: Faults) -> None:
        super().__init__(root)
        self.faults = faults

    def open(self, conversation: str, run_id: UUID) -> StatePersistence:
        return RecordedPersistence(self.root, conversation, run_id, self.faults)


def conversations(root: Path) -> Path:
    return root / "orchestrator-agent" / "conversations"


def state_file(root: Path, conversation: str) -> Path:
    return conversations(root) / f"{conversation_digest(conversation)}.json"


def staged_files(root: Path) -> list[Path]:
    folder = conversations(root)
    return sorted(folder.glob("*.staged-*")) if folder.exists() else []


# --- the runtime ---------------------------------------------------------------------------------------------------


@dataclass
class Served:
    """A substrate runtime serving one agent executor, and what the test needs to look at it."""

    fake: FakeTaskStoreService
    store: KAgentTaskStore
    client: a2a_pb2_grpc.A2AServiceStub
    faults: Faults
    data_dir: Path

    async def send(
        self,
        text: str,
        metadata: tuple[tuple[str, str], ...] = AUTHORIZED,
        context_id: str = "",
        task_id: str = "",
        carries: dict[str, Any] | None = None,
    ) -> a2a_pb2.SendMessageResponse:
        """Send ``text`` with the call's ``metadata``; ``carries`` is the message's own metadata (a decision)."""
        message = a2a_pb2.Message(
            message_id=str(uuid4()),
            role=a2a_pb2.ROLE_USER,
            parts=[a2a_pb2.Part(text=text)],
            context_id=context_id,
            task_id=task_id,
        )
        if carries is not None:
            json_format.ParseDict(carries, message.metadata)
        request = a2a_pb2.SendMessageRequest(message=message)
        response: a2a_pb2.SendMessageResponse = await self.client.SendMessage(
            request, metadata=metadata, timeout=SEND_DEADLINE
        )
        return response

    def calls_of(self, task_id: str) -> list[tuple[Any, ...]]:
        return [call for call in self.fake.calls if len(call) > 1 and call[1] == task_id]

    def created_task_ids(self) -> list[str]:
        return [call[1] for call in self.fake.calls if call[0] == "CreateTask"]


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setattr(agent_settings, "SUBSTRATE_DATA_DIR", path)
    return path


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    path = tmp_path / "name"
    path.write_text(f"session-{SESSION_ID}\n")
    return path


def substrate_executor(
    agent: Any, backend: FileStateBackend, start_ledger: StartLedger | None = None
) -> WFOAgentExecutor:
    """The executor as ``build_agent_executor`` makes it (with the skill's ``start_ledger`` when it has one)."""
    return WFOAgentExecutor(
        agent,
        state=backend,
        turns=SingleSessionTurns(),
        commit_before_settle=True,
        token_reader=person_token,
        start_ledger=start_ledger,
    )


@pytest.fixture
def serve(data_dir: Path, identity: Path) -> Callable[..., Any]:
    """Serve ``agent`` as the substrate runtime would; on ``controller`` when given, else on a fresh fake one.

    ``start_ledger`` is the agent's form-fill skill's, which ``build_agent_executor`` gives the executor too.
    """

    @asynccontextmanager
    async def serving(
        agent: Any,
        faults: Faults | None = None,
        controller: tuple[ControllerClient, FakeTaskStoreService] | None = None,
        start_ledger: StartLedger | None = None,
    ) -> AsyncIterator[Served]:
        async with nullcontext(controller) if controller is not None else fake_controller() as (client, fake):
            recorded = faults or Faults(rpc_calls=fake.calls)
            store = KAgentTaskStore(client, identity)
            handler = SubstrateRequestHandler(
                agent_executor=substrate_executor(agent, RecordedBackend(data_dir, recorded), start_ledger),
                task_store=store,
                agent_card=CARD,
                extended_agent_card=CARD,
            )
            try:
                runtime = SubstrateRuntime(handler, RUNTIME, address=f"{LOOPBACK}:0", readiness_port=0)
                async with runtime, grpc.aio.insecure_channel(f"{LOOPBACK}:{runtime.grpc_port}") as channel:
                    yield Served(fake, store, a2a_pb2_grpc.A2AServiceStub(channel), recorded, data_dir)
            finally:
                await handler.aclose()
                await store.idle.aclose()

    return serving


# --- turns over gRPC -------------------------------------------------------------------------------------------------


async def test_a_turn_over_grpc_stores_memory_in_the_data_dir_and_settles(serve: Callable[..., Any]) -> None:
    agent = StubAgent()

    async with serve(agent) as served:
        response = await served.send("how many products?", context_id="chat-1")
        task_id = response.task.id
        await within(served.fake.wait_for_call(lambda call: call[0] == "SettleTask"))

    assert response.task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert response.task.status.message.parts[0].text == "Answer to: how many products?"
    assert state_file(served.data_dir, "chat-1").exists()
    assert staged_files(served.data_dir) == []
    # The memory is committed after the boundary save landed and before the task is settled.
    calls, requests = served.fake.calls, served.fake.requests
    [(_, calls_before_the_commit)] = [entry for entry in served.faults.log if entry[0] == "commit"]
    boundary_at = max(index for index, call in enumerate(calls) if call[:2] == ("UpdateTask", task_id))
    settle_at = calls.index(("SettleTask", task_id, served.fake.tasks[task_id][1]))
    assert requests[boundary_at].task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert boundary_at < calls_before_the_commit <= settle_at


async def test_a_second_turn_continues_the_first_ones_memory_after_a_simulated_restore(
    serve: Callable[..., Any],
) -> None:
    first, second = StubAgent(), StubAgent()

    async with serve(first) as served:
        await served.send("list the ports", context_id="chat-1")
    # A restored Session: a new process, a new executor and backend, the same volume.
    async with serve(second) as served:
        response = await served.send("only the active ones", context_id="chat-1")

    assert response.task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    history = second.calls[0]["message_history"]
    assert [part.content for message in history for part in message.parts] == [
        "list the ports",
        "Answer to: list the ports",
    ]


@pytest.mark.parametrize(
    ("metadata", "conversation"),
    [
        pytest.param((), "ctx-1", id="no-lineage-the-a2a-context"),
        pytest.param((("x-kagent-parent-context-id", "chat-P"),), "chat-P", id="the-calling-agents-chat"),
        pytest.param(
            (("x-kagent-parent-context-id", "chat-P"), ("x-kagent-root-context-id", "chat-R")),
            "chat-R",
            id="the-user-facing-chat-wins",
        ),
    ],
)
async def test_the_conversation_key_still_follows_the_lineage_headers(
    serve: Callable[..., Any], metadata: tuple[tuple[str, str], ...], conversation: str
) -> None:
    async with serve(StubAgent()) as served:
        await served.send("hi", metadata=AUTHORIZED + metadata, context_id="ctx-1")

    assert [path.name for path in conversations(served.data_dir).iterdir()] == [
        f"{conversation_digest(conversation)}.json"
    ]


# --- Review Focus 3: a boundary that does not settle leaves the memory as it was ----------------------------------


def fail_the_boundary_before_the_rpc(
    store: KAgentTaskStore, monkeypatch: pytest.MonkeyPatch, boundary: a2a_pb2.TaskState
) -> None:
    """Fail the save of the turn's ``boundary`` once, before it reaches the controller."""
    real = store._save_request
    failed: list[bool] = []

    async def failing_once(task: a2a_pb2.Task, context: ServerCallContext) -> Any:
        if task.status.state == boundary and not failed:
            failed.append(True)
            raise InternalError("the identity could not be read")
        return await real(task, context)

    monkeypatch.setattr(store, "_save_request", failing_once)


COMPLETED, INPUT_REQUIRED = a2a_pb2.TASK_STATE_COMPLETED, a2a_pb2.TASK_STATE_INPUT_REQUIRED
WORKING, FAILED = a2a_pb2.TASK_STATE_WORKING, a2a_pb2.TASK_STATE_FAILED
PERSISTENCE_FAILED = "task persistence failed"


@pytest.mark.parametrize(
    ("failure", "boundary", "stored", "settled", "outcome"),
    [
        pytest.param("rpc", COMPLETED, WORKING, False, PERSISTENCE_FAILED, id="the-boundary-UpdateTask-fails"),
        pytest.param("rpc", INPUT_REQUIRED, WORKING, False, PERSISTENCE_FAILED, id="the-pause-UpdateTask-fails"),
        pytest.param("hook", COMPLETED, COMPLETED, False, PERSISTENCE_FAILED, id="the-commit-fails-after-it-landed"),
        # The SDK writes no fallback FAILED over a task it already holds as terminal: the store's error surfaces.
        pytest.param(
            "pre-rpc",
            COMPLETED,
            WORKING,
            False,
            "the identity could not be read",
            id="the-boundary-fails-before-its-rpc",
        ),
        # Over a pause it does: the fallback FAILED lands and settles, and its commit finds nothing staged.
        pytest.param(
            "pre-rpc",
            INPUT_REQUIRED,
            FAILED,
            True,
            "the identity could not be read",
            id="the-pause-fails-before-its-rpc",
        ),
    ],
)
async def test_a_failed_boundary_save_leaves_the_memory_as_it_was(
    serve: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    boundary: a2a_pb2.TaskState,
    stored: a2a_pb2.TaskState,
    settled: bool,
    outcome: str,
) -> None:
    agent = StubAgent()
    async with fake_controller() as controller:
        faults = Faults(rpc_calls=controller[1].calls)
        async with serve(agent, faults, controller) as served:
            await served.send("list the ports", context_id="chat-1")
            first_task = served.created_task_ids()[0]
            remembered = state_file(served.data_dir, "chat-1").read_bytes()
            updates_before_the_boundary = sum(call[0] == "UpdateTask" for call in served.calls_of(first_task)) - 1
            agent.pause = boundary == INPUT_REQUIRED
            match failure:
                case "rpc":
                    served.fake.fail("UpdateTask", grpc.StatusCode.ABORTED, after=updates_before_the_boundary)
                case "hook":
                    faults.fail_commit = True
                case "pre-rpc":
                    fail_the_boundary_before_the_rpc(served.store, monkeypatch, boundary)

            answer: a2a_pb2.SendMessageResponse | grpc.aio.AioRpcError
            try:
                answer = await served.send("only the active ones", AUTHORIZED + ACTIVATES_HITL, context_id="chat-1")
            except grpc.aio.AioRpcError as error:
                answer = error
            await within(faults.rolled_back.wait())
            second_task = served.created_task_ids()[1]
            if settled:
                await within(served.fake.wait_for_call(lambda call: call[:2] == ("SettleTask", second_task)))
            settles = [call for call in served.calls_of(second_task) if call[0] == "SettleTask"]

    assert state_file(served.data_dir, "chat-1").read_bytes() == remembered  # no memory of the failed turn
    assert staged_files(served.data_dir) == []
    assert served.fake.tasks[second_task][0].status.state == stored
    assert len(settles) == settled
    # The call fails, whatever the SDK then saved.
    assert isinstance(answer, grpc.aio.AioRpcError)
    assert (answer.code(), answer.details()) == (grpc.StatusCode.INTERNAL, outcome)


async def test_a_settle_that_fails_after_the_commit_keeps_the_memory_and_frees_the_session(
    serve: Callable[..., Any],
) -> None:
    """Pins a known gap (see ``substrate.task_store``): memory is then ahead of a task kagent has not settled."""
    agent = StubAgent()

    async with serve(agent) as served:
        served.fake.fail("SettleTask", grpc.StatusCode.INTERNAL)
        with pytest.raises(grpc.aio.AioRpcError) as failed:
            await served.send(FIRST, context_id="chat-1")
        [task_id] = served.created_task_ids()
        committed = state_file(served.data_dir, "chat-1").exists()
        stored, version = served.fake.tasks[task_id]
        settles = [call for call in served.calls_of(task_id) if call[0] == "SettleTask"]
        after = await served.send(THIRD, context_id="chat-1")

    # The call fails with the RPC's error, as the SDK reports an error that is not its own.
    assert failed.value.code() == grpc.StatusCode.UNKNOWN
    assert "scripted SettleTask failure" in (failed.value.details() or "")
    # The control plane holds the boundary saved, its one SettleTask failed; the memory holds the turn already.
    assert stored.status.state == COMPLETED
    assert settles == [("SettleTask", task_id, version)]
    assert committed and staged_files(served.data_dir) == []
    # The session is not wedged: the next turn is admitted and starts from that memory.
    assert after.task.status.state == COMPLETED
    assert remembered(agent, 1) == [FIRST, f"Answer to: {FIRST}"]


# --- Review Focus 5: Core sees the person, or the task fails --------------------------------------------------------


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param((), id="no-authorization"),
        pytest.param((("authorization", "Bearer "),), id="blank-bearer"),
        pytest.param((("authorization", "Basic abc"),), id="another-scheme"),
    ],
)
async def test_no_person_token_fails_the_task_with_the_clear_message(
    serve: Callable[..., Any], metadata: tuple[tuple[str, str], ...]
) -> None:
    agent = StubAgent()

    async with serve(agent) as served:
        response = await served.send("how many products?", metadata=metadata, context_id="chat-1")

    assert response.task.status.state == a2a_pb2.TASK_STATE_FAILED
    assert response.task.status.message.parts[0].text == NO_PERSON_TOKEN_MESSAGE
    assert agent.calls == []  # the run never started, so Core was never called
    assert not conversations(served.data_dir).exists()


async def test_a_refusal_without_a_person_token_mid_run_fails_the_task_and_keeps_no_memory(
    serve: Callable[..., Any],
) -> None:
    agent = StubAgent(error=_wrapped_no_person_token())

    async with serve(agent) as served:
        response = await served.send("how many products?", context_id="chat-1")

    assert response.task.status.state == a2a_pb2.TASK_STATE_FAILED
    assert response.task.status.message.parts[0].text == NO_PERSON_TOKEN_MESSAGE
    assert "rollback" in served.faults.steps()
    assert "commit" not in served.faults.steps()
    assert not state_file(served.data_dir, "chat-1").exists()


async def test_the_persons_token_from_the_authorization_header_is_bound_for_the_run(
    serve: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    bound: list[str | None] = []
    real = mcp_client.bind_outbound_token

    @contextmanager
    def spy(token: str | None) -> Iterator[None]:
        bound.append(token)
        with real(token):
            yield

    monkeypatch.setattr("orchestrator_agent.turn.bind_outbound_token", spy)

    async with serve(StubAgent()) as served:
        response = await served.send("how many products?")

    assert response.task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert bound == [TOKEN]


# --- cancellation ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "when",
    [
        pytest.param("during-the-run", id="during-the-run"),
        pytest.param("after-staging", id="after-the-state-was-staged"),
    ],
)
async def test_cancelling_a_running_turn_leaves_no_committed_state_and_no_staged_file(
    serve: Callable[..., Any], when: str
) -> None:
    release = asyncio.Event()
    agent = StubAgent(hang=release if when == "during-the-run" else None)
    async with fake_controller() as controller:
        faults = Faults(rpc_calls=controller[1].calls, hold_after_staging=release if when == "after-staging" else None)
        async with serve(agent, faults, controller) as served:
            sending = asyncio.create_task(served.send("aggregate every port", context_id="chat-1"))
            await within(agent.started.wait() if when == "during-the-run" else faults.staged.wait())
            task_id = served.created_task_ids()[0]

            await served.client.CancelTask(a2a_pb2.CancelTaskRequest(id=task_id), timeout=SEND_DEADLINE)
            await within(faults.rolled_back.wait())
            with suppress(grpc.aio.AioRpcError):
                await within(sending)
            release.set()

    assert "commit" not in faults.steps()
    assert not state_file(served.data_dir, "chat-1").exists()
    assert staged_files(served.data_dir) == []


# --- a start awaiting approval pauses as input-required, settles, and resumes on the same task -----------------------

# The person's decision as kagent's HITL extension carries it on the message that answers the pause.
APPROVED = {HITL_EXTENSION_URI: {"type": "tool_approval_response", "approvals": [{"id": START_CALL, "approved": True}]}}


def committed(served: Served) -> dict[str, Any]:
    """The conversation's committed memory, as the file on the volume holds it."""
    document: dict[str, Any] = json.loads(state_file(served.data_dir, "chat-1").read_bytes())
    return document


async def test_a_start_awaiting_approval_pauses_settles_and_resumes_on_the_same_task(serve: Callable[..., Any]) -> None:
    agent = StubAgent(pause=True)

    async with serve(agent) as served:
        paused = await served.send("start create_port", AUTHORIZED + ACTIVATES_HITL, context_id="chat-1")
        at_the_pause = committed(served)
        agent.pause = False
        answered = await served.send(
            "", AUTHORIZED + ACTIVATES_HITL, context_id="chat-1", task_id=paused.task.id, carries=APPROVED
        )
        after = committed(served)
        calls, requests = served.fake.calls, served.fake.requests

    task_id = paused.task.id
    assert paused.task.status.state == INPUT_REQUIRED
    pause = paused.task.status.message
    assert pause.parts[0].text == question(ApprovalStop(workflow_key=FORM_WORKFLOW))
    assert HITL_EXTENSION_URI in pause.extensions
    request = json_format.MessageToDict(pause.metadata)[HITL_EXTENSION_URI]
    assert (request["type"], [tool["id"] for tool in request["tools"]]) == ("tool_approval_request", [START_CALL])
    # The pause turn's memory was committed with the form waiting for the approval, and the start call unanswered.
    assert (at_the_pause["state"]["form_fill"]["workflow_key"], at_the_pause["state"]["form_fill"]["status"]) == (
        FORM_WORKFLOW,
        FormPhase.CONFIRMING,
    )
    waiting = pending_start(load_messages(at_the_pause["state"]["message_history"]) or [])
    assert waiting is not None and waiting.tool_call_id == START_CALL
    # The decision resumed the same task, from that memory: the waiting form and the run that stopped on the start.
    assert (answered.task.id, answered.task.status.state) == (task_id, COMPLETED)
    assert answered.task.status.message.parts[0].text == STARTED
    assert served.created_task_ids() == [task_id]
    resumed = agent.calls[1]
    assert resumed["question"] is None  # no new prompt: the run goes on from the start call
    assert resumed["deferred_tool_results"] == DeferredToolResults(approvals={START_CALL: True})
    assert (resumed["form_at_start"].workflow_key, resumed["form_at_start"].status) == (
        FORM_WORKFLOW,
        FormPhase.CONFIRMING,
    )
    assert remembered(agent, 1) == ["start create_port", f"call {START_WORKFLOW_TOOL}"]
    # The follow-up's memory is committed too: the start answered, the form over.
    assert after["state"]["form_fill"] is None
    assert pending_start(load_messages(after["state"]["message_history"]) or []) is None
    # One settle per turn, each right after its boundary UpdateTask; each turn's commit (the hook the turn left on its
    # own request, the follow-up's included) ran between the two.
    settles = [index for index, call in enumerate(calls) if call[0] == "SettleTask"]
    assert [calls[index] for index in settles] == [
        ("SettleTask", task_id, calls[index - 1][2] + 1) for index in settles
    ]
    assert [(calls[index - 1][0], requests[index - 1].task.status.state) for index in settles] == [
        ("UpdateTask", INPUT_REQUIRED),
        ("UpdateTask", COMPLETED),
    ]
    assert [at for step, at in served.faults.log if step == "commit"] == settles
    assert staged_files(served.data_dir) == []


async def test_a_message_without_a_decision_shows_the_waiting_start_again_and_keeps_the_memory(
    serve: Callable[..., Any],
) -> None:
    """One pause per call of the agent (kagent's): a message without a decision is shown the start again, nothing runs."""
    agent = StubAgent(pause=True)

    async with serve(agent) as served:
        paused = await served.send("start create_port", AUTHORIZED + ACTIVATES_HITL, context_id="chat-1")
        at_the_pause = state_file(served.data_dir, "chat-1").read_bytes()
        again = await served.send("well?", AUTHORIZED + ACTIVATES_HITL, context_id="chat-1", task_id=paused.task.id)
        calls = served.fake.calls

    task_id = paused.task.id
    assert (again.task.id, again.task.status.state) == (task_id, INPUT_REQUIRED)
    assert again.task.status.message.parts[0].text == question(ApprovalStop(workflow_key=FORM_WORKFLOW))
    assert len(agent.calls) == 1  # nothing ran for the message without a decision
    # Nothing of that turn was staged or committed: the memory is the pause's, still waiting for the decision.
    assert state_file(served.data_dir, "chat-1").read_bytes() == at_the_pause
    assert [step for step in served.faults.steps() if step != "rollback"] == ["save_turn", "commit"]
    assert staged_files(served.data_dir) == []
    # Both turns settled their input-required boundary once.
    assert [call[:2] for call in calls if call[0] == "SettleTask"] == [("SettleTask", task_id)] * 2


async def test_a_decision_without_a_persons_token_fails_before_it_is_applied(serve: Callable[..., Any]) -> None:
    """The token is checked before the approval is read: an approval never runs, or closes a form, as the service."""
    agent = StubAgent(pause=True)

    async with serve(agent) as served:
        paused = await served.send("start create_port", AUTHORIZED + ACTIVATES_HITL, context_id="chat-1")
        at_the_pause = state_file(served.data_dir, "chat-1").read_bytes()
        refused = await served.send("", ACTIVATES_HITL, context_id="chat-1", task_id=paused.task.id, carries=APPROVED)

    assert (refused.task.id, refused.task.status.state) == (paused.task.id, FAILED)
    assert refused.task.status.message.parts[0].text == NO_PERSON_TOKEN_MESSAGE
    assert len(agent.calls) == 1  # the start was not run on
    assert state_file(served.data_dir, "chat-1").read_bytes() == at_the_pause  # still waiting for the decision
    assert staged_files(served.data_dir) == []


# What the code before workflow approval became the framework's tool approval wrote as a waiting form.
_OLDER_FORM = {
    "workflow_key": FORM_WORKFLOW,
    "values": {"port_mode": "tagged"},
    "pages": [],
    "page_inputs": [{"port_mode": "tagged"}],
    "resolved": {},
    "waiting": [],
    "consents": {},
    "asked": [],
    "interpreted": {},
    "pending": {"ask": [{"name": "port_mode"}]},
    "unseen": False,
}


@pytest.mark.parametrize(
    ("status", "kept"),
    [
        pytest.param("gathering", True, id="a-form-being-filled-loads"),
        pytest.param("confirming", True, id="a-form-at-its-old-approval-loads-without-a-waiting-start"),
        pytest.param("opening", False, id="a-status-that-no-longer-exists-is-moved-aside"),
    ],
)
async def test_an_older_form_fill_shape_on_the_volume_never_crashes_a_turn(
    serve: Callable[..., Any], status: str, kept: bool
) -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("open a port")]),
        ModelResponse(parts=[TextPart("Which mode?")]),
    ]
    older = snapshot_data(SearchState(), 4) | {"agent_type": "a2a", "updated_at": "2026-12-01T00:00:00+00:00"}
    older["state"] |= {
        "form_fill": _OLDER_FORM | {"status": status},
        "message_history": dump_messages(history),
    }
    agent = StubAgent()

    async with serve(agent) as served:
        conversations(served.data_dir).mkdir(parents=True)
        state_file(served.data_dir, "chat-1").write_text(json.dumps(older))
        response = await served.send("tagged", context_id="chat-1")
        moved_aside = sorted(path.name for path in conversations(served.data_dir).glob("*.corrupt-*"))

    # The turn ran and its memory was committed either way; a form the code no longer reads is not a crash.
    assert response.task.status.state == COMPLETED
    assert response.task.status.message.parts[0].text == "Answer to: tagged"
    form = agent.calls[0]["form_at_start"]
    if kept:
        assert (form.workflow_key, form.status, form.page_inputs) == (FORM_WORKFLOW, status, [{"port_mode": "tagged"}])
        assert remembered(agent, 0) == ["open a port", "Which mode?"]
        assert moved_aside == []
    else:
        # As ``persistence.read_state`` leaves such a thread out in standalone mode: the conversation starts empty.
        assert form is None and agent.calls[0]["message_history"] is None
        assert moved_aside == [f"{conversation_digest('chat-1')}.json.corrupt-1"]
    assert committed(served)["sequence"] == (5 if kept else 0)


# --- one turn at a time: a send before the session's turn has settled is refused (R21) -------------------------------

BUSY = "session already has active work"
FIRST, SECOND, THIRD = "list the ports", "only the active ones", "and the inactive ones"


def saving(state: a2a_pb2.TaskState) -> Callable[[Any], bool]:
    """Matches an ``UpdateTask`` request that saves ``state``."""
    return lambda request: request.task.status.state == state


def arrived(fake: FakeTaskStoreService, rpc: str, matches: Callable[[Any], bool]) -> Callable[[Any], bool]:
    """A ``wait_for_call`` match: a call of ``rpc`` whose request ``matches`` has arrived, answered or held."""
    return lambda _call: any(
        call[0] == rpc and matches(request) for call, request in zip(fake.calls, fake.requests, strict=True)
    )


def _shown(part: ModelRequestPart | ModelResponsePart) -> str:
    """A part of the memory as a test names it: its text, or ``call <tool>`` for a tool call."""
    match part:
        case ToolCallPart(tool_name=tool_name):
            return f"call {tool_name}"
        case _:
            return str(getattr(part, "content", ""))


def remembered(agent: StubAgent, call: int) -> list[str]:
    """The texts of the memory the agent's ``call``-th run started from."""
    return [_shown(part) for message in agent.calls[call]["message_history"] for part in message.parts]


def refused_as_busy(outcome: object) -> bool:
    return isinstance(outcome, grpc.aio.AioRpcError) and (outcome.code(), outcome.details()) == (
        grpc.StatusCode.FAILED_PRECONDITION,
        BUSY,
    )


Started = tuple[asyncio.Task[a2a_pb2.SendMessageResponse], list[asyncio.Event]]


def send_the_first(served: Served) -> asyncio.Task[a2a_pb2.SendMessageResponse]:
    return asyncio.create_task(served.send(FIRST, context_id="chat-1"))


async def first_send_admitted(served: Served, agent: StubAgent) -> Started:
    """The first send is admitted, and the SDK's first read of its task is in flight."""
    held = served.fake.hold("GetTask")
    first = send_the_first(served)
    await within(served.fake.wait_for_call(lambda call: call[0] == "GetTask"))
    return first, [held]


async def first_turn_running(served: Served, agent: StubAgent) -> Started:
    agent.hang = hang = asyncio.Event()
    first = send_the_first(served)
    await within(agent.started.wait())
    return first, [hang]


async def first_boundary_not_yet_saved(served: Served, agent: StubAgent) -> Started:
    """The first turn staged its memory and its run stopped; its boundary ``UpdateTask`` has not landed."""
    held = served.fake.hold("UpdateTask", saving(COMPLETED))
    first = send_the_first(served)
    await within(served.fake.wait_for_call(arrived(served.fake, "UpdateTask", saving(COMPLETED))))
    return first, [held]


async def first_boundary_saved_not_settled(served: Served, agent: StubAgent) -> Started:
    """The first turn's boundary landed and its memory was committed; ``SettleTask`` has not answered."""
    held = served.fake.hold("SettleTask")
    first = send_the_first(served)
    await within(served.fake.wait_for_call(lambda call: call[0] == "SettleTask"))
    return first, [held]


@pytest.mark.parametrize(
    "start",
    [
        pytest.param(first_send_admitted, id="first-send-admitted-its-task-being-read"),
        pytest.param(first_turn_running, id="first-turn-running"),
        pytest.param(first_boundary_not_yet_saved, id="first-run-stopped-its-boundary-not-saved"),
        pytest.param(first_boundary_saved_not_settled, id="first-boundary-saved-not-settled"),
    ],
)
async def test_a_send_before_the_sessions_turn_settled_is_refused_and_its_memory_kept(
    serve: Callable[..., Any], start: Callable[[Served, StubAgent], Any]
) -> None:
    agent = StubAgent()

    async with serve(agent) as served:
        first, holds = await start(served, agent)
        staged = staged_files(served.data_dir)

        second: object
        try:
            second = await within(served.send(SECOND, context_id="chat-1"))
        except grpc.aio.AioRpcError as error:
            second = error

        assert refused_as_busy(second)
        assert staged_files(served.data_dir) == staged  # the refused send removed no staged memory of the first turn
        for hold in holds:
            hold.set()
        answer = await within(first)
        # Once the first turn settled, the session takes the next one, which starts from the first turn's memory.
        third = await within(served.send(THIRD, context_id="chat-1"))

    assert answer.task.status.state == third.task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    assert [call["question"] for call in agent.calls] == [FIRST, THIRD]
    assert remembered(agent, 1) == [FIRST, f"Answer to: {FIRST}"]
    # The refused send persisted nothing: every call to the controller is about the first or the third turn's task.
    assert {call[1] for call in served.fake.calls if len(call) > 1} == {answer.task.id, third.task.id}
    assert staged_files(served.data_dir) == []


@pytest.mark.parametrize("offset", [0, 1, 3], ids=["together", "one-loop-step-apart", "three-loop-steps-apart"])
async def test_two_sends_of_one_conversation_issued_together_run_one_turn(
    serve: Callable[..., Any], offset: int
) -> None:
    agent = StubAgent()

    async def send_later(text: str) -> a2a_pb2.SendMessageResponse:
        await yield_to_the_loop(offset)
        return await served.send(text, context_id="chat-1")

    async with serve(agent) as served:
        outcomes = await within(
            asyncio.gather(served.send(FIRST, context_id="chat-1"), send_later(SECOND), return_exceptions=True)
        )
        third = await within(served.send(THIRD, context_id="chat-1"))

    [answered] = [outcome for outcome in outcomes if isinstance(outcome, a2a_pb2.SendMessageResponse)]
    assert sum(map(refused_as_busy, outcomes)) == 1
    assert answered.task.status.state == third.task.status.state == a2a_pb2.TASK_STATE_COMPLETED
    [winner, _] = [call["question"] for call in agent.calls]
    assert remembered(agent, 1) == [winner, f"Answer to: {winner}"]
    # Nothing was persisted for the refused send.
    assert {call[1] for call in served.fake.calls if len(call) > 1} == {answered.task.id, third.task.id}
    assert staged_files(served.data_dir) == []


# --- the executor's seams --------------------------------------------------------------------------------------------


def test_standalone_executor_defaults_are_unchanged() -> None:
    executor = WFOAgentExecutor(MagicMock())

    assert isinstance(executor._state, PostgresStateBackend)
    assert type(executor._locks) is ConversationLocks
    assert executor._commit_before_settle is False
    assert executor._token_reader is None


def test_the_standalone_backend_opens_the_persistence_the_adapter_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """The standalone tests patch ``adapter.PostgresStatePersistence``; the default backend must build that one."""
    made = MagicMock()
    database = MagicMock()
    monkeypatch.setattr("orchestrator_agent.adapters.a2a.adapter.PostgresStatePersistence", made)
    monkeypatch.setattr("orchestrator.core.db.db", database)
    run_id = uuid4()

    persistence = WFOAgentExecutor(MagicMock())._state.open("chat-1", run_id)

    assert persistence is made.return_value
    made.assert_called_once_with(thread_id="chat-1", run_id=run_id, session=database.session)


def _request_context(state: dict[str, Any]) -> RequestContext:
    message = Message(role=Role.ROLE_USER, parts=[Part(text="hi")], message_id=str(uuid4()))
    return RequestContext(
        call_context=ServerCallContext(state=state),
        request=SendMessageRequest(message=message),
        task_id="task-1",
        context_id="ctx-1",
    )


async def _events_of(executor: AgentExecutor, context: RequestContext) -> list[Any]:
    queue = EventQueueLegacy()
    await executor.execute(context, queue)
    events = []
    with suppress(asyncio.QueueEmpty):
        while True:
            events.append(queue.queue.get_nowait())
    return events


@pytest.mark.parametrize(
    ("state", "announced"),
    [
        pytest.param({}, 1, id="standalone-announces-the-new-task"),
        pytest.param({PERSISTED_KEY: asyncio.Event()}, 0, id="the-settled-wrapper-announced-it-already"),
    ],
)
async def test_a_new_task_is_announced_once(tmp_path: Path, state: dict[str, Any], announced: int) -> None:
    agent: Any = StubAgent()
    executor = WFOAgentExecutor(agent, state=FileStateBackend(tmp_path))

    events = await _events_of(executor, _request_context(state))

    assert sum(isinstance(event, Task) for event in events) == announced


async def test_the_deferred_commit_leaves_the_turn_staged_with_its_hooks(tmp_path: Path) -> None:
    agent: Any = StubAgent()
    executor = WFOAgentExecutor(
        agent, state=FileStateBackend(tmp_path), turns=SingleSessionTurns(), commit_before_settle=True
    )
    context = _request_context({})

    await _events_of(executor, context)

    assert context.call_context is not None
    hooks = context.call_context.state
    assert len(staged_files(tmp_path)) == 1 and not state_file(tmp_path, "ctx-1").exists()
    await hooks[BEFORE_SETTLE_KEY]()
    assert state_file(tmp_path, "ctx-1").exists() and staged_files(tmp_path) == []


async def test_a_commit_after_a_rollback_publishes_nothing(tmp_path: Path) -> None:
    persistence = FileStateBackend(tmp_path).open("chat-1", uuid4())
    await persistence.save_turn(SearchState(), None)

    await persistence.rollback()
    await persistence.commit()

    assert not state_file(tmp_path, "chat-1").exists()
    assert staged_files(tmp_path) == []


async def test_single_session_turns_neither_supersede_nor_gate() -> None:
    turns = SingleSessionTurns()
    inside: list[str] = []

    async def take(name: str, entered: asyncio.Event, leave: asyncio.Event) -> None:
        async with turns.turn("chat", supersede=True, request="same", exclusive=True):
            async with turns.exclusive("chat"), turns.shared("chat"):
                inside.append(name)
                entered.set()
                await leave.wait()

    leave = asyncio.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    tasks = [asyncio.create_task(take(name, event, leave)) for name, event in zip("ab", entered, strict=True)]
    await within(asyncio.gather(*(event.wait() for event in entered)))
    leave.set()
    await within(asyncio.gather(*tasks))

    assert sorted(inside) == ["a", "b"]  # both inside at once, neither cancelled
    assert len(turns) == 0


# --- the task store's hooks around an unsettled boundary (R15, R18) --------------------------------------------------


@pytest.fixture
async def controller() -> AsyncIterator[tuple[ControllerClient, FakeTaskStoreService]]:
    async with fake_controller() as pair:
        yield pair


def make_task(state: a2a_pb2.TaskState) -> a2a_pb2.Task:
    return a2a_pb2.Task(id="task-1", context_id="context-1", status=a2a_pb2.TaskStatus(state=state))


@dataclass
class Hooks:
    calls: list[str] = field(default_factory=list)
    settle_fails: bool = False
    unsettled_fails: bool = False

    async def before_settle(self) -> None:
        self.calls.append("before_settle")
        if self.settle_fails:
            raise OSError("commit failed")

    async def on_unsettled(self) -> None:
        self.calls.append("on_unsettled")
        if self.unsettled_fails:
            raise OSError("rollback failed too")


async def _store_with_hooks(
    controller: tuple[ControllerClient, FakeTaskStoreService], identity: Path, hooks: Hooks
) -> tuple[KAgentTaskStore, ServerCallContext]:
    store = KAgentTaskStore(controller[0], identity)
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
    context.state.update(
        {NATIVE_SETTLED_KEY: True, BEFORE_SETTLE_KEY: hooks.before_settle, ON_UNSETTLED_KEY: hooks.on_unsettled}
    )
    return store, context


@pytest.mark.parametrize(
    ("failure", "expected_error", "hook_calls"),
    [
        pytest.param("rpc", grpc.aio.AioRpcError, ["on_unsettled"], id="the-boundary-rpc-fails"),
        pytest.param("pre-rpc", InternalError, ["on_unsettled"], id="the-boundary-fails-before-its-rpc"),
        pytest.param("hook", InternalError, ["before_settle", "on_unsettled"], id="the-before-settle-hook-raises"),
    ],
)
@pytest.mark.parametrize("unsettled_fails", [False, True], ids=["rollback-works", "rollback-fails-too"])
async def test_an_unsettled_boundary_runs_the_unsettled_hook_and_never_settles(
    controller: tuple[ControllerClient, FakeTaskStoreService],
    identity: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    expected_error: type[Exception],
    hook_calls: list[str],
    unsettled_fails: bool,
) -> None:
    hooks = Hooks(settle_fails=failure == "hook", unsettled_fails=unsettled_fails)
    store, context = await _store_with_hooks(controller, identity, hooks)
    match failure:
        case "rpc":
            controller[1].fail("UpdateTask", grpc.StatusCode.ABORTED)
        case "pre-rpc":
            monkeypatch.setattr(store, "_session_id", MagicMock(side_effect=InternalError("unexpected runtime actor")))

    with pytest.raises(expected_error) as raised:
        await store.save(make_task(a2a_pb2.TASK_STATE_COMPLETED), context)

    assert hooks.calls == hook_calls
    assert [call for call in controller[1].calls if call[0] == "SettleTask"] == []
    if failure == "hook":
        assert raised.value.message == "task persistence failed"  # type: ignore[attr-defined]
        assert isinstance(raised.value.__cause__, OSError) and str(raised.value.__cause__) == "commit failed"
        assert isinstance(context.state[FAILED_SAVE_KEY], OSError)
        assert controller[1].tasks["task-1"][0].status.state == a2a_pb2.TASK_STATE_COMPLETED
    # A later save of the request (the SDK's fallback) does not run the hook again.
    with suppress(Exception):
        await store.save(make_task(a2a_pb2.TASK_STATE_FAILED), context)
    assert hooks.calls.count("on_unsettled") == 1


async def test_a_failed_save_of_an_active_state_does_not_run_the_unsettled_hook(
    controller: tuple[ControllerClient, FakeTaskStoreService], identity: Path
) -> None:
    hooks = Hooks()
    store, context = await _store_with_hooks(controller, identity, hooks)
    controller[1].fail("UpdateTask", grpc.StatusCode.ABORTED)

    with pytest.raises(grpc.aio.AioRpcError):
        await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)

    assert hooks.calls == []


def test_the_persisted_key_is_the_neutral_one() -> None:
    assert task_store_module.PERSISTED_KEY is PERSISTED_KEY


# --- the lifespan's executor builder (R16) ----------------------------------------------------------------------------


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync-builder", "async-builder"])
async def test_the_lifespan_takes_a_sync_or_an_async_executor_builder(
    data_dir: Path, identity: Path, monkeypatch: pytest.MonkeyPatch, asynchronous: bool
) -> None:
    from tests.test_substrate_lifespan import provide_bootstrap, runtime_config

    built: list[Any] = []

    def build(_bootstrap: Any) -> AgentExecutor:
        built.append(EchoExecutor())
        return built[-1]

    async def build_later(bootstrap: Any) -> AgentExecutor:
        await asyncio.sleep(0)
        return build(bootstrap)

    async with fake_controller() as (client, fake):
        provide_bootstrap(monkeypatch, data_dir, runtime_config(f"http://{client.target}"))
        fake.fail("ReportIdle", grpc.StatusCode.NOT_FOUND)
        app = lifespan_module.create_substrate_app(
            build_later if asynchronous else build,
            title="t",
            address=f"{LOOPBACK}:0",
            readiness_port=0,
            identity_path=identity,
        )
        async with app.router.lifespan_context(app):
            runtime: SubstrateRuntime = app.state.substrate_runtime
            async with grpc.aio.insecure_channel(f"{LOOPBACK}:{runtime.grpc_port}") as channel:
                response = await a2a_pb2_grpc.A2AServiceStub(channel).SendMessage(
                    a2a_pb2.SendMessageRequest(
                        message=a2a_pb2.Message(
                            message_id=str(uuid4()), role=a2a_pb2.ROLE_USER, parts=[a2a_pb2.Part(text="ping")]
                        )
                    ),
                    timeout=SEND_DEADLINE,
                )

    assert len(built) == 1
    assert response.task.status.message.parts[0].text == "ping"


async def test_build_agent_executor_forbids_the_service_token_and_checks_the_contract_as_the_service(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps: list[tuple[str, bool, bool]] = []

    def record(step: str, made: Any = None) -> Any:
        """Note the step with the service-token switch and identity as they are; then ``made``."""
        steps.append((step, mcp_client._service_token_forbidden, mcp_client._service_identity.get()))
        return made

    toolset = MagicMock(name="core toolset")

    async def verify(checked: Any) -> None:
        assert checked is toolset
        record("verify_tool_contract")

    monkeypatch.setattr(type(agent_settings), "create_model", lambda self: record("create_model", "test"))
    ledgers: list[Any] = []

    def build_form_fill_skill(ledger: Any) -> Any:
        ledgers.append(ledger)
        return record("build_form_fill_skill")

    monkeypatch.setattr(app_module, "build_form_fill_skill", build_form_fill_skill)
    monkeypatch.setattr(app_module, "build_agent", lambda *args, **kwargs: record("build_agent", StubAgent()))
    monkeypatch.setattr(app_module, "build_core_toolset", lambda: toolset)
    monkeypatch.setattr(app_module, "verify_tool_contract", verify)

    executor = await app_module.build_agent_executor(MagicMock())

    assert steps == [
        ("create_model", False, False),
        ("build_form_fill_skill", False, False),
        ("build_agent", False, False),
        ("verify_tool_contract", True, True),
    ]
    assert mcp_client._service_identity.get() is False  # the service identity ended with the check
    assert isinstance(executor, WFOAgentExecutor)
    assert isinstance(executor._state, FileStateBackend) and executor._state.root == data_dir
    assert type(executor._locks) is SingleSessionTurns
    assert executor._commit_before_settle is True
    assert executor._token_reader is person_token
    # The skill records its starts on the same volume as the memory, so a replayed approval does not start twice.
    [ledger] = ledgers
    assert isinstance(ledger, FileStartLedger) and ledger.root == data_dir


# --- create_app ------------------------------------------------------------------------------------------------------

# The standalone app before substrate mode existed: its own routes, and the API's paths (the adapters' routes are
# added by its lifespan).
STANDALONE_ROUTES = {"/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"}
STANDALONE_PATHS = {
    "/agui/",
    "/chats/",
    "/chats/{thread_id}",
    "/chats/{thread_id}/exports/{query_id}",
    "/health/",
}


def _route_paths(app: FastAPI) -> set[str]:
    return {path for route in app.routes if (path := getattr(route, "path", None))}


def test_create_app_in_standalone_mode_is_the_same_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_settings, "AGENT_MODE", "standalone")

    app = app_module.create_app()

    assert app.title == "WFO Search Agent"
    assert _route_paths(app) == STANDALONE_ROUTES
    assert set(app.openapi()["paths"]) == STANDALONE_PATHS
    middlewares: list[Any] = [middleware.cls for middleware in app.user_middleware]
    assert middlewares == [AuthMiddleware]
    assert _route_paths(app_module.app) == STANDALONE_ROUTES  # the module's app is that app


def test_create_app_in_substrate_mode_has_only_health(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_database(self: WrappedDatabase, attr: str) -> Any:
        raise AssertionError(f"creating the substrate app used the database ({attr})")

    monkeypatch.setattr(WrappedDatabase, "__getattr__", no_database)
    monkeypatch.setattr(agent_settings, "AGENT_MODE", "substrate")

    app = app_module.create_app()

    assert app.title == "WFO Search Agent"
    assert _route_paths(app) == {"/health"}
    assert not {"/mcp", "/v1", "/agui", "/agui/"} & _route_paths(app)
    assert app.user_middleware == []
