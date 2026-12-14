"""Runs for different people must not share an MCP session, and so must not share a token.

The fake core is a real MCP server whose one tool returns the ``Authorization`` header it was called with, so each
run can be checked to have run as its own person. An MCP session's requests are made by background tasks that keep the
context they were started in: a session shared between runs would send the first run's token for every run that joins
it, which core would then judge (and audit) as the wrong person.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast
from unittest.mock import AsyncMock

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import pytest
import uvicorn
from mcp.server.fastmcp import Context, FastMCP
from orchestrator.core.schemas.mcp_tools import WorkflowFormPage
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.ui import StateDeps

from orchestrator_agent.auth import token_manager
from orchestrator_agent.form_fill import FormFillCapability, FormFillSkill
from orchestrator_agent.form_fill.tools import FormDeps, PageToolset
from orchestrator_agent.mcp_client import (
    bind_outbound_token,
    build_core_toolset,
    forbid_service_token_for_runs,
    is_no_person_token,
    run_copy,
)
from orchestrator_agent.state import FormFillSession, FormPhase, SearchState
from orchestrator_agent.tool_names import (
    CREATE_WORKFLOW_TOOL,
    GET_WORKFLOW_FORM_OPTIONS_TOOL,
    SEARCH_OPTIONS_TOOL,
    START_WORKFLOW_TOOL,
)
from tests.substrate_fakes import within

SLOW = 0.3  # long enough for runs started a moment apart to overlap


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _header(ctx: Context[Any, Any, Any], name: str) -> str:
    request = ctx.request_context.request
    return request.headers.get(name, "<none>") if request is not None else "<no request>"


_CORE_REQUESTS: list[str] = []  # the path of each HTTP request the fake core received
_CORE_BEARERS: list[str] = []  # the Authorization header of each of those requests ("<none>" without one)
_CORE_FORM_CALLS: list[tuple[str, str]] = []  # each form tool core answered, with the Authorization it was called with


def _recording(app: Any) -> Any:
    """``app`` as an ASGI app that notes each HTTP request it receives, so a test can show that none reached it."""

    async def recorded(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            _CORE_REQUESTS.append(scope["path"])
            _CORE_BEARERS.append(dict(scope["headers"]).get(b"authorization", b"<none>").decode())
        await app(scope, receive, send)

    return recorded


@pytest.fixture(scope="module")
def core_url() -> Iterator[str]:
    """A real MCP server (as core's /mcp is) with tools that say which token and which session they were called with."""
    port = _free_port()
    fake_core = FastMCP("fake-core", stateless_http=False)

    @fake_core.tool()
    async def whoami(ctx: Context[Any, Any, Any]) -> str:
        await asyncio.sleep(SLOW)
        return _header(ctx, "authorization")

    @fake_core.tool()
    async def session(ctx: Context[Any, Any, Any]) -> str:
        return _header(ctx, "mcp-session-id")

    # The form tools the form-fill skill calls: the option search and the start.
    @fake_core.tool()
    async def get_workflow_form_options(
        ctx: Context[Any, Any, Any],
        workflow_key: str,
        field: str,
        page_inputs: list[dict[str, Any]] | None = None,
        search: str | None = None,
        page_values: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        _CORE_FORM_CALLS.append((GET_WORKFLOW_FORM_OPTIONS_TOOL, _header(ctx, "authorization")))
        return {"field": field, "options": [{"value": "c-1", "label": "Alder"}], "total": 1}

    @fake_core.tool()
    async def create_workflow(
        ctx: Context[Any, Any, Any], workflow_key: str, json_data: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        _CORE_FORM_CALLS.append((CREATE_WORKFLOW_TOOL, _header(ctx, "authorization")))
        return {"id": "8a3c3c7e-6a7a-4a4a-9a9a-0a0a0a0a0a0a"}

    server = uvicorn.Server(
        uvicorn.Config(_recording(fake_core.streamable_http_app()), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture
def toolset(monkeypatch: pytest.MonkeyPatch, core_url: str):
    monkeypatch.setattr("orchestrator_agent.mcp_client.agent_settings.WFO_CORE_MCP_URL", core_url)
    monkeypatch.setattr("orchestrator_agent.auth.agent_settings.OAUTH2_OUTBOUND_ACTIVE", False)  # no service token
    return build_core_toolset()


def _tool_return(result: Any, tool_name: str) -> str:
    return next(
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    )


async def _run_as(agent: Agent[None, str], token: str | None, *, start_after: float = 0.0) -> str:
    """One run the way the adapters make it: the person's token bound, the model run."""
    await asyncio.sleep(start_after)
    with bind_outbound_token(token):
        return _tool_return(await agent.run("who am I"), "whoami")


def _agent(toolset: Any) -> Agent[None, str]:
    return Agent(TestModel(call_tools=["whoami"]), toolsets=[toolset])


def test_the_toolset_is_a_per_run_template():
    # Pinned because it rests on pydantic-ai's `auth`-as-a-function support: if an upgrade stops treating the
    # toolset as per-run, every run would share one session again.
    assert build_core_toolset()._resolves_per_run is True


@pytest.mark.parametrize(
    "second_starts_after",
    [
        pytest.param(0.0, id="simultaneous"),
        pytest.param(SLOW / 2, id="second-joins-while-the-first-is-mid-session"),
    ],
)
async def test_overlapping_runs_each_run_as_their_own_person(toolset, second_starts_after):
    agent = _agent(toolset)  # one agent and one toolset, shared, as the app builds them

    first, second = await asyncio.gather(
        _run_as(agent, "token-A"), _run_as(agent, "token-B", start_after=second_starts_after)
    )

    assert (first, second) == ("Bearer token-A", "Bearer token-B")


async def test_a_run_after_another_has_finished_uses_its_own_token(toolset):
    agent = _agent(toolset)

    first = await _run_as(agent, "token-A")
    second = await _run_as(agent, "token-B")

    assert (first, second) == ("Bearer token-A", "Bearer token-B")


async def test_a_run_with_no_bound_token_sends_no_authorization(toolset):
    assert await _run_as(_agent(toolset), None) == "<none>"


class _CallsCoreBeforeEachRequest(AbstractCapability[None]):
    """Calls core from a hook inside the run, as the form-fill skill does, and notes the session each call went over."""

    def __init__(self, toolset: Any, through: Callable[[Any, RunContext[None]], Any]) -> None:
        self.toolset, self.through = toolset, through
        self.sessions: list[str] = []

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.sessions.append(str(await self.through(self.toolset, ctx).direct_call_tool("session", {})))
        return request_context


@pytest.mark.parametrize(
    ("through", "shares_the_runs_session"),
    [
        pytest.param(run_copy, True, id="through-the-runs-copy"),
        pytest.param(lambda toolset, _ctx: toolset, False, id="through-the-shared-template"),
    ],
)
async def test_a_call_from_inside_a_run_goes_over_the_runs_own_session(toolset, through, shares_the_runs_session):
    calls_core = _CallsCoreBeforeEachRequest(toolset, through)
    agent = Agent(TestModel(call_tools=["session"]), toolsets=[toolset], capabilities=[calls_core])

    with bind_outbound_token("token-A"):
        runs_session = _tool_return(await agent.run("which session"), "session")  # the model's call: the run's own

    assert calls_core.sessions, "the hook never called core"
    assert (set(calls_core.sessions) == {runs_session}) is shares_the_runs_session


async def test_calls_outside_a_run_use_the_token_bound_at_the_call(toolset):
    async def call_as(token: str) -> str:
        with bind_outbound_token(token):
            result = await toolset.direct_call_tool("whoami", {})
        return str(result)

    # form fill and the chat endpoints call like this, while runs for other people are in flight
    assert await asyncio.gather(call_as("token-A"), call_as("token-B")) == ["Bearer token-A", "Bearer token-B"]


async def test_the_tool_list_is_readable_outside_a_run(toolset):
    # what verify_tool_contract does at startup, with no run and no person
    assert "whoami" in {tool.name for tool in await toolset.list_tools()}


# --- With the service token forbidden (substrate mode): no person's token, no call --------------------------------


@pytest.fixture
def core_requests() -> list[str]:
    _CORE_REQUESTS.clear()
    _CORE_BEARERS.clear()
    _CORE_FORM_CALLS.clear()
    return _CORE_REQUESTS


async def _list_tools(toolset: Any) -> Any:
    return await toolset.list_tools()


async def _call_tool(toolset: Any) -> Any:
    return await toolset.direct_call_tool("whoami", {})


async def _run_agent(toolset: Any) -> Any:
    return await _agent(toolset).run("who am I")


_THROUGH_THE_TOOLSET = [
    pytest.param(_list_tools, id="list_tools"),
    pytest.param(_call_tool, id="direct_call_tool"),
    pytest.param(_run_agent, id="agent-run"),
]


@pytest.mark.parametrize("call", _THROUGH_THE_TOOLSET)
@pytest.mark.parametrize("blank", [pytest.param(None, id="no-token"), pytest.param("  ", id="blank-token")])
async def test_forbidden_service_token_refuses_a_call_with_no_person_token_and_sends_nothing(
    toolset, core_requests, call, blank
):
    forbid_service_token_for_runs()

    with bind_outbound_token(blank), pytest.raises(Exception) as raised:  # noqa: PT011
        await call(toolset)

    # FastMCP wraps it in a RuntimeError; the helper looks through the wrapping
    assert is_no_person_token(raised.value), repr(raised.value)
    assert core_requests == []


@pytest.mark.parametrize("call", _THROUGH_THE_TOOLSET[:2])
async def test_forbidden_service_token_still_calls_core_as_the_person(toolset, core_requests, call):
    forbid_service_token_for_runs()

    with bind_outbound_token("token-A"):
        await call(toolset)

    assert core_requests, "core was never called"


async def test_forbidden_service_token_runs_for_a_person_as_that_person(toolset):
    forbid_service_token_for_runs()

    assert await _run_as(_agent(toolset), "token-A") == "Bearer token-A"


# --- The form-fill skill's calls to core (its pages, option search and start): the same guard ------------------------


class _FormFillCallsCore(AbstractCapability[None]):
    """Calls core from inside the run the way every form-fill tool does: through ``FormFillCapability._call_core``."""

    def __init__(self, toolset: Any) -> None:
        self.form_fill = FormFillCapability(FormFillSkill(), toolset)
        self.seen: list[str] = []

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.seen.append(str(await self.form_fill._call_core(ctx)("whoami", {})))
        return request_context


def _form_fill_agent(toolset: Any, calls_core: _FormFillCallsCore, *, with_the_core_toolset: bool) -> Agent[None, str]:
    """A run whose form-fill calls go over its own session (the agent has core's toolset) or one opened for them."""
    return Agent(
        TestModel(call_tools=[]), toolsets=[toolset] if with_the_core_toolset else [], capabilities=[calls_core]
    )


@pytest.mark.parametrize(
    "with_the_core_toolset",
    [
        pytest.param(True, id="over-the-runs-own-session"),
        pytest.param(False, id="over-a-session-opened-for-the-bound-person"),
    ],
)
async def test_forbidden_service_token_lets_the_form_fill_skill_call_core_as_the_person(toolset, with_the_core_toolset):
    forbid_service_token_for_runs()
    calls_core = _FormFillCallsCore(toolset)

    with bind_outbound_token("token-A"):
        await _form_fill_agent(toolset, calls_core, with_the_core_toolset=with_the_core_toolset).run("start a port")

    assert calls_core.seen == ["Bearer token-A"]


@pytest.mark.parametrize("blank", [pytest.param(None, id="no-token"), pytest.param("  ", id="blank-token")])
async def test_forbidden_service_token_refuses_the_form_fill_skills_call_with_no_person_token(
    toolset, core_requests, blank
):
    forbid_service_token_for_runs()
    calls_core = _FormFillCallsCore(toolset)

    with bind_outbound_token(blank), pytest.raises(Exception) as raised:  # noqa: PT011
        # Without core's toolset the run opens nothing itself: the refusal is the form-fill call's own.
        await _form_fill_agent(toolset, calls_core, with_the_core_toolset=False).run("start a port")

    assert is_no_person_token(raised.value), repr(raised.value)
    assert core_requests == []
    assert calls_core.seen == []


# --- The form's own tools as the run calls them (``PageToolset.call_tool``): the option search and the start --------

# A page with one field whose options core searches (``optionsSource``), as the search tool needs it.
_SOURCED_PAGE = {
    "page": 0,
    "complete": False,
    "status": "next",
    "schema": {
        "type": "object",
        "title": "Sourced",
        "properties": {"customer_id": {"type": "string", "title": "Customer", "optionsSource": {"url": "/customers"}}},
        "required": ["customer_id"],
    },
}


def _gathering() -> FormFillSession:
    return FormFillSession(
        workflow_key="create_sourced",
        status=FormPhase.GATHERING,
        pages=[WorkflowFormPage.model_validate(_SOURCED_PAGE)],
    )


def _confirming() -> FormFillSession:
    return FormFillSession(
        workflow_key="create_sourced", status=FormPhase.CONFIRMING, page_inputs=[{"customer_id": "c-1"}]
    )


# Each form tool with the form it needs open and what the model sends it.
_FORM_TOOLS: dict[str, tuple[Callable[[], FormFillSession], dict[str, Any]]] = {
    SEARCH_OPTIONS_TOOL: (_gathering, {"field": "customer_id", "words": "al"}),
    START_WORKFLOW_TOOL: (_confirming, {}),
}


class _FormToolsCallCore(AbstractCapability[FormDeps]):
    """In the run, before its first model request: the form tools ``tools``, called as the run calls them.

    The start is called approved, by a caller that can show an approval: what runs once the person approved.
    Each result is noted with the form as the call left it.
    """

    def __init__(self, toolset: Any, tools: Sequence[str]) -> None:
        form_fill = FormFillCapability(FormFillSkill(), toolset)
        self.pages = PageToolset(form_fill.skill, form_fill._call_core)
        self.tools = tools
        self.results: dict[str, tuple[Any, FormFillSession | None]] = {}

    async def before_model_request(
        self, ctx: RunContext[FormDeps], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self.results:
            self.results = {name: await self._call(ctx, name) for name in self.tools}
        return request_context

    async def _call(self, ctx: RunContext[FormDeps], name: str) -> tuple[Any, FormFillSession | None]:
        opened, args = _FORM_TOOLS[name]
        state = ctx.deps.state
        state.form_fill, state.hitl = opened(), True
        approved = dataclasses.replace(ctx, tool_call_approved=True)
        return await self.pages.call_tool(name, args, approved, cast(Any, None)), state.form_fill


def _form_agent(toolset: Any, calls: _FormToolsCallCore, *, with_the_core_toolset: bool) -> Agent[FormDeps, str]:
    return Agent(
        TestModel(call_tools=[]),
        deps_type=FormDeps,
        toolsets=[toolset] if with_the_core_toolset else [],
        capabilities=[calls],
    )


@pytest.fixture
def service_token_read(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The token manager's reads of the service token, each failing the test: none may happen."""
    read = AsyncMock(side_effect=AssertionError("the service token was read"))
    monkeypatch.setattr(token_manager, "get_token", read)
    monkeypatch.setattr(token_manager, "refresh_token", read)
    return read


_OWN_OR_OPENED_SESSION = [
    pytest.param(True, id="over-the-runs-own-session"),
    pytest.param(False, id="over-a-session-opened-for-the-bound-person"),
]


@pytest.mark.parametrize("with_the_core_toolset", _OWN_OR_OPENED_SESSION)
async def test_the_form_tools_search_and_start_as_the_person_and_never_read_the_service_token(
    toolset, core_requests, service_token_read, with_the_core_toolset
):
    forbid_service_token_for_runs()
    calls = _FormToolsCallCore(toolset, (SEARCH_OPTIONS_TOOL, START_WORKFLOW_TOOL))
    agent = _form_agent(toolset, calls, with_the_core_toolset=with_the_core_toolset)

    with bind_outbound_token("token-A"):
        await within(agent.run("start the workflow", deps=StateDeps(SearchState())))

    (found, _), (started, form_after_the_start) = calls.results[SEARCH_OPTIONS_TOOL], calls.results[START_WORKFLOW_TOOL]
    assert [option["value"] for option in found["options"]] == ["c-1"]
    assert (started["status"], form_after_the_start) == ("started", None)
    assert _CORE_FORM_CALLS == [
        (GET_WORKFLOW_FORM_OPTIONS_TOOL, "Bearer token-A"),
        (CREATE_WORKFLOW_TOOL, "Bearer token-A"),
    ]
    assert core_requests, "core was never called"
    assert set(_CORE_BEARERS) == {"Bearer token-A"}  # every HTTP request, the session's own included
    service_token_read.assert_not_awaited()


@pytest.mark.parametrize("with_the_core_toolset", _OWN_OR_OPENED_SESSION)
@pytest.mark.parametrize("blank", [pytest.param(None, id="no-token"), pytest.param("  ", id="blank-token")])
async def test_the_form_tools_send_nothing_to_core_without_a_persons_token(
    toolset, core_requests, service_token_read, with_the_core_toolset, blank
):
    forbid_service_token_for_runs()
    calls = _FormToolsCallCore(toolset, (SEARCH_OPTIONS_TOOL, START_WORKFLOW_TOOL))
    agent = _form_agent(toolset, calls, with_the_core_toolset=with_the_core_toolset)

    with bind_outbound_token(blank), pytest.raises(Exception) as raised:  # noqa: PT011
        await within(agent.run("start the workflow", deps=StateDeps(SearchState())))

    # The run's own session, or the search's: whichever opens first is refused, and the run ends there.
    assert is_no_person_token(raised.value), repr(raised.value)
    assert core_requests == [] and _CORE_FORM_CALLS == []
    assert START_WORKFLOW_TOOL not in calls.results
    service_token_read.assert_not_awaited()


@pytest.mark.parametrize("blank", [pytest.param(None, id="no-token"), pytest.param("  ", id="blank-token")])
async def test_a_start_without_a_persons_token_fails_the_run_and_sends_nothing_to_core(
    toolset, core_requests, service_token_read, blank
):
    """Only reachable without a session of the run's own (in a real run, the run's session is refused first)."""
    forbid_service_token_for_runs()
    calls = _FormToolsCallCore(toolset, (START_WORKFLOW_TOOL,))
    agent = _form_agent(toolset, calls, with_the_core_toolset=False)

    with bind_outbound_token(blank), pytest.raises(Exception) as raised:  # noqa: PT011
        await within(agent.run("start the workflow", deps=StateDeps(SearchState())))

    # The start lets the refusal through (``FormFillSkill.start``): the run fails, not a start the model is told failed.
    assert is_no_person_token(raised.value), repr(raised.value)
    assert START_WORKFLOW_TOOL not in calls.results
    assert core_requests == [] and _CORE_FORM_CALLS == []
    service_token_read.assert_not_awaited()


async def test_a_start_without_a_persons_token_in_standalone_mode_still_runs_as_the_service(toolset, core_requests):
    """Standalone mode never forbids the service token: the start reaches core as it always did."""
    calls = _FormToolsCallCore(toolset, (START_WORKFLOW_TOOL,))
    agent = _form_agent(toolset, calls, with_the_core_toolset=False)

    with bind_outbound_token(None):
        await within(agent.run("start the workflow", deps=StateDeps(SearchState())))

    started, form_after_the_start = calls.results[START_WORKFLOW_TOOL]
    assert (started["status"], form_after_the_start) == ("started", None)
    # The fixture turns the service token off (no client secret): the start goes out without an Authorization.
    assert _CORE_FORM_CALLS == [(CREATE_WORKFLOW_TOOL, "<none>")]
