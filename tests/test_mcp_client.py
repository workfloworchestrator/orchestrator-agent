"""Tests for the shared MCP client: outbound token binding."""

from __future__ import annotations

import asyncio
import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import json
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_core import SchemaValidator, core_schema

from orchestrator_agent import mcp_client
from orchestrator_agent.auth import token_manager
from orchestrator_agent.form_fill.widgets.source import CoreApi
from orchestrator_agent.mcp_client import (
    NoPersonTokenError,
    _ContextVarBearerAuth,
    _outbound_token,
    bind_outbound_token,
    build_core_toolset,
    decode_stringified_json,
    explain_core_rejection,
    forbid_service_token_for_runs,
    inline_argument_refs,
    is_no_person_token,
    service_identity,
)
from orchestrator_agent.relations import post_to_core


@pytest.mark.parametrize("token,expected", [("tok-123", "tok-123"), (None, None)])
def test_bind_outbound_token(token, expected):
    assert _outbound_token.get() is None
    with bind_outbound_token(token):
        assert _outbound_token.get() == expected
    assert _outbound_token.get() is None


async def _run_request(auth: httpx.Auth, handler) -> tuple[httpx.Response, list[str | None]]:
    """Drive a real httpx request through ``auth`` and return the response plus each attempt's Authorization header."""
    seen_headers = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("authorization"))
        return handler(len(seen_headers))

    async with httpx.AsyncClient(transport=httpx.MockTransport(wrapped), auth=auth) as client:
        response = await client.get("https://core.example.com/mcp/")
    return response, seen_headers


@pytest.mark.parametrize(
    "first_status,expect_refresh",
    [
        pytest.param(401, True, id="401-refreshes-and-retries"),
        pytest.param(403, True, id="403-refreshes-and-retries"),
        pytest.param(200, False, id="200-no-refresh"),
        pytest.param(404, False, id="404-no-refresh"),
    ],
)
async def test_service_token_refreshed_on_auth_error(monkeypatch, first_status, expect_refresh):
    monkeypatch.setattr("orchestrator_agent.auth.agent_settings.OAUTH2_OUTBOUND_ACTIVE", True)
    monkeypatch.setattr(token_manager, "get_token", AsyncMock(return_value="old-token"))
    refresh_mock = AsyncMock(return_value="new-token")
    monkeypatch.setattr(token_manager, "refresh_token", refresh_mock)

    response, seen_headers = await _run_request(
        _ContextVarBearerAuth(), lambda attempt: httpx.Response(first_status if attempt == 1 else 200)
    )

    expected_headers = ["Bearer old-token", "Bearer new-token"] if expect_refresh else ["Bearer old-token"]
    assert seen_headers == expected_headers
    assert refresh_mock.await_count == (1 if expect_refresh else 0)
    assert response.status_code == (first_status if not expect_refresh else 200)


async def test_per_run_token_not_refreshed_on_401(monkeypatch):
    refresh_mock = AsyncMock(return_value="new-token")
    monkeypatch.setattr(token_manager, "refresh_token", refresh_mock)

    with bind_outbound_token("user-token"):
        response, seen_headers = await _run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(401))

    assert seen_headers == ["Bearer user-token"]
    refresh_mock.assert_not_awaited()
    assert response.status_code == 401


async def test_no_retry_when_outbound_auth_disabled(monkeypatch):
    monkeypatch.setattr("orchestrator_agent.auth.agent_settings.OAUTH2_OUTBOUND_ACTIVE", False)
    monkeypatch.setattr(token_manager, "get_token", AsyncMock(return_value=None))
    refresh_mock = AsyncMock(return_value="new-token")
    monkeypatch.setattr(token_manager, "refresh_token", refresh_mock)

    response, seen_headers = await _run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(401))

    assert seen_headers == [None]
    refresh_mock.assert_not_awaited()
    assert response.status_code == 401


@pytest.fixture
def service_token(monkeypatch):
    monkeypatch.setattr("orchestrator_agent.auth.agent_settings.OAUTH2_OUTBOUND_ACTIVE", True)
    get_token = AsyncMock(return_value="service-token")
    refresh_token = AsyncMock(return_value="fresh-service-token")
    monkeypatch.setattr(token_manager, "get_token", get_token)
    monkeypatch.setattr(token_manager, "refresh_token", refresh_token)
    return get_token, refresh_token


@pytest.mark.parametrize(
    "status", [pytest.param(200, id="ok"), pytest.param(401, id="401"), pytest.param(403, id="403")]
)
async def test_forbidden_service_token_with_no_person_token_fails_closed(service_token, status):
    get_token, refresh_token = service_token
    forbid_service_token_for_runs()
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), auth=_ContextVarBearerAuth()) as client:
        with pytest.raises(NoPersonTokenError, match="Core is not called as the service"):
            await client.get("https://core.example.com/mcp/")

    assert sent == []
    get_token.assert_not_awaited()
    refresh_token.assert_not_awaited()


@pytest.mark.parametrize(
    "auth_token,bound",
    [
        pytest.param("given", None, id="token-given-to-the-auth"),
        pytest.param(None, "bound", id="token-bound-to-the-run"),
    ],
)
async def test_forbidden_service_token_still_sends_the_person_token(service_token, auth_token, bound):
    get_token, refresh_token = service_token
    forbid_service_token_for_runs()

    with bind_outbound_token(bound):
        response, seen_headers = await _run_request(
            _ContextVarBearerAuth(auth_token), lambda _attempt: httpx.Response(401)
        )

    assert seen_headers == [f"Bearer {auth_token or bound}"]
    assert response.status_code == 401
    get_token.assert_not_awaited()
    refresh_token.assert_not_awaited()


async def test_service_identity_is_the_only_place_the_service_token_is_used_once_forbidden(service_token):
    get_token, _ = service_token
    forbid_service_token_for_runs()

    with service_identity():
        _, inside = await _run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(200))
    with pytest.raises(NoPersonTokenError):
        await _run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(200))

    assert inside == ["Bearer service-token"]
    assert get_token.await_count == 1


async def test_service_identity_still_refreshes_a_stale_service_token(service_token):
    _, refresh_token = service_token
    forbid_service_token_for_runs()

    with service_identity():
        _, seen = await _run_request(
            _ContextVarBearerAuth(), lambda attempt: httpx.Response(401 if attempt == 1 else 200)
        )

    assert seen == ["Bearer service-token", "Bearer fresh-service-token"]
    refresh_token.assert_awaited_once()


async def test_service_identity_does_not_let_a_person_token_be_replaced(service_token):
    get_token, _ = service_token
    forbid_service_token_for_runs()

    with service_identity(), bind_outbound_token("person"):
        _, seen = await _run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(200))

    assert seen == ["Bearer person"]
    get_token.assert_not_awaited()


async def test_service_identity_is_scoped_to_the_task_that_entered_it(service_token):
    forbid_service_token_for_runs()
    entered, release = asyncio.Event(), asyncio.Event()

    async def holds_service_identity() -> None:
        with service_identity():
            entered.set()
            await release.wait()

    holder = asyncio.create_task(holds_service_identity())
    await entered.wait()
    try:
        with pytest.raises(NoPersonTokenError):
            await _run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(200))
    finally:
        release.set()
        await holder


async def test_service_identity_reaches_a_task_started_inside_it(service_token):
    forbid_service_token_for_runs()

    with service_identity():
        _, seen = await asyncio.create_task(_run_request(_ContextVarBearerAuth(), lambda _attempt: httpx.Response(200)))

    assert seen == ["Bearer service-token"]


def test_service_identity_ends_with_its_block_even_when_it_raises():
    with pytest.raises(ValueError, match="boom"):
        with service_identity():
            raise ValueError("boom")

    assert mcp_client._service_identity.get() is False


@pytest.mark.parametrize("blank", [pytest.param("", id="empty"), pytest.param("   ", id="whitespace")])
async def test_forbidden_service_token_treats_a_blank_person_token_as_none(service_token, blank):
    get_token, refresh_token = service_token
    forbid_service_token_for_runs()
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    for auth, bound in ((_ContextVarBearerAuth(blank), None), (_ContextVarBearerAuth(), blank)):
        with bind_outbound_token(bound):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler), auth=auth) as client:
                with pytest.raises(NoPersonTokenError):
                    await client.get("https://core.example.com/mcp/")

    assert sent == []
    get_token.assert_not_awaited()
    refresh_token.assert_not_awaited()


async def test_without_the_ban_a_whitespace_token_is_sent_as_before(service_token):
    get_token, _ = service_token

    _, seen = await _run_request(_ContextVarBearerAuth("   "), lambda _attempt: httpx.Response(200))

    assert seen == ["Bearer    "]  # as before: a token is sent whatever it holds
    get_token.assert_not_awaited()


async def test_without_the_ban_the_service_token_is_the_fallback_as_before(service_token):
    get_token, refresh_token = service_token

    _, seen = await _run_request(_ContextVarBearerAuth(), lambda attempt: httpx.Response(401 if attempt == 1 else 200))

    assert seen == ["Bearer service-token", "Bearer fresh-service-token"]
    assert get_token.await_count == 1
    refresh_token.assert_awaited_once()


FILTERS = {"op": "AND", "children": [{"path": "subscription.status", "condition": {"op": "eq", "value": "active"}}]}
# The shapes core's search tool declares: a nullable referenced model, a plain string and an enum reference.
PROPERTIES = {
    "filters": {"anyOf": [{"$ref": "#/$defs/FilterTree"}, {"type": "null"}]},
    "group_by": {"anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}]},
    "query_text": {"type": "string"},
    "entity_type": {"$ref": "#/$defs/EntityType"},
    "limit": {"type": "integer"},
}


@pytest.mark.parametrize(
    "args,expected",
    [
        pytest.param({"filters": json.dumps(FILTERS)}, {"filters": FILTERS}, id="stringified-object-decoded"),
        pytest.param({"filters": FILTERS}, {"filters": FILTERS}, id="real-object-untouched"),
        pytest.param({"filters": None}, {"filters": None}, id="null-untouched"),
        pytest.param(
            {"group_by": '["status", "product"]'}, {"group_by": ["status", "product"]}, id="stringified-array"
        ),
        pytest.param({"filters": "{not json"}, {"filters": "{not json"}, id="invalid-json-left-for-core-to-reject"),
        pytest.param({"filters": "42"}, {"filters": "42"}, id="json-scalar-not-a-container"),
        pytest.param(
            {"query_text": '{"a": 1}'}, {"query_text": '{"a": 1}'}, id="plain-string-parameter-never-rewritten"
        ),
        pytest.param(
            {"entity_type": "SUBSCRIPTION", "limit": 5}, {"entity_type": "SUBSCRIPTION", "limit": 5}, id="other-types"
        ),
        pytest.param({"unlisted": '{"a": 1}'}, {"unlisted": '{"a": 1}'}, id="argument-not-in-schema"),
    ],
)
def test_decode_stringified_json(args, expected):
    assert decode_stringified_json(args, PROPERTIES) == expected


def _tool(name: str, schema: dict) -> ToolsetTool:
    """A real tool object, as the base toolset returns it: get_tools rebuilds it with dataclasses.replace."""
    return ToolsetTool(
        toolset=cast("Any", None),
        tool_def=ToolDefinition(name=name, parameters_json_schema=schema),
        max_retries=1,
        args_validator=SchemaValidator(core_schema.any_schema()),
    )


async def test_core_toolset_decodes_arguments_before_calling_core(monkeypatch):
    toolset = build_core_toolset()
    schema = {"properties": PROPERTIES}
    tools = {"search": _tool("search", schema)}
    monkeypatch.setattr(MCPToolset, "get_tools", AsyncMock(return_value=tools))
    await toolset.get_tools(None)  # what a run does before the model can call a tool
    call_tool = AsyncMock(return_value="result")

    result = await toolset.process_tool_call(
        None, call_tool, "search", {"entity_type": "SUBSCRIPTION", "filters": json.dumps(FILTERS)}
    )

    assert result == "result"
    call_tool.assert_awaited_once_with("search", {"entity_type": "SUBSCRIPTION", "filters": FILTERS})


async def test_core_toolset_passes_unknown_tool_arguments_through(monkeypatch):
    toolset = build_core_toolset()
    monkeypatch.setattr(MCPToolset, "get_tools", AsyncMock(return_value={}))
    await toolset.get_tools(None)
    call_tool = AsyncMock(return_value="result")

    await toolset.process_tool_call(None, call_tool, "mystery", {"filters": json.dumps(FILTERS)})

    call_tool.assert_awaited_once_with("mystery", {"filters": json.dumps(FILTERS)})


def _rejection(*details: dict) -> str:
    """The tool error text as core's MCP server produced it for a 422."""
    return (
        f"Error calling tool 'search': HTTP error 422: Unprocessable Content - {json.dumps({'detail': list(details)})}"
    )


STRING_FOR_OBJECT = {
    "type": "model_attributes_type",
    "loc": ["body", "filters"],
    "msg": "Input should be a valid dictionary or object to extract fields from",
    "input": "{}",
}
BAD_ENUM = {"type": "enum", "loc": ["body", "entity_type"], "msg": "Input should be 'SUBSCRIPTION' or 'PRODUCT'"}


@pytest.mark.parametrize(
    "error,args,expected_lines,hinted",
    [
        pytest.param(
            _rejection(STRING_FOR_OBJECT),
            {"filters": "{}"},
            [
                "- filters: Input should be a valid dictionary or object to extract fields from (you sent filters as a string"
            ],
            True,
            id="string-sent-for-object-says-so",
        ),
        pytest.param(
            _rejection(STRING_FOR_OBJECT),
            {"filters": {"op": "AND"}},
            ["- filters: Input should be a valid dictionary or object to extract fields from"],
            False,
            id="no-string-hint-when-an-object-was-sent",
        ),
        pytest.param(
            _rejection(BAD_ENUM, STRING_FOR_OBJECT),
            {"entity_type": "NODE", "filters": "{}"},
            ["- entity_type: Input should be 'SUBSCRIPTION' or 'PRODUCT'", "- filters: Input should be a valid"],
            True,
            id="one-line-per-rejected-argument",
        ),
    ],
)
def test_explain_core_rejection_lists_each_argument(error, args, expected_lines, hinted):
    explained = explain_core_rejection(error, args)

    assert explained.startswith("orchestrator-core rejected the arguments, so nothing was executed:")
    assert all(line in explained for line in expected_lines)
    assert ("you sent" in explained) is hinted


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            "Error calling tool 'search': HTTP error 500: Internal Server Error - boom", id="not-a-validation-error"
        ),
        pytest.param(
            "Error calling tool 'search': HTTP error 422: Unprocessable Content - {not json}", id="unparseable-body"
        ),
        pytest.param(
            'Error calling tool \'search\': HTTP error 422: Unprocessable Content - {"detail": "plain text"}',
            id="detail-not-a-list",
        ),
        pytest.param(
            "Error calling tool 'search': HTTP error 422: Unprocessable Content - {\"detail\": []}", id="empty-detail"
        ),
    ],
)
def test_explain_core_rejection_leaves_other_errors_alone(error):
    assert explain_core_rejection(error, {"filters": "{}"}) == error


async def test_core_toolset_rewords_a_validation_rejection_for_the_model(monkeypatch):
    toolset = build_core_toolset()
    schema = {"properties": {"filters": {"type": "string"}}}  # a plain string: the decoder leaves it for core to reject
    tools = {"search": _tool("search", schema)}
    monkeypatch.setattr(MCPToolset, "get_tools", AsyncMock(return_value=tools))
    await toolset.get_tools(None)  # what a run does before the model can call a tool
    call_tool = AsyncMock(side_effect=ModelRetry(_rejection(STRING_FOR_OBJECT)))

    with pytest.raises(ModelRetry, match="you sent filters as a string"):
        await toolset.process_tool_call(None, call_tool, "search", {"filters": "{}"})


# core's schemas: a self-referencing tree (filters), an enum and a union of models behind references
DEFS = {
    "Tree": {"type": "object", "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}},
    "Kind": {"type": "string", "enum": ["A", "B"]},
    "Count": {"type": "object", "properties": {"type": {"const": "count"}}},
    "Field": {"type": "object", "properties": {"type": {"const": "sum"}}},
}
TREE = {"type": "object", "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}}


@pytest.mark.parametrize(
    "argument,expected",
    [
        pytest.param(
            {"$ref": "#/$defs/Kind", "description": "which"},
            {"type": "string", "enum": ["A", "B"], "description": "which"},
            id="plain-reference-keeps-the-argument-description",
        ),
        pytest.param(
            {"anyOf": [{"$ref": "#/$defs/Tree"}, {"type": "null"}], "description": "tree"},
            {"anyOf": [TREE, {"type": "null"}], "description": "tree"},
            id="nullable-reference-recursion-left-alone",
        ),
        pytest.param(
            {
                "anyOf": [
                    {"items": {"anyOf": [{"$ref": "#/$defs/Count"}, {"$ref": "#/$defs/Field"}]}, "type": "array"},
                    {"type": "null"},
                ]
            },
            {"anyOf": [{"items": {"anyOf": [DEFS["Count"], DEFS["Field"]]}, "type": "array"}, {"type": "null"}]},
            id="references-in-a-lists-union-items",
        ),
        pytest.param({"type": "integer", "default": 5}, {"type": "integer", "default": 5}, id="no-reference-untouched"),
        pytest.param(
            {"type": "array", "items": True},
            {"type": "array", "items": True},
            id="boolean-schema-is-not-a-node-to-resolve",
        ),
        pytest.param(
            {"anyOf": [{"anyOf": [{"anyOf": [{"anyOf": [{"anyOf": [{"$ref": "#/$defs/Kind"}]}]}]}]}]},
            {"anyOf": [{"anyOf": [{"anyOf": [{"anyOf": [{"anyOf": [{"$ref": "#/$defs/Kind"}]}]}]}]}]},
            id="reference-beyond-the-hop-limit-left-alone",
        ),
    ],
)
def test_inline_argument_refs(argument, expected):
    schema = {"type": "object", "properties": {"arg": argument}, "$defs": DEFS}

    inlined = inline_argument_refs(schema)

    assert inlined["properties"]["arg"] == expected
    assert inlined["$defs"] == DEFS  # nested references still need their definitions


def test_inline_argument_refs_leaves_a_schema_without_arguments_alone():
    schema = {"type": "object", "$defs": DEFS}

    assert inline_argument_refs(schema) == schema


async def test_core_toolset_sends_schemas_without_argument_level_references(monkeypatch):
    schema = {"type": "object", "properties": {"filters": {"$ref": "#/$defs/Tree"}}, "$defs": DEFS}
    tool = _tool("search", schema)
    monkeypatch.setattr(MCPToolset, "get_tools", AsyncMock(return_value={"search": tool}))

    tools = await build_core_toolset().get_tools(None)

    assert tools["search"].tool_def.parameters_json_schema["properties"]["filters"] == TREE
    assert tool.tool_def.parameters_json_schema["properties"]["filters"] == {"$ref": "#/$defs/Tree"}  # not mutated


# --- is_no_person_token: the error as it arrives, wrapped or not ---------------------------------------------------


def _chained(attribute: str) -> BaseException:
    inner = NoPersonTokenError("no token")
    outer = RuntimeError("Client failed to connect")
    setattr(outer, attribute, inner)
    return outer


def _cycle() -> BaseException:
    first, second = RuntimeError("first"), RuntimeError("second")
    first.__cause__, second.__context__ = second, first
    return first


@pytest.mark.parametrize(
    "error,expected",
    [
        pytest.param(NoPersonTokenError("x"), True, id="itself"),
        pytest.param(_chained("__cause__"), True, id="cause"),
        pytest.param(_chained("__context__"), True, id="context"),
        pytest.param(ExceptionGroup("g", [ValueError("a"), NoPersonTokenError("x")]), True, id="in-a-group"),
        pytest.param(
            ExceptionGroup("outer", [ValueError("a"), ExceptionGroup("inner", [NoPersonTokenError("x")])]),
            True,
            id="in-a-nested-group",
        ),
        pytest.param(BaseExceptionGroup("g", [KeyboardInterrupt(), NoPersonTokenError("x")]), True, id="base-group"),
        pytest.param(ValueError("unrelated"), False, id="unrelated"),
        pytest.param(RuntimeError("Client failed to connect"), False, id="a-connect-failure-of-another-kind"),
        pytest.param(ExceptionGroup("g", [ValueError("a"), KeyError("b")]), False, id="group-without-it"),
        pytest.param(_cycle(), False, id="cycle-terminates"),
    ],
)
def test_is_no_person_token(error, expected):
    assert is_no_person_token(error) is expected


def test_is_no_person_token_terminates_on_a_cycle_that_holds_it():
    error = _cycle()
    cause = cast(BaseException, error.__cause__)
    cause.__cause__ = NoPersonTokenError("x")
    assert is_no_person_token(error) is True


# --- The ban through the real paths: the form-option fetch and the GraphQL post --------------------------------------


@pytest.fixture
def core_requests() -> list[httpx.Request]:
    return []


@pytest.fixture
def core_transport(core_requests):
    def handler(request: httpx.Request) -> httpx.Response:
        core_requests.append(request)
        return httpx.Response(200, json={"data": {}})

    return httpx.MockTransport(handler)


async def _core_api_get(transport):
    api = CoreApi("http://core", transport=transport)
    try:
        return await api("/api/x")
    finally:
        await api.aclose()


async def _graphql_post(transport):
    return await post_to_core({"query": "{ x }"}, transport=transport)


_DIRECT_PATHS = [pytest.param(_core_api_get, id="core-api"), pytest.param(_graphql_post, id="graphql")]


@pytest.mark.parametrize("call", _DIRECT_PATHS)
async def test_forbidden_service_token_fails_closed_on_the_direct_core_paths(
    service_token, core_transport, core_requests, call
):
    get_token, refresh_token = service_token
    forbid_service_token_for_runs()

    with pytest.raises(Exception) as raised:  # noqa: PT011 - the type is what is asserted next
        await call(core_transport)

    assert is_no_person_token(raised.value)
    assert core_requests == []
    get_token.assert_not_awaited()
    refresh_token.assert_not_awaited()


@pytest.mark.parametrize("call", _DIRECT_PATHS)
async def test_forbidden_service_token_still_lets_the_direct_core_paths_run_as_the_person(
    service_token, core_transport, core_requests, call
):
    get_token, _ = service_token
    forbid_service_token_for_runs()

    with bind_outbound_token("person"):
        await call(core_transport)

    assert [r.headers["authorization"] for r in core_requests] == ["Bearer person"]
    get_token.assert_not_awaited()
