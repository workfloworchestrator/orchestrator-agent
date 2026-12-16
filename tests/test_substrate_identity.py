"""Tests for the person's token in substrate mode, and for the call sites that could bypass the outbound guard."""

from __future__ import annotations

import ast
import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

from pathlib import Path
from typing import Any

import pytest
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.types import a2a_pb2
from google.protobuf import json_format

import orchestrator_agent
from orchestrator_agent.substrate.identity import person_token


def _context(*, headers: Any = None, metadata: dict[str, Any] | None = None, with_call_context: bool = True) -> Any:
    state = {} if headers is None else {"headers": headers}
    message = a2a_pb2.Message(message_id="m-1", role=a2a_pb2.ROLE_USER, parts=[a2a_pb2.Part(text="hi")])
    if metadata is not None:
        json_format.ParseDict(metadata, message.metadata)
    return RequestContext(
        call_context=ServerCallContext(state=state) if with_call_context else None,  # type: ignore[arg-type]
        request=a2a_pb2.SendMessageRequest(message=message),
    )


@pytest.mark.parametrize(
    "context,expected",
    [
        pytest.param(_context(headers={"authorization": "Bearer abc"}), "abc", id="bearer"),
        pytest.param(_context(headers={"authorization": "bearer abc"}), "abc", id="lowercase-scheme"),
        pytest.param(_context(headers={"authorization": "BEARER abc"}), "abc", id="uppercase-scheme"),
        pytest.param(_context(headers={"authorization": "Bearer  abc "}), "abc", id="surrounding-space-trimmed"),
        pytest.param(_context(headers={"authorization": "Bearer  "}), None, id="blank-token"),
        pytest.param(_context(headers={"authorization": "Bearer"}), None, id="scheme-without-token"),
        pytest.param(_context(headers={"authorization": "Basic abc"}), None, id="basic-scheme"),
        pytest.param(_context(headers={"authorization": "Bearerabc"}), None, id="no-separator"),
        pytest.param(_context(headers={"authorization": "Bearer abc def"}), None, id="inner-whitespace"),
        pytest.param(_context(headers={"authorization": "Bearer abc  def"}), None, id="inner-double-space"),
        pytest.param(_context(headers={"authorization": ""}), None, id="empty-header"),
        pytest.param(_context(headers={}), None, id="no-authorization-header"),
        pytest.param(_context(), None, id="no-headers"),
        pytest.param(_context(with_call_context=False), None, id="no-call-context"),
        pytest.param(_context(metadata={"auth_token": "meta"}), "meta", id="metadata-auth_token"),
        pytest.param(_context(metadata={"authToken": "meta"}), "meta", id="metadata-authToken"),
        pytest.param(_context(metadata={"auth_token": ""}), None, id="blank-metadata"),
        pytest.param(_context(metadata={"auth_token": "   "}), None, id="whitespace-metadata"),
        pytest.param(_context(metadata={"auth_token": " meta "}), "meta", id="metadata-trimmed"),
        pytest.param(
            _context(metadata={"auth_token": "", "authToken": "camel"}), "camel", id="blank-snake-keeps-camel"
        ),
        pytest.param(_context(metadata={"auth_token": "snake", "authToken": "camel"}), "snake", id="snake-first"),
        pytest.param(_context(metadata={"auth_token": 12345}), None, id="metadata-number"),
        pytest.param(_context(metadata={"auth_token": True}), None, id="metadata-bool"),
        pytest.param(_context(metadata={"auth_token": {"a": "b"}}), None, id="metadata-object"),
        pytest.param(_context(metadata={"auth_token": ["a"]}), None, id="metadata-list"),
        pytest.param(_context(metadata={"auth_token": 7, "authToken": "camel"}), "camel", id="number-keeps-camel"),
        pytest.param(_context(with_call_context=False, metadata={"auth_token": "meta"}), "meta", id="metadata-no-call"),
        pytest.param(
            _context(headers={"authorization": "Bearer head"}, metadata={"auth_token": "meta"}),
            "head",
            id="header-wins-over-metadata",
        ),
        pytest.param(
            _context(headers={"authorization": "Bearer  "}, metadata={"auth_token": "meta"}),
            "meta",
            id="blank-header-falls-through",
        ),
        pytest.param(
            _context(headers={"authorization": "Basic abc"}, metadata={"authToken": "meta"}),
            "meta",
            id="basic-header-falls-through",
        ),
    ],
)
def test_person_token(context, expected):
    assert person_token(context) == expected


# --- No call site may use the service token outside the guarded auth flow --------------------------------------------

_SOURCE = Path(orchestrator_agent.__file__).parent
_ALLOWED = {"auth.py", "mcp_client.py"}
# The token manager's own API: its methods and the private state a caller could read the service token from
_SERVICE_TOKEN_ATTRIBUTES = {"get_token", "refresh_token", "get_auth_headers", "_fetch_token", "_token", "_expires_at"}
_AUTH_MODULE = "orchestrator_agent.auth"


def _imports_the_token_manager(node: ast.AST) -> bool:
    match node:
        case ast.Import(names=names):
            return any(alias.name == _AUTH_MODULE or alias.name.startswith(_AUTH_MODULE + ".") for alias in names)
        case ast.ImportFrom(module=module, names=names, level=level):
            # `from orchestrator_agent import auth`, `from orchestrator_agent.auth import ...`, `from .auth import ...`
            return (
                module == _AUTH_MODULE
                or (module or "").startswith(_AUTH_MODULE + ".")
                or (module == "orchestrator_agent" and any(alias.name == "auth" for alias in names))
                or (level > 0 and (module == "auth" or (module is None and any(a.name == "auth" for a in names))))
                or any(alias.name == "token_manager" for alias in names)
            )
        case _:
            return False


def _uses_the_service_token(node: ast.AST) -> str | None:
    match node:
        case ast.Attribute(attr=attr) if attr in _SERVICE_TOKEN_ATTRIBUTES:
            return f".{attr}"
        case ast.Name(id="token_manager"):
            return "token_manager"
        case _ if _imports_the_token_manager(node):
            return "import of the token manager"
        case _:
            return None


def _service_token_uses(path: Path, root: Path) -> list[str]:
    """Every use of the token manager in ``path``: its methods or state, the name, an import of it (not comments)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        f"{path.relative_to(root)}:{getattr(node, 'lineno', 0)} {what}"
        for node in ast.walk(tree)
        if (what := _uses_the_service_token(node))
    ]


def _bypassing_uses() -> list[str]:
    return [
        use
        for path in sorted(_SOURCE.rglob("*.py"))
        if path.relative_to(_SOURCE).as_posix() not in _ALLOWED
        for use in _service_token_uses(path, _SOURCE)
    ]


def test_no_service_token_call_site_outside_the_guarded_auth_flow():
    assert _bypassing_uses() == []


@pytest.mark.parametrize(
    "source,expected",
    [
        pytest.param("async def go(m):\n    return await m.get_token()\n", ["probe.py:2 .get_token"], id="get_token"),
        pytest.param("x = manager.refresh_token\n", ["probe.py:1 .refresh_token"], id="refresh_token"),
        pytest.param("x = manager.get_auth_headers()\n", ["probe.py:1 .get_auth_headers"], id="get_auth_headers"),
        pytest.param(
            "await token_manager._fetch_token()\n", ["probe.py:1 ._fetch_token", "probe.py:1 token_manager"], id="fetch"
        ),
        pytest.param("x = manager._token\n", ["probe.py:1 ._token"], id="private-token"),
        pytest.param(
            "from orchestrator_agent.auth import token_manager\n",
            ["probe.py:1 import of the token manager"],
            id="from-import",
        ),
        pytest.param(
            "from orchestrator_agent.auth import OAuthTokenManager\n",
            ["probe.py:1 import of the token manager"],
            id="from-import-of-the-module",
        ),
        pytest.param("import orchestrator_agent.auth\n", ["probe.py:1 import of the token manager"], id="import"),
        pytest.param(
            "from orchestrator_agent import auth\n", ["probe.py:1 import of the token manager"], id="from-package"
        ),
        pytest.param("from .auth import token_manager\n", ["probe.py:1 import of the token manager"], id="relative"),
        pytest.param(
            "from orchestrator_agent.mcp_client import token_manager\n",
            ["probe.py:1 import of the token manager"],
            id="reexport",
        ),
        pytest.param(
            '# token_manager.get_token()\nNAME = "token_manager.refresh_token"\n"""token_manager._token"""\n',
            [],
            id="comments-and-strings-are-ignored",
        ),
        pytest.param("from orchestrator_agent.mcp_client import bind_outbound_token\n", [], id="the-guarded-api"),
    ],
)
def test_the_call_site_guard_sees_a_use_and_ignores_comments_and_strings(tmp_path, source, expected):
    probe = tmp_path / "probe.py"
    probe.write_text(source, encoding="utf-8")

    assert _service_token_uses(probe, tmp_path) == expected


# --- Every HTTP client the agent opens to Core authenticates through the guarded auth flow ---------------------------

# The one HTTP client that does not talk to Core: the client-credentials request to the identity provider (``auth.py``),
# which is where the service token comes from.
_NOT_CORE = {"auth.py"}
_HTTP_CLIENTS = {"AsyncClient", "Client"}


def _opens_an_http_client(node: ast.AST) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Name(id="httpx" | "httpx2"), attr=attr)) if attr in _HTTP_CLIENTS:
            return True
        case ast.Call(func=ast.Name(id=name)) if name in _HTTP_CLIENTS:
            return True
        case _:
            return False


def _the_guarded_auth(keyword: ast.keyword) -> bool:
    match keyword:
        case ast.keyword(arg="auth", value=ast.Call(func=ast.Name(id="_ContextVarBearerAuth"))):
            return True
        case _:
            return False


def _http_clients(path: Path, root: Path) -> list[tuple[str, bool]]:
    """Each HTTP client ``path`` opens, as ``<path>:<line>``, and whether its ``auth`` is ``_ContextVarBearerAuth``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        (f"{path.relative_to(root)}:{node.lineno}", any(map(_the_guarded_auth, node.keywords)))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _opens_an_http_client(node)
    ]


def _clients_to_core() -> list[tuple[str, bool]]:
    return [
        client
        for path in sorted(_SOURCE.rglob("*.py"))
        if path.relative_to(_SOURCE).as_posix() not in _NOT_CORE
        for client in _http_clients(path, _SOURCE)
    ]


def test_every_http_client_to_core_authenticates_through_the_guarded_auth_flow():
    clients = _clients_to_core()

    assert [site for site, guarded in clients if not guarded] == []
    # Not vacuous: Core's REST API (exports) and its GraphQL endpoint (relations) are the direct paths there are.
    assert {site.partition(":")[0] for site, _ in clients} == {"core_api.py", "relations.py"}


@pytest.mark.parametrize(
    "source,expected",
    [
        pytest.param("c = httpx.AsyncClient(auth=_ContextVarBearerAuth())\n", [("probe.py:1", True)], id="guarded"),
        pytest.param(
            "c = httpx.AsyncClient(timeout=3, auth=_ContextVarBearerAuth(token))\n",
            [("probe.py:1", True)],
            id="guarded-with-a-token",
        ),
        pytest.param("c = httpx.AsyncClient()\n", [("probe.py:1", False)], id="no-auth"),
        pytest.param("c = httpx.Client(auth=other)\n", [("probe.py:1", False)], id="another-auth"),
        pytest.param("c = AsyncClient(headers=h)\n", [("probe.py:1", False)], id="imported-by-name"),
        pytest.param("c = httpx2.AsyncClient()\n", [("probe.py:1", False)], id="httpx2"),
        pytest.param("c = ControllerClient(url)\n", [], id="not-an-http-client"),
        pytest.param('"httpx.AsyncClient()"\n', [], id="strings-are-ignored"),
    ],
)
def test_the_http_client_guard_sees_each_client_and_its_auth(tmp_path, source, expected):
    probe = tmp_path / "probe.py"
    probe.write_text(source, encoding="utf-8")

    assert _http_clients(probe, tmp_path) == expected
