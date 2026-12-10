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
        pytest.param(_context(headers={"authorization": ""}), None, id="empty-header"),
        pytest.param(_context(headers={}), None, id="no-authorization-header"),
        pytest.param(_context(), None, id="no-headers"),
        pytest.param(_context(with_call_context=False), None, id="no-call-context"),
        pytest.param(_context(metadata={"auth_token": "meta"}), "meta", id="metadata-auth_token"),
        pytest.param(_context(metadata={"authToken": "meta"}), "meta", id="metadata-authToken"),
        pytest.param(_context(metadata={"auth_token": ""}), None, id="blank-metadata"),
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
_SERVICE_TOKEN_CALLS = {"get_token", "refresh_token", "get_auth_headers"}


def _service_token_uses(path: Path, root: Path) -> list[str]:
    """Every attribute access of ``get_token``, ``refresh_token`` or ``get_auth_headers`` in ``path`` (not comments)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        f"{path.relative_to(root)}:{node.lineno} .{node.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in _SERVICE_TOKEN_CALLS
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


def test_the_call_site_guard_sees_a_use_and_ignores_comments_and_strings(tmp_path):
    source = tmp_path / "probe.py"
    source.write_text(
        '# token_manager.get_token()\nNAME = "token_manager.refresh_token"\n\nasync def go(m):\n'
        "    return await m.get_token()\n",
        encoding="utf-8",
    )
    assert _service_token_uses(source, tmp_path) == ["probe.py:5 .get_token"]
