"""The gate app's log line for gate question 3: which issuer a bearer names, and never the token itself."""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import base64
import json
from pathlib import Path
from uuid import uuid4

import pytest
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueueLegacy
from a2a.types import a2a_pb2

from orchestrator_agent.settings import agent_settings
from orchestrator_agent.substrate import gate

SIGNATURE = "c2lnbmF0dXJlLW5vdC1jaGVja2Vk"


def segment(value: object) -> str:
    """A JWT segment: unpadded base64url of the JSON of ``value``."""
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")


def unsigned_jwt(claims: object) -> str:
    return f"{segment({'alg': 'RS256', 'typ': 'JWT'})}.{segment(claims)}.{SIGNATURE}"


PERSON = {
    "iss": "https://idp.example/realms/surf",
    "aud": ["orchestrator", "account"],
    "azp": "librechat",
    "sub": "secret-subject",
    "email": "person@example.org",
}
LONG_ISSUER = "https://" + "a" * 300


@pytest.mark.parametrize(
    ("token", "claims"),
    [
        pytest.param(
            unsigned_jwt(PERSON),
            "iss='https://idp.example/realms/surf' aud=\"['orchestrator', 'account']\" azp='librechat'",
            id="a-persons-jwt",
        ),
        pytest.param(
            unsigned_jwt({"iss": "kagent", "sub": "system:serviceaccount:kagent:controller"}),
            "iss='kagent' aud='' azp=''",
            id="a-platform-jwt-without-aud-or-azp",
        ),
        pytest.param(
            unsigned_jwt({"iss": LONG_ISSUER}), f"iss={LONG_ISSUER[:200]!r} aud='' azp=''", id="a-claim-is-cut-to-200"
        ),
        pytest.param("opaque-access-token", "claims=unreadable", id="a-bearer-that-is-no-jwt"),
        pytest.param(f"a.{segment(['not', 'an', 'object'])}.b", "claims=unreadable", id="a-payload-that-is-no-object"),
        pytest.param("a.%%%not-base64%%%.b", "claims=unreadable", id="garbage-base64"),
        pytest.param(f"a.{base64.urlsafe_b64encode(b'{nope').decode()}.b", "claims=unreadable", id="garbage-json"),
        pytest.param(f"a.{base64.urlsafe_b64encode(bytes([255, 254])).decode()}.b", "claims=unreadable", id="bad-utf8"),
        pytest.param("a.b.c.d", "claims=unreadable", id="four-segments"),
    ],
)
def test_the_header_line_names_the_bearers_issuer_and_never_the_token(token: str, claims: str) -> None:
    line = gate._header_line({"authorization": f"Bearer {token}", "x-user-id": "alice"})

    assert line == f"headers: ['authorization', 'x-user-id'] bearer=True x-user-id='alice' {claims}"
    assert token not in line
    assert SIGNATURE not in line
    assert "secret-subject" not in line and "person@example.org" not in line


@pytest.mark.parametrize(
    "authorization",
    [pytest.param(None, id="no-authorization"), pytest.param("Basic abc", id="another-scheme")],
)
def test_without_a_bearer_no_claims_are_written(authorization: str | None) -> None:
    headers = {"x-user-id": "alice"} | ({"authorization": authorization} if authorization else {})

    line = gate._header_line(headers)

    assert line.endswith("bearer=False x-user-id='alice'")
    assert "abc" not in line


async def test_the_log_file_never_holds_the_token_or_its_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_settings, "SUBSTRATE_DATA_DIR", tmp_path)
    monkeypatch.delenv(gate.PROBE_HOSTS_ENV, raising=False)
    token = unsigned_jwt(PERSON)
    request = a2a_pb2.SendMessageRequest(
        message=a2a_pb2.Message(message_id=str(uuid4()), role=a2a_pb2.ROLE_USER, parts=[a2a_pb2.Part(text="hello")])
    )
    context = RequestContext(
        call_context=ServerCallContext(state={"headers": {"authorization": f"Bearer {token}"}}),
        request=request,
        task_id="task-1",
        context_id="context-1",
    )

    await gate.EchoExecutor().execute(context, EventQueueLegacy())

    log = (tmp_path / "gate" / "log.txt").read_text()
    assert "iss='https://idp.example/realms/surf'" in log
    assert token not in log
    assert SIGNATURE not in log
    assert segment(PERSON) not in log
