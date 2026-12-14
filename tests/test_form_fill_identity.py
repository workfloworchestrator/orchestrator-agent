"""The form-fill skill and who it calls core as: never the service in a person's place, never one person for another.

The skill's start is a write to core. Once the service token is forbidden (substrate mode), a call without the person's
token is refused before anything is sent (``mcp_client.NoPersonTokenError``, possibly wrapped by the MCP client). That
refusal must fail the run, as every other call without the person does; any other failure of the start keeps its old
meaning (a failed start, the form closed), in standalone mode and in substrate mode alike.

Core authorises per person, so its workflow catalogue (which ``start_workflow_form`` checks a key against) is cached
per caller: under a hash of the person's token, briefly, and for a bounded number of callers.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from typing import Any
from uuid import uuid4

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import pytest

from orchestrator_agent import mcp_client
from orchestrator_agent.form_fill.skill import _CATALOGUES as CATALOGUE_LIMIT
from orchestrator_agent.form_fill.skill import _WORKFLOWS_TTL as WORKFLOWS_TTL
from orchestrator_agent.form_fill.skill import FormFillSkill
from orchestrator_agent.mcp_client import (
    SERVICE_CALLER,
    NoPersonTokenError,
    bind_outbound_token,
    forbid_service_token_for_runs,
    is_no_person_token,
)
from orchestrator_agent.state import FormFillSession, FormPhase, SearchState
from orchestrator_agent.tool_names import CREATE_WORKFLOW_TOOL, LIST_WORKFLOWS_TOOL

PAGES = [{"customer_id": "c-1"}]
NOW = "2026-01-01T00:00:00Z"
REFUSED = "no person's token reached the agent; Core is not called as the service"


def _direct() -> Exception:
    return NoPersonTokenError(REFUSED)


def _wrapped_by_fastmcp() -> Exception:
    """As FastMCP raises it: a RuntimeError whose cause is the refusal."""
    wrapped = RuntimeError("Client failed to connect: refused")
    wrapped.__cause__ = NoPersonTokenError(REFUSED)
    return wrapped


def _in_an_exception_group() -> Exception:
    """As a task group re-raises it: the refusal as a member of an exception group, inside a RuntimeError."""
    wrapped = RuntimeError("Client failed to connect")
    wrapped.__cause__ = ExceptionGroup("unhandled errors in a TaskGroup", [NoPersonTokenError(REFUSED)])
    return wrapped


class Core:
    """Core's ``create_workflow`` that fails with ``error`` before anything is created; what it created."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls: list[str] = []

    async def __call__(self, name: str, args: dict[str, Any]) -> Any:
        self.calls.append(name)
        raise self.error


def _confirming() -> tuple[SearchState, FormFillSession]:
    session = FormFillSession(workflow_key="create_sourced", status=FormPhase.CONFIRMING, page_inputs=list(PAGES))
    return SearchState(hitl=True, form_fill=session), session


@pytest.mark.parametrize(
    "refusal",
    [
        pytest.param(_direct, id="as-raised"),
        pytest.param(_wrapped_by_fastmcp, id="wrapped-by-fastmcp"),
        pytest.param(_in_an_exception_group, id="in-an-exception-group"),
    ],
)
async def test_a_start_refused_for_lack_of_a_persons_token_fails_the_run_and_keeps_the_form(
    refusal: Callable[[], Exception],
) -> None:
    forbid_service_token_for_runs()
    state, session = _confirming()
    core = Core(refusal())

    with pytest.raises(Exception) as raised:  # noqa: PT011 - whichever wrapping the refusal arrives in
        await FormFillSkill().start(state, core, approved=True)

    assert is_no_person_token(raised.value), repr(raised.value)
    # Nothing was decided about the form: the run fails, and the turn's memory is not kept.
    assert state.form_fill is session and session.status == FormPhase.CONFIRMING and session.page_inputs == PAGES
    assert core.calls == [CREATE_WORKFLOW_TOOL]  # the one attempt, refused before it left the agent


@pytest.mark.parametrize(
    "forbidden",
    [pytest.param(False, id="standalone"), pytest.param(True, id="service-token-forbidden")],
)
async def test_any_other_failure_of_the_start_is_a_failed_start_and_closes_the_form(forbidden: bool) -> None:
    if forbidden:
        forbid_service_token_for_runs()
    state, session = _confirming()

    told = await FormFillSkill().start(state, Core(RuntimeError("core unreachable")), approved=True)

    assert told == {"status": "failed", "reason": "core unreachable"}
    assert state.form_fill is None and session.status == FormPhase.DONE


# --- core's workflow catalogue, as core shows it to each person ---------------------------------------------------

CATALOGUES = {
    None: ["create_service_port"],
    "token-A": ["create_port", "modify_port"],
    "token-B": ["modify_port"],
}


class CatalogueCore:
    """Core's ``list_workflows``, which answers with what the person calling may see; the token of each call."""

    def __init__(self) -> None:
        self.callers: list[str | None] = []

    async def __call__(self, name: str, args: dict[str, Any]) -> Any:
        assert name == LIST_WORKFLOWS_TOOL
        token = mcp_client._outbound_token.get()
        self.callers.append(token)
        visible = CATALOGUES.get(token, [])
        return [
            {"name": key, "description": key, "target": "CREATE", "workflow_id": str(uuid4()), "created_at": NOW}
            for key in visible
        ]


async def _catalogue(skill: FormFillSkill, core: CatalogueCore, token: str | None) -> dict[str, str]:
    with bind_outbound_token(token):
        return await skill.workflows(core)


@pytest.mark.parametrize(
    ("first", "then", "key"),
    [
        pytest.param("token-A", "token-B", "create_port", id="a-person-then-another"),
        pytest.param("token-A", None, "create_port", id="a-person-then-the-service"),
        pytest.param(None, "token-B", "create_service_port", id="the-service-then-a-person"),
    ],
)
async def test_one_persons_catalogue_never_decides_anothers_key_check(
    first: str | None, then: str | None, key: str
) -> None:
    skill, core = FormFillSkill(), CatalogueCore()

    seen_first = await _catalogue(skill, core, first)
    seen_then = await _catalogue(skill, core, then)

    assert key in seen_first and key not in seen_then  # the key check of ``start_workflow_form``
    assert sorted(seen_then) == sorted(CATALOGUES[then])
    assert core.callers == [first, then]  # each asked core as themselves


async def test_a_persons_catalogue_is_fetched_once_while_it_is_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    skill, core = FormFillSkill(), CatalogueCore()
    clock = [1000.0]
    monkeypatch.setattr("orchestrator_agent.form_fill.skill.time.monotonic", lambda: clock[0])

    first = await _catalogue(skill, core, "token-A")
    again = await _catalogue(skill, core, "token-A")
    clock[0] += WORKFLOWS_TTL
    stale = await _catalogue(skill, core, "token-A")

    assert first == again == stale
    assert core.callers == ["token-A", "token-A"]  # once while fresh, and again once it was not


@pytest.mark.parametrize(
    ("touched", "let_go"),
    [
        pytest.param(False, 0, id="the-oldest-goes"),
        pytest.param(True, 1, id="a-catalogue-just-used-stays"),
    ],
)
async def test_the_catalogues_kept_are_bounded_and_the_least_recently_used_goes(touched: bool, let_go: int) -> None:
    skill, core = FormFillSkill(), CatalogueCore()
    tokens = [f"token-{n}" for n in range(CATALOGUE_LIMIT + 1)]
    [await _catalogue(skill, core, token) for token in tokens[:CATALOGUE_LIMIT]]
    if touched:
        await _catalogue(skill, core, tokens[0])

    await _catalogue(skill, core, tokens[-1])
    kept = set(skill._catalogues)
    asked = len(core.callers)
    await _catalogue(skill, core, tokens[0 if touched else 1])  # kept: served from the cache
    await _catalogue(skill, core, tokens[let_go])  # let go: asked for again

    assert len(kept) == CATALOGUE_LIMIT
    assert kept == {_key(token) for token in tokens} - {_key(tokens[let_go])}
    assert core.callers[asked:] == [tokens[let_go]]


async def test_a_catalogue_is_kept_under_a_hash_of_the_token_never_the_token() -> None:
    skill, core = FormFillSkill(), CatalogueCore()

    await _catalogue(skill, core, "token-A")
    await _catalogue(skill, core, None)

    assert list(skill._catalogues) == [hashlib.sha256(b"token-A").hexdigest(), SERVICE_CALLER]


def _key(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()
