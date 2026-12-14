"""The form-fill skill and who it calls core as: a refusal for lack of the person's token is never a failed start.

The skill's start is a write to core. Once the service token is forbidden (substrate mode), a call without the person's
token is refused before anything is sent (``mcp_client.NoPersonTokenError``, possibly wrapped by the MCP client). That
refusal must fail the run, as every other call without the person does; any other failure of the start keeps its old
meaning (a failed start, the form closed), in standalone mode and in substrate mode alike.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import pytest

from orchestrator_agent.form_fill.skill import FormFillSkill
from orchestrator_agent.mcp_client import NoPersonTokenError, forbid_service_token_for_runs, is_no_person_token
from orchestrator_agent.state import FormFillSession, FormPhase, SearchState
from orchestrator_agent.tool_names import CREATE_WORKFLOW_TOOL

PAGES = [{"customer_id": "c-1"}]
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
