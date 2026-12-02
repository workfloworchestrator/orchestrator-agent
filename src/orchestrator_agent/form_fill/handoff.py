# Copyright 2019-2026 SURF, GÉANT.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The model's handoff to the form-fill skill.

Deciding *that* a message asks to start a workflow, and *which* one, is a judgment call; the model makes
it by calling ``start_workflow_form`` with the key it picked from ``list_workflows``. The tool checks the
key against core's catalogue — a key that is not there is a tool retry, so the model corrects itself — and
only marks the session as opening; it never touches the form. On the model request that follows, the
capability lets the skill walk the first pages (``FormFillSkill.open``) and its first stop replaces the
model's text. From then on the form is the human's: their responses to its stops continue it.

A form needs a caller that can show a human its stops (kagent's human-in-the-loop extension over A2A, or
LibreChat's ask-user tool over chat completions). For any other caller the tool opens nothing and says
so, for the model to relay.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.ui import StateDeps

from orchestrator_agent.form_fill.skill import CallTool, FormFillSkill
from orchestrator_agent.state import SUBSCRIPTION_ID, FormFillSession, SearchState
from orchestrator_agent.tool_names import START_WORKFLOW_FORM_TOOL

FormDeps = StateDeps[SearchState]

# What the model is told when the caller cannot show a human the form's stops.
NO_HITL = (
    "No form was opened: workflow forms are filled by a person through human-in-the-loop prompts (kagent's "
    "HITL extension, or LibreChat's ask-user tool), and this caller did not enable them. Tell the caller so; "
    "do not ask for form values."
)


def build_handoff_toolset(
    skill: FormFillSkill, call_core: Callable[[RunContext[FormDeps]], CallTool]
) -> FunctionToolset[FormDeps]:
    """The ``start_workflow_form`` tool, checking the key against core's catalogue (through ``skill``).

    ``call_core`` gives how to call core in a run: over that run's own MCP session.
    """
    toolset: FunctionToolset[FormDeps] = FunctionToolset()

    @toolset.tool(name=START_WORKFLOW_FORM_TOOL)
    async def start_workflow_form(
        ctx: RunContext[FormDeps], workflow_key: str | None = None, subscription_id: str | None = None
    ) -> str:
        """Start the input form of a workflow for the caller's request.

        When the caller has a workflow's start form open in the UI and wants help with it, call this with NO
        arguments: the form on their screen is used. Otherwise pick ``workflow_key`` from ``list_workflows`` —
        exactly as listed — by target (create / modify / terminate) and the kind of thing the caller names;
        every value the workflow needs is asked by the form itself, never by you. For a workflow on an existing
        subscription pass its ``subscription_id`` (from the request or earlier in the conversation). The
        form-fill skill then takes over: it shows the
        user the form's questions and the start to approve, and starts the workflow. Its message replaces
        your answer, so after calling this reply with one short line and nothing else.
        """
        state = ctx.deps.state
        if not state.hitl:
            return NO_HITL
        form = state.page.form if state.page is not None else None
        if workflow_key is None and form is not None:  # the form the caller has open: what the UI reported, validated
            workflow_key = form.workflow
            subscription_id = subscription_id or (str(form.subscription_id) if form.subscription_id else None)
        if workflow_key is None:
            raise ModelRetry("Pass a workflow_key, exactly as list_workflows returns it: no start form is open.")
        if workflow_key not in await skill.workflows(call_core(ctx)):
            raise ModelRetry(f"Unknown workflow key {workflow_key!r}: pass a key exactly as list_workflows returns it.")
        state.form_fill = FormFillSession(
            workflow_key=workflow_key,
            status="opening",
            values={SUBSCRIPTION_ID: subscription_id} if subscription_id else {},
        )
        return f"Form for `{workflow_key}` opened; the form-fill skill shows it to the user from here."

    return toolset


__all__ = ["FormDeps", "build_handoff_toolset"]
