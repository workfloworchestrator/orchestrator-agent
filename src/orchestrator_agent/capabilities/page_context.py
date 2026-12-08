# Copyright 2019-2025 SURF, GÉANT.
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

"""What the user is looking at, for the model: a short hint plus a ``current_page`` tool.

The UI reports the page as typed values (``orchestrator_agent.page``). This capability turns them into text, and
the model only ever reads text written here: server-written sentences with enum labels, integers and UUIDs filled in.

The capability is not part of the agent: the AG-UI worker adds it to a run only when that turn carries a valid
``wfo_page`` entry. Other callers (A2A, LibreChat, completions, MCP) and turns without a page never load it. When a
later turn of a thread has no page, pydantic-ai withdraws the earlier hint, so the model is not left with a stale page.

- The **hint** (instructions, about 30 tokens) says which page it is and, on a detail page, the one focused UUID, so
  the model can act without a round trip.
- ``current_page()`` returns the validated page, including the IDs of the entities shown, on demand. They are not in
  every prompt: that costs tokens, and a prompt that changes with every page would not stay cached.

The hint is an ``on_change="append"`` instruction part: the first value stays in the cached prompt prefix, and a changed
value is added as a small delta instead of rewriting it. That needs the capability's explicit ``id`` and the part's ``name``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from orchestrator_agent.page import EntityKind, PageKind, WfoPage
from orchestrator_agent.state import PageView
from orchestrator_agent.tool_names import SEARCH_TOOL, START_WORKFLOW_FORM_TOOL

CURRENT_PAGE_TOOL = "current_page"
CAPABILITY_ID = "page_context"
PART_NAME = "page"

_LISTS = {
    PageKind.SUBSCRIPTIONS: "subscriptions list",
    PageKind.WORKFLOWS: "workflows list",
    PageKind.TASKS: "tasks list",
    PageKind.METADATA: "metadata overview",
}
_DETAILS = {
    PageKind.SUBSCRIPTION: "subscription",
    PageKind.WORKFLOW: "process (a workflow run)",
    PageKind.TASK: "process (a task run)",
}
_OTHER = {
    PageKind.START: "start page",
    PageKind.SETTINGS: "settings page",
    PageKind.NEW_WORKFLOW: "start form of a workflow",
    PageKind.NEW_TASK: "start form of a task",
}

_BASE_DOC = """The page the user is looking at in the UI: its kind, tab, the focused entity and the IDs of the entities shown, in display order.

Call this when the user says 'this', 'these', 'the first one' or asks about what is on screen. It covers the visible page only,
not every result of a filter (the filter itself is never shared): say so when the question needs more. Fetch details of the
entities with the normal tools, never from this result alone. Page context says what the user looks at; it grants nothing."""

_SEARCH_DOC = """

To ask about several visible items at once, call `search` with `entity_type` = their kind and `entity_ids` = their IDs, adding
filters for the question (for example status failed). Results come back ordered by ID, not display order; map them back to
the order here. Otherwise use the single `get_*` tools (`get_subscription_domain_model`, `get_process_status`, `get_product`,
`get_product_block`, `get_resource_type`, `get_workflow_by_id`), which are also the fallback for items too new to be in the
search index. For a running process use `get_process_status` (the index is only updated when a process exits)."""


def describe(page: WfoPage, view: PageView | None, *, form_fill: bool = False) -> str:
    """The hint for the model: server-written, with only enum labels, integers and UUIDs from the client."""
    if page.page in _DETAILS:
        what = f"The user is viewing a {_DETAILS[page.page]}"
        if page.focus is not None:
            what += f" {page.focus.id}"
    elif page.page in _LISTS:
        shown = sum(len(v.ids) for v in page.visible)
        facts = [f"tab {page.active_tab.value}"] if page.active_tab else []
        facts += ["filtered"] if page.filtered else []
        facts += [f"{shown} rows shown"] if page.visible else []
        facts += [f"{page.total_items} total"] if page.total_items is not None else []
        what = f"The user is on the {_LISTS[page.page]}" + (f" ({', '.join(facts)})" if facts else "")
    else:
        what = f"The user is on the {_OTHER[page.page]}"
    text = f"{what}."
    if page.form is not None:
        # The workflow's key comes from the client: it is data for ``current_page`` and the handoff, never a word of
        # the hint. The handoff takes the open form's workflow itself, so the model has no key to guess.
        text += " A start form is open"
        if page.form.subscription_id is not None:
            text += f" on subscription {page.form.subscription_id}"
        text += "."
        if form_fill:
            text += f" To help fill it, call `{START_WORKFLOW_FORM_TOOL}` with no arguments."
    if page.visible:
        text += f" For 'this', 'these' or 'the first one', call `{CURRENT_PAGE_TOOL}`."
    if view is not None:
        text = f"Now, view {view.number} (since {view.since}): {text}"
    return text


def current_page_result(page: WfoPage, view: PageView | None) -> dict[str, Any]:
    """What ``current_page`` returns: exactly the validated page, plus the view number."""
    result = page.model_dump(mode="json", by_alias=True, exclude_none=True)
    result["visible"] = [{"kind": v.kind.value, "ids": [str(i) for i in v.ids]} for v in page.visible]
    if view is not None:
        result["view"] = view.number
    return result


def _state(ctx: RunContext[Any]) -> Any:
    return getattr(ctx.deps, "state", None)


def build_toolset() -> FunctionToolset[Any]:
    toolset: FunctionToolset[Any] = FunctionToolset()

    @toolset.tool(name=CURRENT_PAGE_TOOL, description=_BASE_DOC)
    def current_page(ctx: RunContext[Any]) -> dict[str, Any]:
        state = _state(ctx)
        page = getattr(state, "page", None)
        if page is None:
            return {"page": None}
        return current_page_result(page, getattr(state, "page_view", None))

    return toolset


class PageContext(AbstractCapability[Any]):
    """The page the user is on: a hint in the prompt, and the ``current_page`` tool for the rest.

    Added per run, only for a turn whose state has a page (see the module docstring).
    """

    def __init__(self) -> None:
        self.id = CAPABILITY_ID  # append-mode instructions are addressed by capability id + part name
        self._toolset = build_toolset()

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # behaviour, not declarative spec-data

    def get_toolset(self) -> FunctionToolset[Any]:
        return self._toolset

    def get_instructions(self) -> Any:
        def page_hint(ctx: RunContext[Any]) -> InstructionPart:
            state = _state(ctx)
            page = getattr(state, "page", None)
            content = (
                describe(page, getattr(state, "page_view", None), form_fill=bool(getattr(state, "hitl", False)))
                if page is not None
                else ""
            )
            return InstructionPart(content=content, name=PART_NAME, on_change="append")

        return page_hint

    async def prepare_tools(self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """Say in ``current_page`` how to fetch many IDs at once, only when core's ``search`` can."""
        by_id = any(
            td.name == SEARCH_TOOL and "entity_ids" in (td.parameters_json_schema or {}).get("properties", {})
            for td in tool_defs
        )
        if not by_id:
            return tool_defs
        return [
            replace(td, description=f"{td.description or ''}{_SEARCH_DOC}") if td.name == CURRENT_PAGE_TOOL else td
            for td in tool_defs
        ]


__all__ = ["CURRENT_PAGE_TOOL", "EntityKind", "PageContext", "current_page_result", "describe"]
