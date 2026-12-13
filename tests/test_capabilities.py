"""Tests for the capabilities layer: history trimming and MCP-result artifact mapping."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ModelRequest, ToolCallPart, ToolReturn, UserPromptPart
from pydantic_ai.tools import ToolDefinition

from orchestrator_agent.artifacts import (
    DataArtifact,
    ExportArtifact,
    QueryArtifact,
    RenderedBlock,
)
from orchestrator_agent.capabilities.behavior import PluginCapability
from orchestrator_agent.capabilities.behavior.artifacts import data_artifact, export_artifact, query_artifact
from orchestrator_agent.capabilities.hooks import (
    DeferredToolGate,
    FilterPathGuard,
    WriteToolGate,
    build_capabilities,
    trim_history,
)
from orchestrator_agent.capabilities.spec import PluginSpec
from orchestrator_agent.rendering.charts import aggregate_to_chart, aggregate_to_mermaid
from orchestrator_agent.rendering.tables import aggregate_to_markdown, search_to_markdown
from orchestrator_agent.settings import AgentSettings, agent_settings
from orchestrator_agent.tool_names import (
    AGGREGATE_TOOL,
    CREATE_WORKFLOW_TOOL,
    DISCOVER_FILTER_PATHS_TOOL,
    EXPORT_QUERY_TOOL,
    RESOLVE_ENTITY_TOOL,
    SEARCH_TOOL,
)


def _artifact_for(tool: str, result, args=None):
    """Dispatch a tool result to its plugin's artifact builder — mirrors the behavior classes.

    The real per-tool mapping now lives in ``behavior/artifacts.py`` (one builder per artifact type);
    this helper keeps the mapping assertions below tool-keyed and exercises those builders directly.
    ``args`` are the arguments the model called the tool with.
    """
    payload = result.return_value if isinstance(result, ToolReturn) else result
    call_args = args if args is not None else {}
    if tool in (SEARCH_TOOL, AGGREGATE_TOOL):
        return query_artifact(tool, call_args, payload)
    if tool == EXPORT_QUERY_TOOL:
        return export_artifact(tool, call_args, payload)
    if tool == RESOLVE_ENTITY_TOOL:
        return data_artifact(tool, call_args, payload)
    return None


class TestTrimHistory:
    def test_long_history_trimmed_to_window(self):
        msgs = [ModelRequest(parts=[UserPromptPart(content=str(i))]) for i in range(100)]
        trimmed = trim_history(msgs)
        assert len(trimmed) < len(msgs)
        # Most recent message is preserved.
        assert trimmed[-1] is msgs[-1]

    def test_leading_instructions_preserved(self):
        head = ModelRequest(parts=[UserPromptPart(content="start")], instructions="SYSTEM PROMPT")
        msgs = [head] + [ModelRequest(parts=[UserPromptPart(content=str(i))]) for i in range(100)]
        trimmed = trim_history(msgs)
        assert trimmed[0] is head


class TestPluginCapabilityBehavior:
    """The PluginCapability hook: ownership filtering + artifact attach via after_tool_execute."""

    # tools: are constant NAMES (as in frontmatter); the capability resolves them to live names.
    SPEC = PluginSpec(
        id="search", description="d", instructions="# Searching", defer_loading=False, tools=["SEARCH_TOOL"]
    )
    CAP = PluginCapability(SPEC, query_artifact)
    SEARCH_DEF = ToolDefinition(name=SEARCH_TOOL, parameters_json_schema={"properties": {}})
    OTHER_DEF = ToolDefinition(name=EXPORT_QUERY_TOOL, parameters_json_schema={"properties": {}})

    async def _run(self, tool_def, result):
        return await self.CAP.after_tool_execute(
            SimpleNamespace(),
            call=ToolCallPart(tool_name=tool_def.name, args={}),
            tool_def=tool_def,
            args={},
            result=result,
        )

    def test_instructions_and_identity_from_spec(self):
        assert self.CAP.id == "search"
        assert self.CAP.get_instructions() == "# Searching"
        assert self.CAP.defer_loading is False

    def test_owned_tools_resolved_to_live_names(self):
        # The ownership filter compares against live tool names; SEARCH_TOOL -> "search".
        assert self.CAP._tools == {SEARCH_TOOL}

    async def test_owned_tool_result_gets_artifact_metadata(self):
        out = await self._run(self.SEARCH_DEF, {"query_id": "q-1", "returned": 2, "results": []})
        assert isinstance(out, ToolReturn)
        assert isinstance(out.metadata, QueryArtifact)
        assert out.metadata.query_id == "q-1"

    async def test_unowned_tool_result_passes_through_untouched(self):
        # export is not in this plugin's tools — the hook must not touch its result.
        payload = {"query_id": "q-4", "download_path": "/x"}
        assert await self._run(self.OTHER_DEF, payload) is payload

    async def test_real_loaded_search_plugin_attaches_artifact(self):
        # Regression: frontmatter `tools:` are constant names; the capability must resolve them to
        # live names, else a real loaded plugin silently never attaches artifacts.
        from orchestrator_agent.capabilities.behavior import build_plugin_capability
        from orchestrator_agent.capabilities.loader import load_plugin_specs

        spec = {s.id: s for s in load_plugin_specs()}["search"]
        cap = build_plugin_capability(spec)  # selected by `artifact: query` declaration
        out = await cap.after_tool_execute(
            SimpleNamespace(),
            call=ToolCallPart(tool_name=SEARCH_TOOL, args={}),
            tool_def=ToolDefinition(name=SEARCH_TOOL, parameters_json_schema={"properties": {}}),
            args={},
            result={"query_id": "q-real", "returned": 1, "results": []},
        )
        assert isinstance(out, ToolReturn)
        assert isinstance(out.metadata, QueryArtifact)

    @pytest.mark.parametrize(
        ("args", "block_type"),
        [
            pytest.param({"group_by": ["status"]}, "markdown", id="no-chart-asked"),
            pytest.param({"group_by": ["status"], "visualization_type": "pie"}, "mermaid", id="chart-asked"),
        ],
    )
    async def test_real_loaded_aggregate_plugin_charts_only_on_request(self, args, block_type):
        from orchestrator_agent.capabilities.behavior import build_plugin_capability
        from orchestrator_agent.capabilities.loader import load_plugin_specs

        cap = build_plugin_capability({s.id: s for s in load_plugin_specs()}["aggregate"])
        result = {
            "query_id": "q-agg",
            "total_results": 2,
            "visualization": "pie",
            "results": [
                {"group_values": {"status": "active"}, "aggregations": {"count": 7}},
                {"group_values": {"status": "terminated"}, "aggregations": {"count": 2}},
            ],
        }
        out = await cap.after_tool_execute(
            SimpleNamespace(),
            call=ToolCallPart(tool_name=AGGREGATE_TOOL, args=args),
            tool_def=ToolDefinition(name=AGGREGATE_TOOL, parameters_json_schema={"properties": {}}),
            args=args,
            result=result,
        )
        assert isinstance(out.metadata, QueryArtifact)
        assert out.metadata.rendered_block.type == block_type


class TestArtifactDeclaration:
    """build_plugin_capability selects an artifact builder by the frontmatter `artifact:` declaration."""

    def test_artifact_plugin_is_a_plugin_capability(self):
        from orchestrator_agent.capabilities.behavior import build_plugin_capability

        cap = build_plugin_capability(
            PluginSpec(id="x", description="d", instructions="i", defer_loading=False, artifact="query")
        )
        assert isinstance(cap, PluginCapability)

    def test_no_artifact_is_instructions_only(self):
        from pydantic_ai.capabilities import Capability

        from orchestrator_agent.capabilities.behavior import build_plugin_capability

        cap = build_plugin_capability(PluginSpec(id="z", description="d", instructions="i", defer_loading=False))
        assert isinstance(cap, Capability)
        assert not isinstance(cap, PluginCapability)

    def test_unknown_artifact_rejected_at_validation(self):
        # `artifact` is typed as ArtifactType — a bad value fails when the spec is built.
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PluginSpec(id="z", description="d", instructions="i", defer_loading=False, artifact="bogus")

    @pytest.mark.parametrize(
        "artifact, tool, payload, expected",
        [
            ("query", SEARCH_TOOL, {"query_id": "q", "returned": 1, "results": []}, QueryArtifact),
            ("data", RESOLVE_ENTITY_TOOL, {"entity_id": "e", "entity_type": "SUBSCRIPTION"}, DataArtifact),
            ("export", EXPORT_QUERY_TOOL, {"query_id": "q", "download_path": "/x"}, ExportArtifact),
        ],
    )
    async def test_declared_binding_attaches_right_artifact_end_to_end(self, artifact, tool, payload, expected):
        # Drives the real artifact: -> class -> builder path (not the test's _artifact_for helper),
        # so a mis-bound ARTIFACT_BEHAVIORS or broken artifact() method would fail here.
        from orchestrator_agent.capabilities.behavior import build_plugin_capability

        tool_const = {
            SEARCH_TOOL: "SEARCH_TOOL",
            RESOLVE_ENTITY_TOOL: "RESOLVE_ENTITY_TOOL",
            EXPORT_QUERY_TOOL: "EXPORT_QUERY_TOOL",
        }[tool]
        cap = build_plugin_capability(
            PluginSpec(
                id="p", description="d", instructions="i", defer_loading=False, tools=[tool_const], artifact=artifact
            )
        )
        out = await cap.after_tool_execute(
            SimpleNamespace(),
            call=ToolCallPart(tool_name=tool, args={}),
            tool_def=ToolDefinition(name=tool, parameters_json_schema={"properties": {}}),
            args={},
            result=payload,
        )
        assert isinstance(out, ToolReturn)
        assert isinstance(out.metadata, expected)

    def test_an_export_reaches_the_model_without_the_link_and_with_the_note(self):
        # Core's export reply carries the link and asks the model to pass it on; the client shows the download
        # beside the step instead, so the model reads neither and is told not to write a link.
        from orchestrator_agent.capabilities.behavior.base import _attach_artifact

        reply = {"query_id": "q", "download_path": "/x", "message": "Export ready. Provide this link to the user."}
        out = _attach_artifact(reply, ExportArtifact(description="d", query_id="q", download_url="/x"))
        assert out.return_value == {"query_id": "q"}
        assert "Never write a URL or a link" in out.content


class TestDeferredToolGate:
    """The gate hides a deferred plugin's owned tools until its capability is loaded."""

    DEFERRED_SEARCH = PluginSpec(
        id="search", description="d", instructions="i", tools=["SEARCH_TOOL"], defer_loading=True
    )
    ALWAYS_AGG = PluginSpec(
        id="aggregate", description="d", instructions="i", defer_loading=False, tools=["AGGREGATE_TOOL"]
    )
    GATE = DeferredToolGate([DEFERRED_SEARCH, ALWAYS_AGG])
    DEFS = [ToolDefinition(name=n) for n in (SEARCH_TOOL, AGGREGATE_TOOL, DISCOVER_FILTER_PATHS_TOOL)]

    async def _names(self, loaded):
        ctx = SimpleNamespace(loaded_capability_ids=set(loaded))
        return {t.name for t in await self.GATE.prepare_tools(ctx, list(self.DEFS))}

    async def test_deferred_tool_hidden_until_loaded(self):
        assert SEARCH_TOOL not in await self._names(loaded=[])
        assert SEARCH_TOOL in await self._names(loaded=["search"])

    async def test_always_on_and_unowned_tools_never_hidden(self):
        names = await self._names(loaded=[])
        assert AGGREGATE_TOOL in names  # always-on plugin's tool
        assert DISCOVER_FILTER_PATHS_TOOL in names  # owned by no plugin (base)

    async def test_no_deferred_plugins_is_passthrough(self):
        gate = DeferredToolGate([self.ALWAYS_AGG])
        ctx = SimpleNamespace(loaded_capability_ids=set())
        out = await gate.prepare_tools(ctx, list(self.DEFS))
        assert out == self.DEFS

    async def test_two_deferred_plugins_reveal_independently(self):
        deferred_agg = PluginSpec(
            id="aggregate", description="d", instructions="i", tools=["AGGREGATE_TOOL"], defer_loading=True
        )
        gate = DeferredToolGate([self.DEFERRED_SEARCH, deferred_agg])
        ctx = SimpleNamespace(loaded_capability_ids={"search"})  # only search loaded
        names = {t.name for t in await gate.prepare_tools(ctx, list(self.DEFS))}
        assert SEARCH_TOOL in names  # loaded
        assert AGGREGATE_TOOL not in names  # still deferred-unloaded

    async def test_tool_shared_with_always_on_owner_is_never_hidden(self):
        # A tool owned by both a deferred and an always-on plugin stays visible (always-on wins).
        deferred_dup = PluginSpec(
            id="search", description="d", instructions="i", tools=["AGGREGATE_TOOL"], defer_loading=True
        )
        gate = DeferredToolGate([deferred_dup, self.ALWAYS_AGG])  # both own AGGREGATE_TOOL
        ctx = SimpleNamespace(loaded_capability_ids=set())
        names = {t.name for t in await gate.prepare_tools(ctx, list(self.DEFS))}
        assert AGGREGATE_TOOL in names


class TestWriteToolGate:
    """Core's write tools never reach the model; the form-fill skill is the only writer."""

    DEFS = [
        ToolDefinition(name=n)
        for n in (SEARCH_TOOL, CREATE_WORKFLOW_TOOL, "resume_workflow_process", "abort_workflow_process")
    ]

    async def test_write_tools_hidden_read_tools_kept(self):
        names = {t.name for t in await WriteToolGate().prepare_tools(SimpleNamespace(), list(self.DEFS))}
        assert names == {SEARCH_TOOL}

    def test_the_gate_and_the_handoff_plugin_come_with_the_form_fill_skill_only(self):
        def parts(capabilities):
            gated = any(isinstance(c, WriteToolGate) for c in capabilities)
            return gated, {getattr(c, "id", None) for c in capabilities}

        gated, ids = parts(build_capabilities(form_fill=True))
        assert gated and "workflow" in ids
        # Without the skill (MCP, AG-UI) the agent is what it was: no handoff to a tool that is not there.
        gated, ids = parts(build_capabilities())
        assert not gated and "workflow" not in ids and "search" in ids


class TestArtifactMapping:
    def test_search_maps_to_query_artifact(self):
        # search returns `returned` + `search_type`, no `visualization` (matches live core schema).
        result = {"query_id": "q-1", "returned": 42, "results": [], "search_type": "fuzzy"}
        artifact = _artifact_for(SEARCH_TOOL, result)
        assert isinstance(artifact, QueryArtifact)
        assert artifact.query_id == "q-1"
        assert artifact.total_results == 42
        assert artifact.search_type == "fuzzy"

    def test_search_total_falls_back_to_result_count(self):
        result = {"query_id": "q-2", "results": [1, 2, 3]}
        artifact = _artifact_for(SEARCH_TOOL, result)
        assert isinstance(artifact, QueryArtifact)
        assert artifact.total_results == 3

    def test_aggregate_maps_to_query_artifact(self):
        # aggregate returns `total_results` + a string `visualization` hint (live core schema).
        result = {"query_id": "q-3", "total_results": 1, "visualization": "table", "results": [{"k": 1}]}
        artifact = _artifact_for(AGGREGATE_TOOL, result)
        assert isinstance(artifact, QueryArtifact)
        assert artifact.query_id == "q-3"
        assert artifact.total_results == 1
        assert artifact.visualization_type.type == "table"

    def test_export_maps_to_export_artifact(self):
        # export_query returns `download_path` (live core schema).
        result = {"query_id": "q-4", "download_path": "/api/search/queries/q-4/export"}
        artifact = _artifact_for(EXPORT_QUERY_TOOL, result)
        assert isinstance(artifact, ExportArtifact)
        assert artifact.download_url == "/api/search/queries/q-4/export"

    def test_entity_maps_to_data_artifact(self):
        result = {"entity_id": "e-1", "entity_type": "SUBSCRIPTION", "name": "x"}
        artifact = _artifact_for(RESOLVE_ENTITY_TOOL, result)
        assert isinstance(artifact, DataArtifact)
        assert artifact.entity_id == "e-1"
        assert artifact.entity_type == "SUBSCRIPTION"

    @pytest.mark.parametrize(
        "tool, result",
        [
            (DISCOVER_FILTER_PATHS_TOOL, {"paths": []}),  # setup tool — no artifact
            (SEARCH_TOOL, {"results": []}),  # missing query_id
            (EXPORT_QUERY_TOOL, {"query_id": "q"}),  # missing download_url
            (RESOLVE_ENTITY_TOOL, {"candidates": []}),  # ambiguous resolve, no concrete entity
            (SEARCH_TOOL, "not-a-dict"),
        ],
    )
    def test_no_artifact_cases(self, tool, result):
        assert _artifact_for(tool, result) is None

    def test_unwraps_tool_return(self):
        result = ToolReturn(return_value={"query_id": "q-9", "total": 1})
        artifact = _artifact_for(SEARCH_TOOL, result)
        assert isinstance(artifact, QueryArtifact)
        assert artifact.query_id == "q-9"


class TestAggregateChart:
    """Deterministic Mermaid rendering of grouped aggregations (charts.aggregate_to_mermaid)."""

    # Core's `visualization` hint is one of pie/line/table; when a chart was asked for, a "table" hint
    # on a grouped result still renders (default xychart bar).
    GROUPED = {
        "visualization": "table",
        "results": [
            {"group_values": {"status": "active"}, "aggregations": {"count": 7}},
            {"group_values": {"status": "inactive"}, "aggregations": {"count": 2}},
        ],
    }

    def test_grouped_table_hint_renders_xychart_bar(self):
        # Raw Mermaid source (no fence — that's RenderedBlock.to_markdown's job).
        chart = aggregate_to_mermaid(self.GROUPED)
        assert chart.startswith("xychart-beta")
        assert 'x-axis ["active", "inactive"]' in chart
        assert "bar [7, 2]" in chart

    def test_visualization_value_selects_chart_type(self):
        # core echoes the LLM-chosen visualization_type into `visualization`: pie/line/bar.
        pie = aggregate_to_mermaid({**self.GROUPED, "visualization": "pie"})
        assert pie.startswith("pie title")
        assert '"active" : 7' in pie
        line = aggregate_to_mermaid({**self.GROUPED, "visualization": "line"})
        assert "line [7, 2]" in line
        bar = aggregate_to_mermaid({**self.GROUPED, "visualization": "bar"})
        assert bar.startswith("xychart-beta")
        assert "bar [7, 2]" in bar

    def test_scalar_aggregate_has_no_chart(self):
        # No group_values -> a single number -> nothing to chart.
        scalar = {"visualization": "table", "results": [{"group_values": {}, "aggregations": {"count": 7}}]}
        assert aggregate_to_mermaid(scalar) is None

    @pytest.mark.parametrize("payload", [{}, {"results": []}, {"results": "x"}, "nope"])
    def test_non_chartable_inputs_return_none(self, payload):
        assert aggregate_to_mermaid(payload) is None

    def test_rendered_block_to_markdown_fences_only_mermaid(self):
        assert RenderedBlock(type="mermaid", content="pie\n  x : 1").to_markdown() == "```mermaid\npie\n  x : 1\n```"
        assert RenderedBlock(type="markdown", content="| a |\n| - |").to_markdown() == "| a |\n| - |"

    def test_grouped_aggregate_is_a_table_unless_a_chart_was_asked_for(self):
        # Core fills `visualization` from its own heuristic even when nobody asked for a chart, so the
        # hint alone is not a request: without `visualization_type` in the call, the result is a table.
        payload = {"query_id": "q-agg", "total_results": 2, **self.GROUPED, "visualization": "bar"}
        artifact = _artifact_for(AGGREGATE_TOOL, payload, args={"group_by": ["status"]})
        assert artifact.query_id == "q-agg"  # still a QueryArtifact (export keeps working)
        assert artifact.rendered_block is not None
        assert artifact.rendered_block.type == "markdown"
        assert artifact.rendered_block.content == aggregate_to_markdown(payload)
        assert artifact.chart is None

    @pytest.mark.parametrize("kind", ["bar", "pie", "line"])
    def test_grouped_aggregate_is_charted_when_the_call_asks_for_a_chart(self, kind):
        payload = {"query_id": "q-agg", "total_results": 2, **self.GROUPED, "visualization": kind}
        artifact = _artifact_for(AGGREGATE_TOOL, payload, args={"visualization_type": kind})
        assert artifact.rendered_block is not None
        assert artifact.rendered_block.type == "mermaid"
        assert artifact.rendered_block.content == aggregate_to_mermaid(payload)
        # The same chart as data, for a client that draws it itself (the popup).
        assert artifact.chart is not None
        assert artifact.chart.kind == kind
        assert artifact.chart.title == "count by status"
        assert [(p.label, p.value) for p in artifact.chart.points] == [("active", 7), ("inactive", 2)]

    @pytest.mark.parametrize(
        "args",
        [
            pytest.param({"visualization_type": None}, id="explicit-none"),
            pytest.param("not-a-dict", id="unparsed-args"),
        ],
    )
    def test_no_chart_request_without_a_chart_type(self, args):
        payload = {"query_id": "q-agg", "total_results": 2, **self.GROUPED}
        artifact = _artifact_for(AGGREGATE_TOOL, payload, args=args)
        assert artifact.rendered_block is not None
        assert artifact.rendered_block.type == "markdown"

    def test_chart_data_keeps_the_visualization_hint_and_the_metric(self):
        line = aggregate_to_chart({**self.GROUPED, "visualization": "line"})
        assert line is not None and line.kind == "line" and line.metric == "count"
        pie = aggregate_to_chart({**self.GROUPED, "visualization": "pie"})
        assert pie is not None and pie.kind == "pie"
        assert aggregate_to_chart({"results": []}) is None

    @pytest.mark.parametrize(
        ("aggregations", "metric", "values"),
        [
            pytest.param(
                [{"count": 4, "count_cumulative": 4}, {"count": 3, "count_cumulative": 7}],
                "count_cumulative",
                [4, 7],
                id="count",
            ),
            pytest.param(
                [{"sum_gb": 10, "sum_gb_cumulative": 10}, {"sum_gb": 5, "sum_gb_cumulative": 15}],
                "sum_gb_cumulative",
                [10, 15],
                id="sum",
            ),
            pytest.param(
                [
                    {"avg_gb": 2, "count": 4, "count_cumulative": 4},
                    {"avg_gb": 3, "count": 3, "count_cumulative": 7},
                ],
                "count_cumulative",
                [4, 7],
                id="several-aggregations-prefers-a-cumulative-count",
            ),
        ],
    )
    def test_cumulative_request_plots_the_running_total_not_the_per_bucket_value(self, aggregations, metric, values):
        # With ``cumulative=True`` core returns the per-bucket aggregation *and* its ``<name>_cumulative`` running
        # total on every row. The caller asked for the running total, so that is the series that is drawn.
        payload = {
            "visualization": "line",
            "results": [
                {"group_values": {"start_date": year}, "aggregations": aggs}
                for year, aggs in zip(("2025", "2026"), aggregations, strict=True)
            ],
        }
        chart = aggregate_to_chart(payload)
        assert chart is not None
        assert chart.metric == metric
        assert [p.value for p in chart.points] == values
        assert f"line [{', '.join(map(str, values))}]" in (aggregate_to_mermaid(payload) or "")

    @pytest.mark.parametrize(
        "row",
        [
            pytest.param({"group_values": {"status": "active"}, "aggregations": {}}, id="empty-aggregations"),
            pytest.param({"group_values": {"status": "active"}}, id="no-aggregations"),
        ],
    )
    def test_buckets_without_any_aggregation_leave_nothing_to_chart(self, row):
        assert aggregate_to_chart({"results": [row]}) is None

    def test_artifact_for_scalar_aggregate_stays_query_artifact(self):
        payload = {
            "query_id": "q-1",
            "total_results": 7,
            "visualization": "table",
            "results": [{"group_values": {}, "aggregations": {"count": 7}}],
        }
        artifact = _artifact_for(AGGREGATE_TOOL, payload)
        assert isinstance(artifact, QueryArtifact)
        assert artifact.rendered_block is None


class TestAggregateTable:
    """Deterministic Markdown table for grouped aggregations (tables.aggregate_to_markdown)."""

    @pytest.mark.parametrize(
        ("results", "expected"),
        [
            pytest.param(
                [
                    {"group_values": {"customer": "TNO"}, "aggregations": {"count": 12}},
                    {"group_values": {"customer": "TU Delft"}, "aggregations": {"count": 3}},
                ],
                "| customer | count |\n| --- | --- |\n| TNO | 12 |\n| TU Delft | 3 |\n| **Total** | 15 |",
                id="count-total",
            ),
            pytest.param(
                [
                    {"group_values": {"status": "active"}, "aggregations": {"sum_bandwidth": 100, "avg_bandwidth": 50}},
                    {"group_values": {"status": "initial"}, "aggregations": {"sum_bandwidth": 20, "avg_bandwidth": 10}},
                ],
                "| status | sum_bandwidth | avg_bandwidth |\n"
                "| --- | --- | --- |\n"
                "| active | 100 | 50 |\n"
                "| initial | 20 | 10 |\n"
                "| **Total** | 120 |  |",
                id="sum-total-avg-left-empty",
            ),
            pytest.param(
                [
                    {"group_values": {"customer": "TNO", "node": "a"}, "aggregations": {"count": 12}},
                    {"group_values": {"customer": "TU Delft", "node": "b"}, "aggregations": {"count": 3}},
                ],
                "| customer | node | count |\n"
                "| --- | --- | --- |\n"
                "| TNO | a | 12 |\n"
                "| TU Delft | b | 3 |\n"
                "| **Total** |  | 15 |",
                id="multi-key-total-in-first-key-column-only",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"count": 0.1, "sum_x": 1.5}},
                    {"group_values": {"k": "b"}, "aggregations": {"count": 0.2, "sum_x": 2.25}},
                ],
                "| k | count | sum_x |\n| --- | --- | --- |\n| a | 0.1 | 1.5 |\n| b | 0.2 | 2.25 |\n| **Total** | 0.3 | 3.75 |",
                id="floats-without-binary-noise",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"count": 4}},
                    {"group_values": {"k": "b"}, "aggregations": {"count": "n/a"}},
                    {"group_values": {"k": "c"}, "aggregations": {"count": None}},
                    {"group_values": {"k": "d"}, "aggregations": {"count": True}},
                ],
                "| k | count |\n| --- | --- |\n| a | 4 |\n| b | n/a |\n| c |  |\n| d | True |\n| **Total** | 4 |",
                id="non-numeric-cells-count-as-zero",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"Count": 1, "SUM_Speed": 2}},
                    {"group_values": {"k": "b"}, "aggregations": {"Count": 3, "SUM_Speed": 4}},
                ],
                "| k | Count | SUM_Speed |\n| --- | --- | --- |\n| a | 1 | 2 |\n| b | 3 | 4 |\n| **Total** | 4 | 6 |",
                id="additive-names-are-case-insensitive",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"count": 1, "COUNT_DISTINCT_customer": 2}},
                    {"group_values": {"k": "b"}, "aggregations": {"count": 3, "COUNT_DISTINCT_customer": 4}},
                ],
                "| k | count | COUNT_DISTINCT_customer |\n| --- | --- | --- |\n| a | 1 | 2 |\n| b | 3 | 4 |\n| **Total** | 4 |  |",
                id="distinct-counts-are-not-summed",
            ),
            pytest.param(
                [
                    {"group_values": {"year": "2025"}, "aggregations": {"count": 4, "count_cumulative": 4}},
                    {"group_values": {"year": "2026"}, "aggregations": {"count": 3, "count_cumulative": 7}},
                ],
                "| year | count | count_cumulative |\n| --- | --- | --- |\n| 2025 | 4 | 4 |\n| 2026 | 3 | 7 |\n"
                "| **Total** | 7 |  |",
                id="running-totals-are-not-summed",
            ),
        ],
    )
    def test_additive_aggregations_get_a_totals_row(self, results, expected):
        assert aggregate_to_markdown({"results": results}) == expected

    @pytest.mark.parametrize(
        ("results", "expected"),
        [
            pytest.param(
                [{"group_values": {"customer": "TNO"}, "aggregations": {"count": 12}}],
                "| customer | count |\n| --- | --- |\n| TNO | 12 |",
                id="single-bucket",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"min_speed": 1, "max_speed": 5}},
                    {"group_values": {"k": "b"}, "aggregations": {"min_speed": 2, "max_speed": 9}},
                ],
                "| k | min_speed | max_speed |\n| --- | --- | --- |\n| a | 1 | 5 |\n| b | 2 | 9 |",
                id="min-max-only",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"avg_speed": 1}},
                    {"group_values": {"k": "b"}, "aggregations": {"avg_speed": 2}},
                ],
                "| k | avg_speed |\n| --- | --- |\n| a | 1 |\n| b | 2 |",
                id="avg-only",
            ),
            pytest.param(
                [
                    {"group_values": {"k": "a"}, "aggregations": {"count_distinct": 2}},
                    {"group_values": {"k": "b"}, "aggregations": {"count_distinct": 4}},
                ],
                "| k | count_distinct |\n| --- | --- |\n| a | 2 |\n| b | 4 |",
                id="distinct-count-only",
            ),
        ],
    )
    def test_no_totals_row_when_nothing_adds_up(self, results, expected):
        assert aggregate_to_markdown({"results": results}) == expected

    def test_every_row_is_kept(self):
        # Grouping is the uncapped way to list a population; a table that drops rows would be wrong.
        rows = [{"group_values": {"n": f"node-{i}"}, "aggregations": {"count": i}} for i in range(500)]
        table = aggregate_to_markdown({"results": rows})
        assert table is not None
        assert table.count("\n") == 502  # header + separator + 500 rows + totals row
        assert table.endswith(f"| **Total** | {sum(range(500))} |")

    def test_cells_cannot_break_the_row(self):
        payload = {"results": [{"group_values": {"name": "a|b\nc"}, "aggregations": {"count": 1}}]}
        assert "| a\\|b c | 1 |" in aggregate_to_markdown(payload)

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param({"results": [{"group_values": {}, "aggregations": {"count": 7}}]}, id="scalar"),
            pytest.param({"results": []}, id="no-rows"),
            pytest.param({}, id="no-results"),
            pytest.param("nope", id="not-a-dict"),
        ],
    )
    def test_nothing_to_tabulate_returns_none(self, payload):
        assert aggregate_to_markdown(payload) is None


class TestSearchTable:
    """Deterministic Markdown table for search results (tables.search_to_markdown)."""

    RESULTS = {
        "query_id": "q-s",
        "returned": 2,
        "results": [
            {"entity_id": "11111111-aaaa", "entity_type": "SUBSCRIPTION", "title": "Node Access X", "score": 0.9},
            {"entity_id": "22222222-bbbb", "entity_type": "SUBSCRIPTION", "title": "IRB SP Y", "score": 0.8},
        ],
    }

    def test_renders_title_and_id_columns(self):
        md = search_to_markdown(self.RESULTS)
        assert "| Title | ID |" in md
        assert "| Node Access X | 11111111-aaaa |" in md
        assert "| IRB SP Y | 22222222-bbbb |" in md
        assert "Type" not in md  # single entity type -> no Type column

    def test_multiple_entity_types_add_type_column(self):
        rows = {
            "results": [
                {"entity_id": "1", "entity_type": "SUBSCRIPTION", "title": "A"},
                {"entity_id": "2", "entity_type": "PRODUCT", "title": "B"},
            ]
        }
        assert "| Type | Title | ID |" in search_to_markdown(rows)

    @pytest.mark.parametrize(
        ("cap", "total", "shown", "note"),
        [
            pytest.param(None, 49, 49, None, id="default-below-cap"),
            pytest.param(None, 50, 50, None, id="default-at-cap"),
            pytest.param(None, 51, 50, "_Showing 50 of 51._", id="default-above-cap"),
            pytest.param(None, 120, 50, "_Showing 50 of 120._", id="default-far-above-cap"),
            pytest.param(3, 2, 2, None, id="custom-below-cap"),
            pytest.param(3, 3, 3, None, id="custom-at-cap"),
            pytest.param(3, 15, 3, "_Showing 3 of 15._", id="custom-above-cap"),
        ],
    )
    def test_row_cap_and_count(self, monkeypatch, cap, total, shown, note):
        if cap is not None:
            monkeypatch.setattr(agent_settings, "RESULT_TABLE_ROW_CAP", cap)
        rows = {
            "results": [{"entity_id": str(i), "entity_type": "SUBSCRIPTION", "title": f"S{i}"} for i in range(total)]
        }
        md = search_to_markdown(rows)
        assert md.count("| S") == shown
        assert ("Showing" in md) == (note is not None)
        assert note is None or md.endswith(note)

    def test_default_row_cap_is_fifty(self):
        assert AgentSettings().RESULT_TABLE_ROW_CAP == 50

    def test_row_cap_is_read_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("RESULT_TABLE_ROW_CAP", "7")
        assert AgentSettings().RESULT_TABLE_ROW_CAP == 7

    def test_row_cap_must_be_positive(self, monkeypatch):
        monkeypatch.setenv("RESULT_TABLE_ROW_CAP", "0")
        with pytest.raises(ValidationError):
            AgentSettings()

    def test_has_more_note_below_the_cap(self):
        rows = {"has_more": True, "results": [{"entity_id": "1", "entity_type": "SUBSCRIPTION", "title": "S1"}]}
        assert "_Showing 1; more available" in search_to_markdown(rows)

    def test_no_rows_returns_none(self):
        assert search_to_markdown({"results": []}) is None
        assert search_to_markdown({"results": [1, 2]}) is None  # non-dict rows

    def test_artifact_for_upgrades_search_to_table(self):
        artifact = _artifact_for(SEARCH_TOOL, self.RESULTS)
        assert artifact.rendered_block is not None
        assert artifact.rendered_block.type == "markdown"
        assert artifact.query_id == "q-s"  # still a QueryArtifact (export keeps working)
        assert "| Title | ID |" in artifact.rendered_block.content


class TestDeterministicSearch:
    """The discover-before-filter guard (FilterPathGuard.before_tool_execute)."""

    CAP = FilterPathGuard()
    # A filter-consuming tool: its schema declares a `filters` property.
    SEARCH_DEF = ToolDefinition(
        name=SEARCH_TOOL,
        parameters_json_schema={"properties": {"entity_type": {}, "query_text": {}, "filters": {}}},
    )

    def _ctx(self, *tool_names: str):
        """A fake RunContext whose message history contains the given prior tool calls."""
        parts = [ToolCallPart(tool_name=name, args={}) for name in tool_names]
        return SimpleNamespace(messages=[SimpleNamespace(parts=parts)])

    async def _run(self, ctx, tool_def, args):
        return await self.CAP.before_tool_execute(
            ctx, call=ToolCallPart(tool_name=tool_def.name, args=args), tool_def=tool_def, args=args
        )

    async def test_blocks_filtered_search_without_discovery(self):
        with pytest.raises(ModelRetry, match=DISCOVER_FILTER_PATHS_TOOL):
            await self._run(self._ctx(), self.SEARCH_DEF, {"entity_type": "SUBSCRIPTION", "filters": {"a": 1}})

    async def test_allows_filtered_search_after_discovery(self):
        args = {"entity_type": "SUBSCRIPTION", "filters": {"a": 1}}
        assert await self._run(self._ctx(DISCOVER_FILTER_PATHS_TOOL), self.SEARCH_DEF, args) == args

    async def test_allows_search_without_filters(self):
        # No `filters` supplied -> no discovery prerequisite, even with no prior discovery call.
        args = {"entity_type": "SUBSCRIPTION", "query_text": "fiber"}
        assert await self._run(self._ctx(), self.SEARCH_DEF, args) == args

    async def test_ignores_tools_without_path_params(self):
        # A tool whose schema has no filters/group_by is never gated.
        export_def = ToolDefinition(name=EXPORT_QUERY_TOOL, parameters_json_schema={"properties": {"query_id": {}}})
        args = {"query_id": "q-1"}
        assert await self._run(self._ctx(), export_def, args) == args
