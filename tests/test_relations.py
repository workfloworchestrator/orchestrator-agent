"""Tests for the ``subscription_relations`` tool: the query it sends and the table it returns."""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import json
from typing import Any
from uuid import UUID

import httpx
import pytest
from pydantic_ai import ModelRetry

from orchestrator_agent.capabilities.behavior import owned_tool_names
from orchestrator_agent.capabilities.loader import load_plugin_specs
from orchestrator_agent.mcp_client import bind_outbound_token
from orchestrator_agent.relations import (
    PAGE_SIZE,
    RelatedSubscription,
    build_query,
    build_relations_toolset,
    build_variables,
    directions_for,
    post_to_core,
    related_subscription,
    related_subscriptions,
    relation_statuses,
    render_direction,
    render_relations,
    render_table,
    subscription_relations,
)
from orchestrator_agent.tool_names import SUBSCRIPTION_RELATIONS_TOOL

SUB = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"


def node(subscription_id: str = OTHER, **overrides: Any) -> dict[str, Any]:
    base = {
        "subscriptionId": subscription_id,
        "description": "Service A over port X",
        "status": "ACTIVE",
        "customerId": "c-1",
        "customer": {"fullname": "Example University"},
        "product": {"name": "Lightpath", "tag": "LP"},
    }
    return base | overrides


def connection(*nodes: dict[str, Any], total: int | None = None) -> dict[str, Any]:
    return {
        "page": list(nodes),
        "pageInfo": {"hasNextPage": False, "totalItems": len(nodes) if total is None else total},
    }


class TestDirections:
    @pytest.mark.parametrize(
        ("direction", "expected"),
        [
            ("in_use_by", ("in_use_by",)),
            ("depends_on", ("depends_on",)),
            ("both", ("in_use_by", "depends_on")),
        ],
    )
    def test_directions(self, direction, expected):
        assert directions_for(direction) == expected

    def test_unknown_direction_is_a_retry_for_the_model(self):
        with pytest.raises(ModelRetry, match="direction must be"):
            directions_for("sideways")


class TestStatuses:
    def test_terminated_is_left_out_by_default(self):
        statuses = relation_statuses(include_terminated=False)
        assert statuses is not None and "terminated" not in statuses and "active" in statuses

    def test_every_status_when_terminated_is_included(self):
        assert relation_statuses(include_terminated=True) is None

    @pytest.mark.parametrize("include_terminated", [True, False])
    def test_variables(self, include_terminated):
        variables = build_variables(UUID(SUB), include_terminated)
        assert variables["id"] == SUB and variables["first"] == PAGE_SIZE
        assert variables["filter"] == {"statuses": relation_statuses(include_terminated)}


class TestQuery:
    @pytest.mark.parametrize(
        ("directions", "present", "absent"),
        [
            (("in_use_by",), ["inUseBySubscriptions(first: $first, inUseByFilter: $filter)"], ["dependsOn"]),
            (("depends_on",), ["dependsOnSubscriptions(first: $first, dependsOnFilter: $filter)"], ["inUseBy"]),
            (
                ("in_use_by", "depends_on"),
                ["inUseBySubscriptions(", "dependsOnSubscriptions("],
                [],
            ),
        ],
    )
    def test_selects_only_the_directions_asked(self, directions, present, absent):
        query = build_query(directions)
        assert all(text in query for text in present)
        assert not any(text in query for text in absent)

    def test_selects_scalar_fields_only_so_core_loads_no_domain_model(self):
        # Core loads a subscription's domain model when a query selects anything beyond the interface's own scalar
        # fields (and product / customer): these are the only fields the fragment may name.
        query = build_query(("in_use_by", "depends_on"))
        fragment = query.split("fragment Related", 1)[1]
        for forbidden in ("productBlockInstances", "fixedInputs", "processes", "_schema", "metadata", "productBlocks"):
            assert forbidden not in query
        assert (
            "subscriptionId" in fragment and "customer { fullname }" in fragment and "product { name tag }" in fragment
        )


class TestRows:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            (
                node(),
                RelatedSubscription(OTHER, "Service A over port X", "Example University", "Lightpath [LP]", "active"),
            ),
            # The customer name falls back to the id; a product without a tag has none; a missing description is empty.
            (
                node(customer=None, product={"name": "Port", "tag": None}, description=None),
                RelatedSubscription(OTHER, "", "c-1", "Port", "active"),
            ),
            (
                {"subscriptionId": OTHER},
                RelatedSubscription(OTHER, "", "", "", ""),
            ),
        ],
    )
    def test_related_subscription(self, source, expected):
        assert related_subscription(source) == expected

    @pytest.mark.parametrize(
        ("source", "count", "total"),
        [
            (None, 0, 0),
            ({"page": [], "pageInfo": None}, 0, 0),
            (connection(node(), node(SUB)), 2, 2),
            (connection(node(), total=250), 1, 250),
            # Core's total is never less than what was returned.
            ({"page": [node(), node(SUB)], "pageInfo": {"totalItems": 1}}, 2, 2),
        ],
    )
    def test_related_subscriptions(self, source, count, total):
        rows, found = related_subscriptions(source)
        assert (len(rows), found) == (count, total)


class TestRendering:
    def test_table_escapes_what_would_break_a_cell(self):
        row = related_subscription(node(description="a | b\nc", customer={"fullname": "X | Y"}))
        lines = render_table([row]).splitlines()
        assert lines[0].startswith("| subscription_id |") and len(lines) == 3
        assert lines[2] == f"| {OTHER} | a / b c | X / Y | Lightpath [LP] | active |"

    @pytest.mark.parametrize(
        ("source", "expected_in", "expected_out"),
        [
            (None, ["None."], ["| subscription_id"]),
            (connection(node()), ["Used by", ": 1\n", OTHER], ["cut off"]),
            (connection(node(), total=250), [": 1 of 250", "cut off"], []),
        ],
    )
    def test_direction_section(self, source, expected_in, expected_out):
        text = render_direction("in_use_by", source)
        assert all(snippet in text for snippet in expected_in)
        assert not any(snippet in text for snippet in expected_out)

    def test_answer_names_the_subscription_and_each_direction(self):
        subscription = node(SUB, inUseBySubscriptions=connection(node()), dependsOnSubscriptions=connection())
        text = render_relations(subscription, ("in_use_by", "depends_on"))
        assert text.startswith(
            f"Subscription {SUB}: Service A over port X (Lightpath [LP], active, Example University)."
        )
        assert text.index("Used by") < text.index("Depends on") and "None." in text

    def test_answer_has_only_the_direction_asked(self):
        subscription = node(SUB, dependsOnSubscriptions=connection(node()))
        text = render_relations(subscription, ("depends_on",))
        assert "Depends on" in text and "Used by" not in text


def poster(body: dict[str, Any]):
    sent: list[dict[str, Any]] = []

    async def post(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        return body

    post.sent = sent  # type: ignore[attr-defined]
    return post


class TestTool:
    async def test_asks_core_and_returns_the_tables(self):
        post = poster({"data": {"subscription": node(SUB, inUseBySubscriptions=connection(node()))}})
        text = await subscription_relations(post, f" {SUB} ", "in_use_by")
        (payload,) = post.sent
        assert payload["variables"]["id"] == SUB and "dependsOnSubscriptions" not in payload["query"]
        assert OTHER in text and "Example University" in text

    @pytest.mark.parametrize("bad", ["", "4f2e", "not-a-uuid"])
    async def test_a_partial_id_is_sent_back_to_the_model_without_asking_core(self, bad):
        post = poster({})
        with pytest.raises(ModelRetry, match="full subscription UUID"):
            await subscription_relations(post, bad)
        assert post.sent == []

    async def test_unknown_subscription(self):
        text = await subscription_relations(poster({"data": {"subscription": None}}), SUB)
        assert text == f"No subscription with id {SUB} exists."

    async def test_graphql_errors_are_sent_back_to_the_model(self):
        with pytest.raises(ModelRetry, match="boom"):
            await subscription_relations(poster({"errors": [{"message": "boom"}]}), SUB)

    async def test_http_failures_are_sent_back_to_the_model(self):
        async def refused(payload: dict[str, Any]) -> dict[str, Any]:
            raise httpx.ConnectError("no route")

        with pytest.raises(ModelRetry, match="could not be reached"):
            await subscription_relations(refused, SUB)

    async def test_the_registered_tool_passes_its_arguments_on(self):
        post = poster({"data": {"subscription": node(SUB, dependsOnSubscriptions=connection())}})
        tool = build_relations_toolset(post).tools[SUBSCRIPTION_RELATIONS_TOOL]
        text = await tool.function(SUB, direction="depends_on", include_terminated=True)
        assert post.sent[0]["variables"]["filter"] == {"statuses": None} and "Depends on" in text
        assert "get_subscription_domain_model" in (tool.description or "")

    async def test_posts_a_graphql_request_to_cores_api(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"data": {"subscription": None}})

        with bind_outbound_token("tok-1"):
            body = await post_to_core({"query": "{ x }"}, transport=httpx.MockTransport(handler))
        assert body == {"data": {"subscription": None}}
        assert requests[0].method == "POST" and requests[0].url.path == "/api/graphql"
        assert json.loads(requests[0].content) == {"query": "{ x }"}
        assert requests[0].headers["Authorization"] == "Bearer tok-1"


def test_the_relations_plugin_owns_the_tool_and_is_advertised():
    spec = {s.id: s for s in load_plugin_specs()}["relations"]
    assert owned_tool_names(spec) == {SUBSCRIPTION_RELATIONS_TOOL}
    assert spec.advertise and spec.artifact is None and not spec.defer_loading
    # Prompts describe intent and do not name tools; they do say not to fetch a domain model for relations.
    assert SUBSCRIPTION_RELATIONS_TOOL not in spec.instructions and "domain model" in spec.instructions
