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

"""The ``subscription_relations`` tool: which subscriptions use a subscription, and which it depends on.

Core's MCP server has no tool for the relation graph, and the only tool that returns it,
``get_subscription_domain_model``, returns the whole product-block tree of a subscription: large output that takes
minutes to fetch and read. Core's GraphQL API does serve the relations as a light query: ``inUseBySubscriptions`` and
``dependsOnSubscriptions`` on a subscription, answered from the relation tables with no domain model loaded as long as
only the subscription's own scalar fields (id, description, status, product, customer) are selected. This tool asks
exactly that, as the person asking, and returns one small table per direction.

The shaping (query, variables, rows, table) is plain functions over the response, so it is tested without a server;
:func:`build_relations_toolset` wires them to core's GraphQL endpoint.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

import httpx
from orchestrator.core.types import SubscriptionLifecycle
from pydantic_ai import ModelRetry
from pydantic_ai.toolsets import FunctionToolset

from orchestrator_agent.form_fill.widgets.source import api_base
from orchestrator_agent.mcp_client import _ContextVarBearerAuth
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.tool_names import SUBSCRIPTION_RELATIONS_TOOL

Direction = Literal["in_use_by", "depends_on", "both"]

# Direction -> the field of core's ``SubscriptionInterface`` that lists those subscriptions, and its filter argument.
_RELATION_FIELDS: dict[str, tuple[str, str]] = {
    "in_use_by": ("inUseBySubscriptions", "inUseByFilter"),
    "depends_on": ("dependsOnSubscriptions", "dependsOnFilter"),
}
# What each direction is called in the answer.
_HEADINGS = {
    "in_use_by": "Used by (subscriptions that use this one)",
    "depends_on": "Depends on (subscriptions this one uses)",
}

# Relations per direction. More is cut off and said so: a longer list is a question for ``search``/``export_query``.
PAGE_SIZE = 100
TERMINATED = "terminated"
ACTIVE = "active"

# Only the subscription's own scalar fields: selecting anything else makes core load the domain model.
_QUERY_HEAD = """
query SubscriptionRelations($id: UUID!, $first: Int!, $filter: SubscriptionRelationFilter) {
  subscription(id: $id) {
    ...Related
"""
_QUERY_FRAGMENT = """
fragment Related on SubscriptionInterface {
  subscriptionId
  description
  status
  customerId
  customer { fullname }
  product { name tag }
}
"""


@dataclass(frozen=True)
class RelatedSubscription:
    """One row of the answer: a related subscription as a person identifies it."""

    subscription_id: str
    description: str
    customer: str
    product: str
    status: str


def directions_for(direction: Direction) -> tuple[str, ...]:
    """The relation directions a call asks for."""
    match direction:
        case "both":
            return tuple(_RELATION_FIELDS)
        case "in_use_by" | "depends_on":
            return (direction,)
        case _:
            raise ModelRetry(f"direction must be 'in_use_by', 'depends_on' or 'both', not {direction!r}.")


def relation_statuses(include_terminated: bool) -> list[str] | None:
    """The lifecycle statuses core should list; ``None`` is every status.

    Core filters on its status values, so the terminated ones are left out there, before the page is cut.
    """
    return None if include_terminated else [status for status in SubscriptionLifecycle.values() if status != TERMINATED]


def build_query(directions: Iterable[str]) -> str:
    """The GraphQL query for the given directions, selecting a page of related subscriptions for each."""
    fields = "".join(
        f"""
    {field}(first: $first, {argument}: $filter) {{
      page {{ ...Related }}
      pageInfo {{ hasNextPage totalItems }}
    }}"""
        for field, argument in (_RELATION_FIELDS[direction] for direction in directions)
    )
    return f"{_QUERY_HEAD}{fields}\n  }}\n}}\n{_QUERY_FRAGMENT}"


def build_variables(subscription_id: UUID, include_terminated: bool) -> dict[str, Any]:
    """The variables of :func:`build_query`."""
    return {
        "id": str(subscription_id),
        "first": PAGE_SIZE,
        "filter": {"statuses": relation_statuses(include_terminated)},
    }


def related_subscription(node: Mapping[str, Any]) -> RelatedSubscription:
    """A subscription node of the response as a row; a missing customer name falls back to the customer id."""
    customer = node.get("customer") or {}
    product = node.get("product") or {}
    product_name = " ".join(
        part for part in (product.get("name"), f"[{product['tag']}]" if product.get("tag") else "") if part
    )
    return RelatedSubscription(
        subscription_id=str(node.get("subscriptionId", "")),
        description=node.get("description") or "",
        customer=customer.get("fullname") or node.get("customerId") or "",
        product=product_name,
        status=str(node.get("status") or "").lower(),
    )


def related_subscriptions(connection: Mapping[str, Any] | None) -> tuple[list[RelatedSubscription], int]:
    """The rows of one direction's connection and how many core has in all (at least the rows; more when cut off)."""
    rows = [related_subscription(node) for node in (connection or {}).get("page") or []]
    info = (connection or {}).get("pageInfo") or {}
    return rows, max(info.get("totalItems") or 0, len(rows))


def _cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return " ".join(text.replace("|", "/").split())


def render_table(rows: Sequence[RelatedSubscription]) -> str:
    """The rows as a Markdown table, one line per subscription."""
    header = "| subscription_id | description | customer | product | status |\n|---|---|---|---|---|"
    lines = (
        f"| {row.subscription_id} | {_cell(row.description)} | {_cell(row.customer)} | {_cell(row.product)} | {row.status} |"
        for row in rows
    )
    return "\n".join([header, *lines])


def sort_rows(rows: Iterable[RelatedSubscription]) -> list[RelatedSubscription]:
    """The rows by status (active first, then the other statuses by name), then by description."""
    return sorted(
        rows, key=lambda row: (row.status != ACTIVE, row.status, row.description.lower(), row.subscription_id)
    )


def status_counts(rows: Iterable[RelatedSubscription]) -> list[tuple[str, int]]:
    """How many rows have each status, the most common first and equal counts by status name."""
    return sorted(Counter(row.status or "unknown" for row in rows).items(), key=lambda item: (-item[1], item[0]))


def counts_line(direction: str, rows: Sequence[RelatedSubscription], total: int) -> str:
    """The line the answer quotes instead of counting the table: total, and the rows per status.

    When core has more than the rows shown, the line says the list is cut off and that the per-status counts are of the
    rows shown.
    """
    noun = "subscription" if total == 1 else "subscriptions"
    per_status = ", ".join(f"{count} {status}" for status, count in status_counts(rows))
    match (len(rows), total > len(rows)):
        case (0, _):
            return f"{direction}: 0 subscriptions"
        case (_, True):
            return f"{direction}: {total} {noun}, cut off at {len(rows)} (of those {len(rows)}: {per_status})"
        case _:
            return f"{direction}: {total} {noun} ({per_status})"


def render_direction(direction: str, connection: Mapping[str, Any] | None) -> str:
    """One direction's heading, counts line and table (active first); a cut-off list says so after the table."""
    rows, total = related_subscriptions(connection)
    heading = f"## {_HEADINGS[direction]}\n{counts_line(direction, rows, total)}"
    if not rows:
        return heading
    cut = "\nThe list is cut off: use search to narrow it." if total > len(rows) else ""
    return f"{heading}\n{render_table(sort_rows(rows))}{cut}"


def render_relations(subscription: Mapping[str, Any], directions: Iterable[str]) -> str:
    """The answer: the subscription asked about, then a section per direction."""
    this = related_subscription(subscription)
    head = f"Subscription {this.subscription_id}: {this.description} ({this.product}, {this.status}, {this.customer})."
    sections = (
        render_direction(direction, subscription.get(_RELATION_FIELDS[direction][0])) for direction in directions
    )
    return "\n\n".join([head, *sections])


Post = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def graphql_url() -> str:
    """Core's GraphQL endpoint: on the host its API is on, like the form-fill skill's options sources."""
    return f"{api_base(agent_settings.WFO_CORE_MCP_URL, agent_settings.WFO_CORE_API_URL)}/api/graphql"


async def post_to_core(payload: dict[str, Any], *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """Post a GraphQL request to core as the person asking (the bearer token the run bound); the response body."""
    async with httpx.AsyncClient(auth=_ContextVarBearerAuth(), transport=transport, timeout=30.0) as client:
        response = await client.post(graphql_url(), json=payload)
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    return body


async def subscription_relations(
    post: Post, subscription_id: str, direction: Direction = "both", include_terminated: bool = False
) -> str:
    """Ask core for a subscription's relations through ``post`` and return the tables; see the tool's docstring."""
    try:
        parsed = UUID(subscription_id.strip())
    except ValueError:
        raise ModelRetry(
            f"{subscription_id!r} is not a full subscription UUID: resolve a partial id or a name first "
            "(resolve_entity for an id prefix, search for a description)."
        ) from None
    directions = directions_for(direction)
    try:
        body = await post({"query": build_query(directions), "variables": build_variables(parsed, include_terminated)})
    except httpx.HTTPError as exc:
        raise ModelRetry(f"Core's GraphQL API could not be reached or refused the request: {exc}") from exc
    if errors := body.get("errors"):
        raise ModelRetry(f"Core could not list the relations: {'; '.join(str(e.get('message', e)) for e in errors)}")
    if not (subscription := (body.get("data") or {}).get("subscription")):
        return f"No subscription with id {parsed} exists."
    return render_relations(subscription, directions)


def build_relations_toolset(post: Post = post_to_core) -> FunctionToolset[Any]:
    """The ``subscription_relations`` tool; ``post`` sends the GraphQL request (core's endpoint unless a test says)."""
    toolset: FunctionToolset[Any] = FunctionToolset()

    @toolset.tool_plain(name=SUBSCRIPTION_RELATIONS_TOOL)
    async def subscription_relations_tool(
        subscription_id: str, direction: Direction = "both", include_terminated: bool = False
    ) -> str:
        """List the subscriptions that use a subscription, and/or the ones it depends on, as one small table.

        Use this for "who uses this port", "which services run over this corelink", "what depends on / is
        built on subscription X", "what does X rely on": questions that only need the relation graph. Each row
        gives subscription_id, description, customer, product [tag] and status. It answers in seconds and
        replaces get_subscription_domain_model, whose full product-block tree takes minutes to fetch and read:
        never fetch a domain model just to see relations. Reach for the domain model only when you need a
        subscription's own product-block values (for example a port's speed or a service's VLANs).

        ``subscription_id`` is the full UUID (use resolve_entity for a prefix, search for a description).
        ``direction``: "in_use_by" = the subscriptions that use this one (a port's services, a corelink's
        lightpaths); "depends_on" = the subscriptions this one is built on; "both" (default) = both tables.
        Terminated subscriptions are left out unless ``include_terminated`` is true. Lists are cut off at
        100 per direction, and the answer says so.

        Each direction starts with a counts line such as "in_use_by: 9 subscriptions (4 active, 5 terminated)",
        computed from the rows, which are sorted active first. Quote that line for any total or per-status
        number: never count the table rows yourself.
        """
        return await subscription_relations(post, subscription_id, direction, include_terminated)

    return toolset


__all__ = [
    "PAGE_SIZE",
    "Direction",
    "RelatedSubscription",
    "build_query",
    "build_relations_toolset",
    "build_variables",
    "counts_line",
    "directions_for",
    "graphql_url",
    "post_to_core",
    "relation_statuses",
    "related_subscription",
    "related_subscriptions",
    "render_direction",
    "render_relations",
    "render_table",
    "sort_rows",
    "status_counts",
    "subscription_relations",
]
