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

"""The page the user is looking at, as the UI reports it (the ``wfo_page`` AG-UI context entry).

The UI sends typed values only: enums, UUIDs and integers. A URL, filter text or any other free
text is a prompt-injection vector (anyone can put it in a link), so none of it is part of the contract, and
this schema refuses it: an entry with an unknown key, a value of the wrong type or shape, or a size over the caps is
dropped as a whole. The text the model reads about the page is written by the agent
(``capabilities/page_context.py``), from these validated values.

Page context is never authorization: every fetch still goes through the user's own token.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic.alias_generators import to_camel

logger = structlog.get_logger(__name__)

CONTEXT_DESCRIPTION = "wfo_page"
MAX_ENTRY_BYTES = 12 * 1024
MAX_IDS_PER_KIND = 100
MAX_IDS_TOTAL = 200


class PageKind(StrEnum):
    START = "start"
    SUBSCRIPTIONS = "subscriptions"
    SUBSCRIPTION = "subscription"
    WORKFLOWS = "workflows"
    WORKFLOW = "workflow"
    TASKS = "tasks"
    TASK = "task"
    NEW_WORKFLOW = "new_workflow"
    NEW_TASK = "new_task"
    METADATA = "metadata"
    SETTINGS = "settings"


class Tab(StrEnum):
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    TERMINATED = "TERMINATED"
    TRANSIENT = "TRANSIENT"
    ALL = "ALL"


class EntityKind(StrEnum):
    """Core's ``EntityType``: one vocabulary across the UI, the agent and core."""

    SUBSCRIPTION = "SUBSCRIPTION"
    PROCESS = "PROCESS"
    PRODUCT = "PRODUCT"
    PRODUCT_BLOCK = "PRODUCT_BLOCK"
    RESOURCE_TYPE = "RESOURCE_TYPE"
    WORKFLOW = "WORKFLOW"
    SCHEDULE = "SCHEDULE"


_CONFIG = ConfigDict(extra="forbid", strict=True, alias_generator=to_camel, populate_by_name=True, frozen=True)


class Focus(BaseModel):
    model_config = _CONFIG
    kind: EntityKind
    id: UUID


class Visible(BaseModel):
    """The entities of one kind shown on the page, in display order."""

    model_config = _CONFIG
    kind: EntityKind
    ids: Annotated[tuple[UUID, ...], Field(max_length=MAX_IDS_PER_KIND)]


class Form(BaseModel):
    """A start form that is open: the workflow it starts, and the subscription it is for. Never the typed values."""

    model_config = _CONFIG
    workflow: Annotated[str, Field(pattern=r"^[a-z0-9_]{1,100}$")]
    subscription_id: UUID | None = None


# The entity a detail page is about.
_FOCUS = {
    PageKind.SUBSCRIPTION: EntityKind.SUBSCRIPTION,
    PageKind.WORKFLOW: EntityKind.PROCESS,
    PageKind.TASK: EntityKind.PROCESS,
}


class WfoPage(BaseModel):
    model_config = _CONFIG

    v: Literal[1]
    page: PageKind
    active_tab: Tab | None = None
    focus: Focus | None = None
    visible: Annotated[tuple[Visible, ...], Field(max_length=len(EntityKind))] = ()
    filtered: bool = False  # a search filter is applied: the text itself is never sent
    page_index: Annotated[int, Field(ge=0, le=1_000_000)] | None = None
    page_size: Annotated[int, Field(ge=1, le=1_000)] | None = None
    total_items: Annotated[int, Field(ge=0, le=1_000_000_000)] | None = None
    form: Form | None = None

    @model_validator(mode="after")
    def _within_total(self) -> WfoPage:
        if sum(len(v.ids) for v in self.visible) > MAX_IDS_TOTAL:
            raise ValueError(f"more than {MAX_IDS_TOTAL} ids")
        if len({v.kind for v in self.visible}) != len(self.visible):
            raise ValueError("a kind is listed twice")
        if self.focus is not None and _FOCUS.get(self.page) != self.focus.kind:
            raise ValueError("focus does not belong to the page")
        return self

    def fingerprint(self) -> str:
        """A short hash of the whole validated page: what makes one view different from the next."""
        return hashlib.sha256(self.model_dump_json(by_alias=True).encode()).hexdigest()[:16]


def parse_page(context: Sequence[Any] | None) -> WfoPage | None:
    """The page from a run's AG-UI ``context``: the first ``wfo_page`` entry, validated, else None.

    Anything invalid yields None (and a debug log), never an error to the client: page context is a hint.
    Other entries are ignored.
    """
    for entry in context or ():
        if getattr(entry, "description", None) != CONTEXT_DESCRIPTION:
            continue
        value = getattr(entry, "value", None)
        # By characters, not bytes: a lone surrogate (valid in JSON text) cannot be encoded, and must not raise here.
        if not isinstance(value, str) or len(value) > MAX_ENTRY_BYTES:
            logger.debug("Dropping page context: not a string, or too large")
            return None
        try:
            return WfoPage.model_validate_json(value)
        except ValidationError as error:
            logger.debug("Dropping page context: invalid", errors=error.error_count())
            return None
        except ValueError:  # not valid JSON text at all
            logger.debug("Dropping page context: unreadable")
            return None
    return None
