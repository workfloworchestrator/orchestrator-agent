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

"""The WFO agent — a plain pydantic-ai ``Agent`` configured with capabilities.

Domain behaviour lives entirely in capabilities (see ``capabilities.py``): each
wraps a slice of orchestrator-core's MCP toolset plus its instructions, and is
loaded on demand by the model via the framework ``load_capability`` tool.

Each run connects to core with an MCP session of its own, as the person it
runs for (see ``mcp_client``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.ui import StateDeps

from orchestrator_agent.capabilities.hooks import build_capabilities
from orchestrator_agent.capabilities.loader import load_system_prompt
from orchestrator_agent.form_fill import FormFillCapability
from orchestrator_agent.mcp_client import build_core_toolset
from orchestrator_agent.relations import build_relations_toolset
from orchestrator_agent.state import SearchState

if TYPE_CHECKING:
    from pydantic_ai.models import KnownModelName, Model
    from pydantic_ai.settings import ModelSettings

    from orchestrator_agent.form_fill import FormFillSkill

logger = structlog.get_logger(__name__)

# A run answers in words, or stops on a tool call the person has to approve (the start of a workflow).
WFOAgent = Agent[StateDeps[SearchState], str | DeferredToolRequests]


def build_agent(
    model: "Model | KnownModelName | str",
    *,
    form_fill: "FormFillSkill | None" = None,
    model_settings: "ModelSettings | None" = None,
) -> WFOAgent:
    """Build the capabilities-based WFO agent.

    Args:
        model: A pydantic-ai model or model name/string.
        form_fill: The workflow form-fill skill to run in front of the model (A2A); it calls core over
            the run's own MCP session. Only with it does the model get the handoff to the skill and
            lose core's write tools.
        model_settings: Settings sent with every model request (temperature, thinking effort, ...); they
            take precedence over the settings the model itself carries.

    Returns:
        A plain ``Agent``; each of its runs opens its own MCP session to core.
    """
    core_toolset = build_core_toolset()
    capabilities = build_capabilities(form_fill=form_fill is not None)
    if form_fill is not None:
        capabilities.append(FormFillCapability(form_fill, core_toolset))
    logger.debug("Building WFO agent", model=str(model), capability_count=len(capabilities))
    agent: WFOAgent = Agent(
        model=model,
        model_settings=model_settings,
        deps_type=StateDeps[SearchState],
        output_type=[str, DeferredToolRequests],
        instructions=load_system_prompt(),
        toolsets=[core_toolset, build_relations_toolset()],
        capabilities=capabilities,
        retries=2,
    )
    return agent


def new_deps(user_input: str = "") -> StateDeps[SearchState]:
    """Convenience constructor for the agent's run dependencies."""
    return StateDeps(SearchState(user_input=user_input))


__all__: list[str] = ["WFOAgent", "build_agent", "new_deps"]
