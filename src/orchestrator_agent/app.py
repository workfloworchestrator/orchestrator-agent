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

"""Standalone FastAPI app for the WFO search agent."""

from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI
from orchestrator.core.db import init_database

from orchestrator_agent.adapters import A2AAdapter, ChatCompletionsAdapter, MCPApp
from orchestrator_agent.adapters.ag_ui.contract import openapi_with_the_agui_contract
from orchestrator_agent.agent import build_agent
from orchestrator_agent.api.api import api_router
from orchestrator_agent.form_fill import build_form_fill_skill
from orchestrator_agent.form_fill.widgets import CoreApi
from orchestrator_agent.logs import configure_logging
from orchestrator_agent.loop_watchdog import LoopWatchdog
from orchestrator_agent.mcp_client import build_core_toolset, verify_tool_contract
from orchestrator_agent.observability import configure_langfuse, configure_otel, shutdown_langfuse, shutdown_otel
from orchestrator_agent.security import AuthMiddleware, create_auth_manager
from orchestrator_agent.settings import agent_settings

# Before anything logs: an exception's frame locals (tool results, message histories) are never rendered.
configure_logging()
logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: DB init, migration, adapter startup/shutdown."""
    init_database(agent_settings)  # type: ignore[arg-type]  # AgentSettings has DATABASE_URI which is all init_database needs

    langfuse_client = configure_langfuse()
    otel_provider = configure_otel()

    # A blocked event loop logs nothing and serves nothing: a thread beside it says where it is stuck.
    watchdog = (
        LoopWatchdog(agent_settings.EVENT_LOOP_STALL_SECONDS) if agent_settings.EVENT_LOOP_STALL_SECONDS else None
    )
    if watchdog is not None:
        watchdog.start()

    # Fail loud at startup if the live MCP server's tools have drifted from what the agent expects.
    core_toolset = build_core_toolset()
    await verify_tool_contract(core_toolset)

    a2a_url = f"{agent_settings.BASE_URL}/"
    model = agent_settings.create_model()
    form_fill = build_form_fill_skill(model)
    model_settings = agent_settings.create_model_settings()
    a2a = A2AAdapter(build_agent(model, form_fill=form_fill, model_settings=model_settings), url=a2a_url)
    a2a.add_routes(app)
    # The same agent as an OpenAI-compatible chat model (LibreChat): forms through its ask-user tool.
    ChatCompletionsAdapter(a2a.agent).add_routes(app)
    # And behind the AG-UI route (the chat popup): forms through AG-UI interrupts.
    app.state.agent = a2a.agent
    # The chats API searches a form field's options with the skill's widgets, as the person asking, and serves
    # a chat's export by passing on the CSV file it fetches from core's API the same way.
    app.state.form_fill = form_fill
    app.state.core_toolset = core_toolset
    app.state.core_api = form_fill.fetch

    mcp_app = MCPApp(build_agent(agent_settings.create_model(), model_settings=model_settings))
    app.mount("/mcp", mcp_app.app)

    # Manage adapter lifecycles. Each agent run opens (and closes) an MCP session of its own to core,
    # so only the MCP server's session manager needs lifespan management here.
    stack = AsyncExitStack()
    await stack.__aenter__()
    await stack.enter_async_context(mcp_app)
    if isinstance(form_fill.fetch, CoreApi):
        stack.push_async_callback(form_fill.fetch.aclose)

    logger.info(
        "Agent adapters started",
        a2a_url=a2a_url,
        chat_path="/v1/chat/completions",
        agui_path="/agui/",
        mcp_path="/mcp",
        agent_model=agent_settings.AGENT_MODEL,
        model_settings=sorted(agent_settings.AGENT_MODEL_SETTINGS),  # the keys only: headers can be secret
        form_fill_skill="literal",
    )

    yield

    await stack.__aexit__(None, None, None)

    if watchdog is not None:
        watchdog.stop()

    if langfuse_client is not None:
        shutdown_langfuse(langfuse_client)
    if otel_provider is not None:
        shutdown_otel(otel_provider)

    logger.info("Agent adapters stopped")


app = FastAPI(title="WFO Search Agent", lifespan=lifespan)
app.include_router(api_router)
# The document names what travels inside AG-UI messages too, so a client types itself from /openapi.json alone.
app.openapi = partial(openapi_with_the_agui_contract, app)  # type: ignore[method-assign]
app.add_middleware(AuthMiddleware, auth_manager=create_auth_manager())
