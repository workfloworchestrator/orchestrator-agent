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

"""The FastAPI app of the WFO search agent: the standalone app, or in substrate mode a kagent session runtime.

``AGENT_MODE`` chooses (see :func:`create_app`). Substrate mode's code is imported only when it is chosen.
"""

from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, AsyncGenerator

import structlog
from a2a.server.agent_execution import AgentExecutor
from fastapi import FastAPI
from orchestrator.core.db import init_database

from orchestrator_agent.adapters import A2AAdapter, ChatCompletionsAdapter, MCPApp
from orchestrator_agent.adapters.a2a.adapter import WFOAgentExecutor
from orchestrator_agent.adapters.ag_ui.contract import openapi_with_the_agui_contract
from orchestrator_agent.agent import build_agent
from orchestrator_agent.api.api import api_router
from orchestrator_agent.core_api import CoreApi, api_base
from orchestrator_agent.form_fill import build_form_fill_skill
from orchestrator_agent.logs import configure_logging
from orchestrator_agent.loop_watchdog import LoopWatchdog
from orchestrator_agent.mcp_client import (
    build_core_toolset,
    forbid_service_token_for_runs,
    service_identity,
    verify_tool_contract,
)
from orchestrator_agent.observability import configure_langfuse, configure_otel, shutdown_langfuse, shutdown_otel
from orchestrator_agent.security import AuthMiddleware, create_auth_manager
from orchestrator_agent.settings import agent_settings
from orchestrator_agent.turn import SingleSessionTurns

if TYPE_CHECKING:
    from orchestrator_agent.substrate.bootstrap import Bootstrap

# Before anything logs: an exception's frame locals (tool results, message histories) are never rendered.
configure_logging()
logger = structlog.get_logger(__name__)

# The top-level modules the `substrate` extra installs; substrate mode cannot start without them.
SUBSTRATE_EXTRA_MODULES = frozenset({"grpc", "grpc_health"})
MISSING_SUBSTRATE_EXTRA = "AGENT_MODE=substrate needs the 'substrate' extra (the -substrate image)"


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
    form_fill = build_form_fill_skill()
    model_settings = agent_settings.create_model_settings()
    a2a = A2AAdapter(build_agent(model, form_fill=form_fill, model_settings=model_settings), url=a2a_url)
    a2a.add_routes(app)
    # The same agent as an OpenAI-compatible chat model (LibreChat): a form's approval through its ask-user tool.
    ChatCompletionsAdapter(a2a.agent).add_routes(app)
    # And behind the AG-UI route (the chat popup): a form's approval through an AG-UI interrupt.
    app.state.agent = a2a.agent
    # The chats API serves a chat's export by passing on the CSV file it fetches from core's API, as the person
    # asking.
    app.state.core_api = CoreApi(api_base(agent_settings.WFO_CORE_MCP_URL, agent_settings.WFO_CORE_API_URL))

    mcp_app = MCPApp(build_agent(agent_settings.create_model(), model_settings=model_settings))
    app.mount("/mcp", mcp_app.app)

    # Manage adapter lifecycles. Each agent run opens (and closes) an MCP session of its own to core,
    # so only the MCP server's session manager needs lifespan management here.
    stack = AsyncExitStack()
    await stack.__aenter__()
    await stack.enter_async_context(mcp_app)
    stack.push_async_callback(app.state.core_api.aclose)

    logger.info(
        "Agent adapters started",
        a2a_url=a2a_url,
        chat_path="/v1/chat/completions",
        agui_path="/agui/",
        mcp_path="/mcp",
        agent_model=agent_settings.AGENT_MODEL,
        model_settings=sorted(agent_settings.AGENT_MODEL_SETTINGS),  # the keys only: headers can be secret
        form_fill_skill="hybrid",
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


async def build_agent_executor(bootstrap: "Bootstrap") -> AgentExecutor:
    """The agent as a substrate runtime's executor: memory on ``SUBSTRATE_DATA_DIR``, Core called as the person.

    The model, the form-fill skill and the agent are built as the standalone ``lifespan`` builds them. From here on a
    call to Core without a person's token is refused; only the startup check of the tool contract runs as the service,
    and nothing else runs inside that identity (a task started there would keep it).
    """
    from orchestrator_agent.substrate.identity import person_token
    from orchestrator_agent.substrate.start_ledger import FileStartLedger
    from orchestrator_agent.substrate.state_store import FileStateBackend

    model = agent_settings.create_model()
    # A turn's memory can be discarded after its start ran: the ledger, written ahead of each start, makes a replayed
    # approval of that start answer from its record (the start's result, or "outcome unknown") instead of calling core
    # again, and a rejection of a start made already say so.
    start_ledger = FileStartLedger(agent_settings.SUBSTRATE_DATA_DIR)
    form_fill = build_form_fill_skill(ledger=start_ledger)
    agent = build_agent(model, form_fill=form_fill, model_settings=agent_settings.create_model_settings())
    forbid_service_token_for_runs()
    core_toolset = build_core_toolset()
    with service_identity():
        await verify_tool_contract(core_toolset)
    logger.info("Substrate agent built", agent_model=agent_settings.AGENT_MODEL, revision=bootstrap.revision)
    return WFOAgentExecutor(
        agent,
        state=FileStateBackend(agent_settings.SUBSTRATE_DATA_DIR),
        turns=SingleSessionTurns(),
        commit_before_settle=True,
        token_reader=person_token,
        start_ledger=start_ledger,
    )


def create_app() -> FastAPI:
    """The standalone app, unless ``AGENT_MODE`` is ``substrate``: then a session runtime serving only ``/health``.

    The substrate app neither initialises the database nor adds ``AuthMiddleware`` (access is the platform's boundary).
    """
    if agent_settings.AGENT_MODE == "standalone":
        app = FastAPI(title="WFO Search Agent", lifespan=lifespan)
        app.include_router(api_router)
        # The document names what travels inside AG-UI messages too, so a client types itself from /openapi.json alone.
        app.openapi = partial(openapi_with_the_agui_contract, app)  # type: ignore[method-assign]
        app.add_middleware(AuthMiddleware, auth_manager=create_auth_manager())
        return app

    try:
        from orchestrator_agent.substrate.lifespan import create_substrate_app
    except ModuleNotFoundError as missing:
        # The default image has no gRPC: name what is missing rather than the module that happened to need it first.
        if (missing.name or "").partition(".")[0] not in SUBSTRATE_EXTRA_MODULES:
            raise
        raise RuntimeError(MISSING_SUBSTRATE_EXTRA) from missing

    return create_substrate_app(build_agent_executor, title="WFO Search Agent")


app = create_app()
