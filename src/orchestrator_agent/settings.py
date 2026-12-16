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

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

if TYPE_CHECKING:
    from pydantic_ai.models import Model
    from pydantic_ai.settings import ModelSettings


class AgentSettings(BaseSettings):
    """Settings for the standalone orchestrator agent."""

    DATABASE_URI: SecretStr = Field(default=SecretStr(""), description="PostgreSQL connection URI for WFO database")
    BASE_URL: str = Field(default="http://localhost:8080", description="Public URL of this agent service")
    WFO_CORE_MCP_URL: str = Field(
        default="http://localhost:8080/mcp",
        description="URL of orchestrator-core's MCP server that serves the domain tools "
        "(search, aggregate, entity lookup, export). The agent is a thin MCP client of this endpoint.",
    )
    WFO_CORE_API_URL: str | None = Field(
        default=None,
        description="Base URL of core's REST API, where a chat's export file is fetched from. "
        "Unset: the origin of WFO_CORE_MCP_URL.",
    )
    AGENT_MODEL: str = Field(default="openai:gpt-6.1-terra", description="LLM model for the agent")
    AGENT_API_BASE: str | None = Field(
        default=None, description="Custom base URL for the LLM provider (OpenAI-compatible or Azure endpoint)"
    )
    AGENT_API_KEY: str | None = Field(default=None, description="API key for the LLM provider")
    AGENT_API_VERSION: str | None = Field(
        default=None, description="API version for Azure OpenAI (e.g. 2024-12-01-preview)"
    )
    AGENT_MODEL_SETTINGS: dict[str, Any] = Field(
        # OpenAI's current models reason by default, and Chat Completions then refuses function tools: the default
        # model runs with reasoning off. Another provider's model ignores the key.
        default_factory=lambda: {"openai_reasoning_effort": "none"},
        description="Settings passed to every model request, as a JSON object (e.g. "
        '\'{"temperature": 0.2, "thinking": "high", "max_tokens": 4096}\'). Keys are pydantic-ai '
        "model settings: the provider-independent ones (temperature, top_p, max_tokens, thinking, seed, timeout, ...) "
        "and provider-specific ones prefixed with the provider (openai_reasoning_effort, anthropic_effort, ...). "
        "A model ignores a setting it does not support. Empty sends none.",
    )
    AGENT_DOMAIN_CONTEXT: str = Field(
        default="",
        description="Optional operator-supplied domain knowledge appended to the agent system prompt "
        "(e.g. identifier conventions and their filter fields). Empty disables the section.",
    )
    AGENT_MODE: Literal["standalone", "substrate"] = Field(
        default="standalone",
        description="How the agent runs. 'standalone' is the HTTP service with the AG-UI, A2A and MCP adapters. "
        "'substrate' runs it as a kagent Harness, with kagent's control plane holding the A2A tasks. 'substrate' "
        "needs the 'substrate' extra. Always set explicitly, never detected.",
    )
    SUBSTRATE_DATA_DIR: Path = Field(
        default=Path("/data"),
        description="Directory the agent keeps its state in when AGENT_MODE is 'substrate': the conversation memory "
        "(orchestrator-agent/conversations/<sha256>.json) and the cached kagent bootstrap bundle (kagent/bootstrap). "
        "It must exist and be writable, and should be on the Harness's persistent volume. Startup fails otherwise.",
    )
    OAUTH2_OUTBOUND_ACTIVE: bool | None = Field(
        default=None,
        description="Enable OAuth2 client-credentials auth on outgoing requests. When unset, follows OAUTH2_ACTIVE.",
    )
    LANGFUSE_ENABLED: bool = Field(
        default=False,
        description="Enable Langfuse OpenTelemetry tracing. Requires the 'langfuse' extra and the "
        "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST environment variables.",
    )
    OTEL_ENABLED: bool = Field(
        default=False,
        description="Export OpenTelemetry traces over OTLP, e.g. to a collector. Requires the 'otel' (or 'langfuse') "
        "extra and is configured by the standard OTEL_EXPORTER_OTLP_* / OTEL_SERVICE_NAME / OTEL_RESOURCE_ATTRIBUTES "
        "environment variables. Ignored with a warning when LANGFUSE_ENABLED is set.",
    )

    EVENT_LOOP_STALL_SECONDS: float = Field(
        default=5.0,
        ge=0,
        description="Log a warning with the stack of the blocking code when the event loop has not turned for this "
        "many seconds, and again for every further period the block lasts. 0 turns the watchdog off.",
    )

    A2A_TASK_DEADLINE_SECONDS: float = Field(
        default=540.0,
        ge=0,
        description="The longest an A2A task may run. When it is reached the run is cancelled and the task ends with "
        "the tool results gathered so far, marked as incomplete (or fails when there are none). Keep it below the "
        "timeout of the calling agent (kagent's remote-agent tool: 600 seconds), so the answer arrives before the "
        "caller gives up. 0 turns the limit off.",
    )

    RESULT_TABLE_ROW_CAP: int = Field(
        default=50,
        ge=1,
        description="The most rows of a search result the reply shows in its Markdown table. A longer result is cut "
        "off with a 'Showing N of M' note. A caller that has to narrow a result down by title needs the rows "
        "in the reply, so keep it high enough for that. Grouped aggregations are not capped.",
    )

    SCRATCH_DIR: Path | None = Field(
        default=None,
        description="Root of the conversation scratch space on a volume shared with the agent that calls this one "
        "over A2A. The rows of a tool result are saved there as CSV files in a folder per conversation, for that "
        "agent's sandboxed Python to read. Unset: the scratch space is off.",
    )
    SCRATCH_MAX_FILE_BYTES: int = Field(
        default=20_000_000,
        ge=0,
        description="Largest CSV file the scratch space accepts. A larger result is not saved, and the reply says so.",
    )
    SCRATCH_VIRTUAL_DIR: str = Field(
        default="/data",
        description="The path the scratch folder of a conversation has inside the caller's sandbox. It is only "
        "written into the reply text, as the location of the saved files.",
    )
    SCRATCH_REPLY_TABLE_MAX_ROWS: int = Field(
        default=100,
        ge=0,
        description="A table in the reply with more data rows than this is cut down to a preview, when its rows are "
        "saved to a scratch file.",
    )
    SCRATCH_REPLY_PREVIEW_ROWS: int = Field(
        default=20,
        ge=0,
        description="The number of rows a cut-down table in the reply keeps.",
    )

    def create_model_settings(self) -> ModelSettings | None:
        """The pydantic-ai model settings from ``AGENT_MODEL_SETTINGS``; None when none are configured.

        Pass them to the agent (``model_settings=``) rather than the model, so they also apply when the model
        is the plain model string. The keys are not checked here: the provider-specific ones depend on the model.
        """
        return cast("ModelSettings", dict(self.AGENT_MODEL_SETTINGS)) if self.AGENT_MODEL_SETTINGS else None

    def create_model(self) -> str | Model:
        """Create a pydantic-ai model from settings.

        An ``openai:`` model is always an OpenAIChatModel (Chat Completions), the key from AGENT_API_KEY or the
        provider's own ``OPENAI_API_KEY``: what a deployment behind an endpoint and the eval run, so the default
        is what is measured. The plain string would make pydantic-ai take the Responses API instead. Another
        provider's model is returned as the plain string when no custom endpoint/key/version is configured;
        when AGENT_API_BASE, AGENT_API_KEY, or AGENT_API_VERSION is set, it is an OpenAIChatModel too, with
        the appropriate provider (AzureProvider for ``azure:`` prefixed models, OpenAIProvider otherwise).
        """
        custom = (self.AGENT_API_BASE, self.AGENT_API_KEY, self.AGENT_API_VERSION) != (None, None, None)
        if not custom and not self.AGENT_MODEL.startswith("openai:"):
            return self.AGENT_MODEL

        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.profiles.openai import OpenAIModelProfile

        model_name = self.AGENT_MODEL
        provider_prefix = None
        profile: OpenAIModelProfile | None = None
        if ":" in model_name:
            provider_prefix, model_name = model_name.split(":", 1)

        if provider_prefix == "azure" or self.AGENT_API_VERSION is not None:
            from pydantic_ai.providers.azure import AzureProvider

            provider = AzureProvider(
                azure_endpoint=self.AGENT_API_BASE,
                api_version=self.AGENT_API_VERSION,
                api_key=self.AGENT_API_KEY,
            )
        else:
            from pydantic_ai.providers.openai import OpenAIProvider

            provider = OpenAIProvider(base_url=self.AGENT_API_BASE, api_key=self.AGENT_API_KEY)  # type: ignore[assignment]
            # The agent's instructions arrive as several system messages; strict backends (some vLLM/LiteLLM
            # chat templates, e.g. Qwen3.8-Flash-Next) reject that with a 422, so send them as one.
            profile = OpenAIModelProfile(openai_chat_supports_multiple_system_messages=False)

        return OpenAIChatModel(model_name, provider=provider, profile=profile)


agent_settings = AgentSettings()
