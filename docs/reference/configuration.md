---
render_macros: false
---

# Configuration

The agent reads process environment variables at import time. The application does not automatically load `.env`.
`uv run --env-file .env ...` loads it for a source launch; Docker Compose's `env_file` passes it to a container.
See [Run the agent with your Orchestrator Core](../getting-started.md) for setup.

## Connection

| Variable | Default | Description |
| --- | --- | --- |
| `DATABASE_URI` | *(required in standalone mode)* | PostgreSQL connection URI for the WFO database. Unset in [substrate mode](#substrate-mode), which does not use PostgreSQL. Prefer the explicit `postgresql+psycopg://` scheme. A bare `postgresql://` also selects psycopg with the SQLAlchemy 2.1 version locked on `main` |
| `WFO_CORE_MCP_URL` | `http://localhost:8080/mcp` | URL of the Orchestrator Core MCP server that serves the domain tools the agent calls |
| `WFO_CORE_API_URL` | *(derived)* | Base URL of Core's REST API, where a chat's export file is fetched from. When unset, uses the origin of `WFO_CORE_MCP_URL` |
| `BASE_URL` | `http://localhost:8080` | Public URL of the agent, advertised in the A2A agent card |

## Model

| Variable | Default | Description |
| --- | --- | --- |
| `AGENT_MODEL` | `openai:gpt-6.1-terra` | LLM in `provider:model` format |
| `AGENT_API_BASE` | *(none)* | Base URL of an OpenAI-compatible provider, or the Azure endpoint |
| `AGENT_API_KEY` | *(none)* | API key for the provider |
| `AGENT_API_VERSION` | *(none)* | API version for Azure OpenAI, for example `2024-12-01-preview` |
| `AGENT_MODEL_SETTINGS` | `{"openai_reasoning_effort": "none"}` | JSON object of [model settings](#model-settings) sent with every model request |

When `AGENT_API_BASE`, `AGENT_API_KEY` and `AGENT_API_VERSION` are all unset, the provider reads its own environment
variable for the key, such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. An `openai:` model is always built as an OpenAI
chat model, the same way as behind a custom endpoint, so the default runs what the eval measures.

When one of them is set, the `azure:` prefix in `AGENT_MODEL`, or a set `AGENT_API_VERSION`, selects the Azure OpenAI
provider. Otherwise the custom path always constructs an OpenAI chat model, even if `AGENT_MODEL` names another
provider. An empty environment value is still set; only unset values select the native provider path.

See [How to change the language model](../guides/own-llm.md) for examples and provider dependencies.

### Model settings

`AGENT_MODEL_SETTINGS` is a JSON object of pydantic-ai model settings. They are sent with every model request. Empty sends
none, so the provider's defaults apply. The default turns reasoning off: OpenAI's current models reason by default, and
the Chat Completions API then refuses function tools. A model of another provider ignores the key.

```bash
AGENT_MODEL_SETTINGS='{"temperature": 0.2, "thinking": "high", "max_tokens": 4096}'
```

The provider-independent keys are `temperature`, `top_p`, `max_tokens`, `seed`, `timeout`, `parallel_tool_calls`,
`extra_headers`, `extra_body` and `thinking`. `thinking` is the reasoning effort: `false`, `true`, or one of `minimal`,
`low`, `medium`, `high`, `xhigh` and `max`. Settings that belong to one provider carry its name as a prefix, such as
`openai_reasoning_effort` or `anthropic_effort`.

A model ignores a setting it does not support, and the agent does not check the keys, so a misspelled key has no
effect. Reasoning models can reject `temperature`.

## Domain context

| Variable | Default | Description |
| --- | --- | --- |
| `AGENT_DOMAIN_CONTEXT` | *(empty)* | Free text appended to the system prompt, for example identifier conventions and the fields they map to. Empty disables the section |

See [Add domain context](../guides/domain-context.md).

## Authentication

| Variable | Default | Description |
| --- | --- | --- |
| `OAUTH2_ACTIVE` | `true` | Authenticate incoming requests with OIDC |
| `OAUTH2_AUTHORIZATION_ACTIVE` | `true` | Authorize authenticated incoming requests with an Open Policy Agent (OPA). Only applies when `OAUTH2_ACTIVE=true`. Set to `false` if you do not run OPA |
| `OPA_URL` | *(none)* | OPA decision endpoint. Required when `OAUTH2_ACTIVE=true` and `OAUTH2_AUTHORIZATION_ACTIVE=true`; without it protected requests fail with 503 |
| `OAUTH2_OUTBOUND_ACTIVE` | *(unset)* | Enable service-account client-credentials authentication to Core. When unset it follows `OAUTH2_ACTIVE`; it does not suppress forwarding a user token bound to a run |
| `OIDC_BASE_URL` | *(none)* | Provider base URL accepted by `oauth2_lib`; this agent resolves discovery and userinfo through `OIDC_CONF_URL` |
| `OIDC_CONF_URL` | *(none)* | OIDC discovery document URL. Required when `OAUTH2_ACTIVE=true` |
| `OAUTH2_RESOURCE_SERVER_ID` | *(none)* | Client id used for the outbound service account's client-credentials grant |
| `OAUTH2_RESOURCE_SERVER_SECRET` | *(none)* | Client secret used for the outbound service account's client-credentials grant; inbound userinfo lookup does not use these client credentials |
| `OAUTH2_TOKEN_URL` | *(none)* | Token endpoint for the outgoing client-credentials requests. Required when outgoing authentication is on |

## Observability

| Variable | Default | Description |
| --- | --- | --- |
| `LANGFUSE_ENABLED` | `false` | Send OpenTelemetry traces to Langfuse. Needs the `langfuse` extra and `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` |
| `OTEL_ENABLED` | `false` | Export OpenTelemetry traces over OTLP, for example to a collector. Needs the `otel` extra (the `langfuse` extra contains the same packages) and is configured by the standard `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_SERVICE_NAME` and `OTEL_RESOURCE_ATTRIBUTES` variables. Ignored with a warning when `LANGFUSE_ENABLED` is set |

See [How to configure authentication and authorization](../guides/secure-agent.md) and [How to trace the agent](../guides/tracing.md).

## Concurrency

| Variable | Default | Description |
| --- | --- | --- |
| `WEB_CONCURRENCY` | `1` | Number of uvicorn worker processes. Read by uvicorn itself, so it applies to the container's default command and to `uvicorn orchestrator_agent.app:app` alike; `--workers` overrides it. The default is one process because of the in-memory state listed under [Worker processes](runtime.md#worker-processes): read it before you raise it |
| `EVENT_LOOP_STALL_SECONDS` | `5` | Log a warning with the stack of the blocking code when the event loop of a process has not turned for this many seconds, and again for every further period the block lasts. `0` turns the watchdog off. See [Concurrency and the event loop](runtime.md#concurrency-and-the-event-loop) |
| `A2A_TASK_DEADLINE_SECONDS` | `540` | The longest an A2A task may run. At the limit the run is cancelled and the task ends with the tool results gathered so far, marked as incomplete; with none it fails. Keep it below the caller's timeout (kagent's remote-agent tool waits 600 s). `0` turns the limit off. See [Cancellation and time limit](runtime.md#cancellation-and-time-limit) |

## Substrate mode

The agent as a kagent 1.0 Harness runtime. See [How to run the agent as a kagent Harness](../guides/kagent-harness.md).

| Variable | Default | Description |
| --- | --- | --- |
| `AGENT_MODE` | `standalone` | `standalone` is the HTTP service with the AG-UI, A2A, chat completions and MCP adapters. `substrate` runs the agent as a kagent BYO runtime: private A2A over gRPC, no inbound authentication and no PostgreSQL (leave `DATABASE_URI` unset). It needs the `substrate` extra, which the `-substrate` image has. Explicit only: never detected. Any other value fails startup |
| `SUBSTRATE_DATA_DIR` | `/data` | Where substrate mode keeps the conversation memory, under `orchestrator-agent/conversations/`, the record written ahead of each workflow start (so an approval given again never starts it blindly), under `orchestrator-agent/started/` (the volume must allow hard links), and the cached kagent bootstrap bundle. Put it on the Actor's persistent volume so that checkpoints and forks carry the memory. Startup fails when it is missing or not writable. Only read in substrate mode |

Kagent sets `KAGENT_BOOTSTRAP_JSON`, `KAGENT_IDLE_TIMEOUT` and `KAGENT_DRAIN_TIMEOUT` for each Actor; do not set them by
hand. The Langfuse and OpenTelemetry tracing and the event-loop watchdog are not set up in substrate mode.

## Result tables

| Variable | Default | Description |
| --- | --- | --- |
| `RESULT_TABLE_ROW_CAP` | `50` | The most rows of a search result the reply shows in its table; a longer result is cut off with a `_Showing N of M._` note (the rows are still saved to the scratch file when that is on). Set it high enough for a caller to narrow a result down by title. Grouped aggregations are not capped |

## Conversation scratch space

Off unless `SCRATCH_DIR` is set. When it is, the agent saves the rows of the final tool round of an A2A answer as CSV files, in a folder per conversation on a volume shared with the calling agent (only when an agent calls: the request header `x-kagent-source` is `agent`), so that agent's sandboxed Python can read them instead of having the model retype them. Only a conversation whose id is a UUID gets a folder: `<SCRATCH_DIR>/<conversation id>/`, with the id in lowercase and hyphenated. A file is `q-<query_id>.csv`, or `<tool>-<random>.csv` when the result has no query id.

| Variable | Default | Description |
| --- | --- | --- |
| `SCRATCH_DIR` | unset | Root of the scratch space on the shared volume. Unset turns the feature off |
| `SCRATCH_MAX_FILE_BYTES` | `20000000` | Largest CSV file that is saved. A larger result is not written, and the reply says so |
| `SCRATCH_VIRTUAL_DIR` | `/data` | The path of the conversation folder inside the caller's sandbox. Only written into the reply text |
| `SCRATCH_REPLY_TABLE_MAX_ROWS` | `100` | A table in the reply with more data rows than this is cut down to a preview, when its rows are saved |
| `SCRATCH_REPLY_PREVIEW_ROWS` | `20` | The number of rows a cut-down table keeps |

## LibreChat

The keys of `librechat.yaml` that the agent relies on. The full example is `examples/librechat.yaml` in the
repository, and [Connect LibreChat](../guides/librechat.md) walks through it.

| Key | Value | Why |
| --- | --- | --- |
| `endpoints.custom[].baseURL` | `http://<agent>:8080/v1` | The agent's OpenAI-compatible endpoint |
| `endpoints.custom[].models.default` | `['wfo']` | The one model id the agent serves |
| `endpoints.custom[].titleConvo` | `false` | Otherwise LibreChat asks the agent for a chat title before the first answer |
| `endpoints.custom[].headers.X-Conversation-Id` | `'{% raw %}{{LIBRECHAT_BODY_CONVERSATIONID}}{% endraw %}'` | The agent keeps a conversation's memory and its open form under this id |
| `modelSpecs.list[].askUserQuestion` | `true` | Offers the ask-user tool to the agent, which shows the approval of a workflow start. Without it a form is prepared, not started. Needs LibreChat 0.8.8 or later |
| `endpoints.custom[].headers.Authorization` | `'Bearer {% raw %}{{LIBRECHAT_OPENID_ACCESS_TOKEN}}{% endraw %}'` | Forwards the signed-in user's token to Core, independently of the inbound and service-account authentication toggles. Required to pass the agent's inbound check when `OAUTH2_ACTIVE=true` |
