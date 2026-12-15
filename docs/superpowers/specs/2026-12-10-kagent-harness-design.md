# kagent 1.0 Harness (substrate mode) — Design

**Date:** 2026-12-10
**Status:** Approved (2026-12-10)

> **Note (rebased onto #120, 2026-12-14):** the earlier human-in-the-loop transports (`adapters/hitl.py`,
> `KagentHitl`) were replaced on `main` by pydantic-ai's tool approval: the start of a workflow is the
> `start_workflow` tool, and over A2A `adapters/a2a/kagent.py` turns the run that stops on it into an
> `input-required` pause and reads the decision on the same task. Where this design says `KagentHitl`, read that
> approval; the substrate executor reuses it as is, and the invariants below (commit after the boundary
> `UpdateTask`, before `SettleTask`, for completed and input-required boundaries alike) hold for it.

> **Note (2026-12-14, owner decisions and the effect ledger):** the owner accepted the Harness setting
> `OAUTH2_OUTBOUND_ACTIVE=false`: the startup check of Core's tool list goes out without an `Authorization` header,
> and runs always use the person's token. What stays unconfirmed is only whether Core accepts that tokenless tool
> listing (a 401 or 403 fails startup; `verify_tool_contract` skips only transport errors); the gate checks it
> (question 8). The double start after a failed boundary (§6) is fixed by an effect ledger (ruling R26), made
> write-ahead after review (ruling R28), with its classification narrowed after a second review (ruling R30):
> before `create_workflow`, an `attempting` record is written durably on `/data`
> (`orchestrator-agent/started/<sha256(conversation)>/<sha256(tool call id)>.json`, atomic, only where the call has no
> record, outside the staged memory); a process Core answered makes it `started` (process id and the exact result the
> model was told). It is removed only when the call never left the agent (no person's token). Any other outcome
> leaves it: Core's refusal included, since a timeout, a dropped connection and an error after Core committed the
> process reach the agent in the same forms as a refusal (pydantic-ai's `ModelRetry`). The same tool call approved
> again reads the record and never calls Core: `started` returns the recorded result, `attempting` says the outcome is
> unknown and the person must check Core (a new request is a new tool call, which the ledger does not stop); a record of another
> workflow, or an inconsistent one, fails the turn. A rejection of a call with a record says the start was made, or
> may have been, keeping the person's words (ruling R29). Rejected: checking Core before starting (`create_workflow`
> has no idempotency key, so there is nothing reliable to look up) and committing the memory although the boundary
> failed (memory would then be ahead of kagent's task for everything else). Limits: a write of the attempt that fails
> starts nothing; an update that fails after the start leaves `attempting`, so a replay is refused as unknown; a
> refusal that created nothing also refuses a replay of that call (safe over convenient); an unreadable record fails
> every later decision on that start, a rejection too, until an operator looks at it; a fork copies the pending start
> with its ledger, so approving it in both starts twice; a restore rewinds the ledger with the memory while Core is not
> rewound; one small file per start, never cleaned up. Standalone mode has no ledger: any failure of the approving
> turn after the start (model error, deadline, cancel, failed commit) shows the approval again. After the fourth
> review (ruling R31): the start's re-read of its pages after a failed create is guarded, in both modes, so the form
> closes (also when the re-read fails) and a `ModelRetry` from the re-read cannot make the model retry the start as a
> new call; with a ledger the failed start tells the model the start may have reached Core and the person must check
> before asking again; the attempt is placed with a hard link, so `/data` must allow them. Named follow-ups found in
> that review and not fixed here: a page Core rejects after a failed create is reopened and can lead to a new approval
> in the same turn; the approval card carries no warning after an uncertain start; two `start_workflow` calls in one
> model response leave the conversation stuck (the adapters answer only the last call) and, if both were approved,
> would both create (the same on `main`); a replay without the HITL extension is told "nothing was started".

## Intent

kagent 1.0 runs agents as **Sessions**: each Session is one **Actor** on a **WorkerPool** (Substrate), with a durable
`/data` volume, snapshots, and checkpoints/forks. An `Agent` pairs an `AgentTemplate` with a **`Harness`**
(`api.kagent.dev/v1alpha3`), and a Harness selects one runtime: `kagent`, `codex`, `claude` or `byo`.

Today this agent reaches kagent only as a remote A2A tool: kagent calls our HTTP service, which keeps its A2A task
store in process memory and its conversation state in Postgres. That works, but the agent cannot be a Session:
it cannot be suspended, snapshotted, checkpointed or forked.

This design adds a **substrate mode**: the same image, run with `AGENT_MODE=substrate`, behaves as a kagent BYO
runtime, so a `Harness` of the `byo` variant can run it and every Agent that selects that Harness gets Sessions,
snapshots and forks for the WFO search agent.

The deliverable is the mode itself, a container image built with its dependencies, and a `Harness` manifest
(plus an example `Agent`) that pins that image by digest.

## Goals

- A BYO-compatible runtime inside this repo's image, **switched on by one setting** (`AGENT_MODE=substrate`).
- **Thin first**: the turn logic (`run_turn`, skills, tools, form fill, rendering) is reused unchanged. New code is
  transport glue, a task-store client, a drain/idle lifecycle, and a state backend.
- **Snapshot-correct**: after a checkpoint restore or a fork, the agent's conversation memory is exactly what it was
  at that checkpoint, because it is stored in the Actor's own durable volume rather than beside it.
- Core sees each call as **the person who asked**, as in standalone mode: the person's token reaches Core through
  kagent's `token_propagation` (decided by the user).
- Existing behaviour is untouched when the mode is off.

## Non-goals (for the first version)

- Driving prompt, model, tools or skills from the `AgentTemplate`/`ModelConfig`. BYO makes them optional; this agent
  keeps configuring itself from its own settings.
- AG-UI, OpenAI chat completions, MCP server and chats API in substrate mode. Only the private A2A gRPC surface
  and health/readiness exist.
- Multiple replicas of one Session (a Session is one Actor).
- Porting `kagent.dev/extensions/hitl/v1` handling beyond what the existing `KagentHitl` transport already does
  (it is reused as is; see "Turn execution").

## Anti-goals (would be a failure even if it technically works)

- Any change to standalone behaviour, endpoints, settings defaults, or the default image's dependencies.
- A Core call that silently runs as the service identity. Standalone falls back to the service (client-credentials)
  token when no person's token is bound; **substrate mode must not**: with no person's token the call fails with a
  clear error instead.
- A fork that silently starts with another conversation's memory, or a checkpoint restore after which the agent
  remembers turns kagent has forgotten.
- Depending on kagent packages that are not published (`kagent-proto` is not on PyPI), or on network access that a
  sandboxed Actor does not have, without saying so.

## Constraints and facts (verified 2026-12-10, kagent `main`)

Sources: `proto/kagent/runtime/v1/task_store.proto`, `proto/kagent/runtime/v1/bootstrap.proto`,
`python/packages/kagent-core/src/kagent/core/a2a/_task_store.py` in kagent-dev/kagent, and kagent's architecture
docs (`configuration-and-compilation.md`, `runtime-and-lifecycle.md`, `process-configuration.md`). kagent is alpha;
treat the contract as moving.

- **Harness (BYO):** requires `workload.image` (pinned `@sha256:<64 hex>`) and `workload.command`; `workload.args`
  and `env` (literal values) are optional. `substrate.workerPoolRef` and `snapshotPolicy.location` configure where
  Actors run and where snapshots go.
- **Runtime surface:** A2A **gRPC on port 80** (private; clients never receive Actor addresses, the gateway dials them
  through a router with the controller's SPIFFE identity), readiness **`/readyz` on port 8081**. The kagent-adk image
  also serves an HTTP listener on 8080.
- **Configuration:** immutable bootstrap bundle (`BootstrapBundle{format_version, revision, config_json,
  agent_card_json, sha256}`) identified by `KAGENT_BOOTSTRAP_JSON`; `config_json` holds `runtime.{control_plane_url,
  gateway_url, name, namespace, log_level, port, max_content_length, token_propagation, ...}`. Configuration is not
  passed through env vars.
- **Persistence:** tasks must be stored through `kagent.runtime.v1.TaskStoreService` at `runtime.control_plane_url`;
  "an upstream A2A server with only an in-memory store is insufficient".
- **Identity and auth to the control plane:** the Session id is read from `/run/kagent/identity/name`
  (`session-<uuid>`); every TaskStore call carries `authorization: Bearer placeholder` metadata that Substrate
  replaces with the Actor's JWT.
- **Durable state:** Substrate mounts a durable volume at `/data` for the Actor and snapshots it with the Actor
  (checkpoints are named boundaries with a matching snapshot). Whether `/data` is mounted for a BYO workload is
  documented for kagent's own runtimes and BYO session storage (`/data/sessions.db`); not yet confirmed for our image.
- **This repo already has what the SDK needs:** `a2a-sdk` 1.3.0 is installed, and the adapter uses its 1.x API. The
  SDK ships `a2a.server.request_handlers.GrpcHandler`, `DefaultRequestHandlerV2`, the `lf.a2a.v1` stubs
  (`a2a.types.a2a_pb2`, `a2a_pb2_grpc`) and a `grpc` extra (`grpcio`, `grpcio-tools`, `grpcio-reflection`).
  `grpcio` itself is not installed today.

### The TaskStore contract

| RPC | Meaning |
| --- | --- |
| `CreateTask(session_id, task, dispatch_id?)` | Persist a new `lf.a2a.v1.Task`; retrying the same payload returns the original version |
| `UpdateTask(session_id, task, expected_version, event?, dispatch_id?)` | Optimistic save; retrying the same expected version and payload returns the original committed version |
| `GetTask`, `ListTasks` | Read; `GetTask` returns `StoredTask{task, version}`; `NOT_FOUND` means "new" |
| `SettleTask(session_id, task_id, version)` | "Execution has stopped at this version": publishes task state and history atomically |
| `ReportIdle(session_id)` | Ask the control plane to suspend a Session whose runtime woke with no work; `ABORTED`/`FAILED_PRECONDITION` mean busy, retry |

Rules the runtime must keep (from kagent's reference client):

1. Refuse a send before anything is persisted when draining (`UnsupportedOperationError("KAGENT_RUNTIME_DRAINING")`)
   or when the session already has active work (`"session already has active work"`), so the gateway may retry.
2. The first save (SUBMITTED/WORKING) must reach the store **before any native work**, so checkpoint and lifecycle
   transactions can see active work.
3. Every save is `UpdateTask(expected_version)`; versions are per request and re-read after a restore or fork
   (a fork receives new public context and task ids).
4. A boundary state (completed, canceled, failed, rejected, input-required, auth-required) is published only after the
   native run has fully stopped, then `SettleTask(version)`.
5. Retry `UNAVAILABLE`/`DEADLINE_EXCEEDED` with backoff (4 attempts, 0.1 s doubling); do not retry other errors. After
   a failed or uncertain save, stop the native run: it must not keep issuing tool work.
6. Forward the `x-kagent-dispatch-id` request header as `dispatch_id` on the first save.
7. On SIGTERM: refuse new sends, let the run finish, abort it after a timeout with a FAILED status telling the user
   to resend, then `ReportIdle`. An actor that wakes with no work reports idle after a timeout.

## Approaches considered

**How to be a harness.**

- **A. Harness runtime in this repo's image, written against kagent's wire contract (chosen).** One image and one
  release; matches the repo's precedent of mirroring kagent's HITL wire shapes (`adapters/a2a/kagent.py`) instead of
  depending on kagent's Python packages. Cost: we track an alpha contract ourselves.
- **B. Build on kagent's published Python runtime (`kagent-core`/`kagent-adk`).** kagent maintains the TaskStore and
  bootstrap code, but `kagent-core` depends on `kagent-proto`, which is not published (PyPI 404), and pulls an
  OpenTelemetry stack. Rejected while `kagent-proto` is unpublished.
- **C. Forwarding host** (kagent-adk in the Harness, forwarding to the existing HTTP service). Thinnest, but a snapshot
  would capture only the forwarder. Rejected: defeats sessions and snapshots.

**Where conversation state lives under snapshots/forks.**

- **(a) Keep Postgres**, keyed by session. Least work; a checkpoint restore rewinds kagent's tasks but not our rows,
  and a fork starts empty. Rejected.
- **(b) The Actor's durable `/data` volume (chosen).** Follows checkpoints and forks exactly. Cost: a second
  persistence backend, and these conversations are not visible to the chats API or AG-UI thread listing (not exposed
  in this mode anyway).
- **(c) Rebuild from kagent's task history.** Always consistent but lossy: plans and tool results are not in the A2A
  history. Rejected.

**How the harness is selected: a mode of the same app (chosen by the user)**, not a separate entrypoint or program.
`AGENT_MODE=substrate` switches it on; unset or `standalone` (the default) leaves everything as it is. The Harness
supplies the env value, so no image or command differs from the standalone service apart from `env`.

## Design

### 1. The mode

- `AgentSettings.AGENT_MODE: Literal["standalone", "substrate"] = "standalone"`. Explicit, never auto-detected
  (an accidental `/run/kagent/identity` must not change behaviour).
- `app.py` branches in `lifespan` and nowhere else it can avoid. Standalone code paths are not edited beyond the
  branch. In substrate mode the app mounts only health routes; it does not mount A2A HTTP, chat, AG-UI, MCP or the
  chats API, and it does not add `AuthMiddleware` (access is the platform's mTLS/SPIFFE boundary, not ours).
- All substrate code lives in a new package `orchestrator_agent/substrate/` and is imported lazily inside the
  branch, so the default image never imports `grpc` or the generated kagent stubs.
- If the mode is on and its dependencies are missing, startup fails with a clear message (not a warning).

### 2. Packaging (follows the `langfuse`/`otel` precedent)

- New optional extra `substrate = ["a2a-sdk[grpc]>=1.1.5,<2"]` (adds `grpcio`); `grpcio-tools` goes in the dev group
  for stub generation only.
- Vendored protos `task_store.proto` and `bootstrap.proto` (copied from kagent with the commit they came from
  recorded in a header comment) and their **generated Python stubs committed**, with a script and a CI check that the
  committed stubs match the protos. `a2a.proto` is not vendored: the SDK's `a2a.types.a2a_pb2` is used. The
  `buf/validate` option imports are removed or satisfied for generation; the client does not validate requests (the
  server does).
- CI gets a third image variant `substrate` (`--extra substrate`) next to `default` and `langfuse`, pushed the same
  way. The Harness uses the `substrate` variant. (`default` also works, but fails fast in this mode as above.)

### 3. Runtime startup (substrate mode)

1. Resolve the bootstrap bundle from the descriptor in `KAGENT_BOOTSTRAP_JSON` (see "Reference findings"), verify its digest; parse `config_json.runtime`
   (control plane URL, port, log level, name, namespace) and `agent_card_json` (served as the Agent Card).
2. Start the A2A gRPC server on `runtime.port` (80) using the SDK's `GrpcHandler` over `DefaultRequestHandlerV2`
   with the **`KAgentTaskStore`** (below) and our executor.
3. Start the readiness server on 8081 (`/readyz`). Ready means: bootstrap loaded, tool contract verified
   (`verify_tool_contract`), gRPC server listening. The exact readiness semantics kagent expects (for example, whether
   it must stay down while draining) follow `go/adk/pkg/taskstore/readiness_test.go`.
4. Keep `init_database` only if something besides conversation state still needs the database (see "State").

### 4. `KAgentTaskStore`

A Python class implementing the SDK's `TaskStore` over `TaskStoreService`, following kagent's reference
(`_task_store.py`) and the seven rules above. It lives in `substrate/task_store.py`. Per-request version tracking
sits in the SDK's call-context state, as in the reference. The session id comes from the identity file, read once and
validated as `session-<uuid>`.

### 5. Turn execution

- A `SettledExecutor` wrapper around the existing `WFOAgentExecutor` provides rules 2 and 4: it enqueues the first
  save and waits for it before running, holds the boundary event until the run has stopped, and serializes executions
  with one lock per actor.
- This is the same structure kagent's own reference client uses on the same SDK (`kagent-core` requires
  `a2a-sdk>=1.1.5`): `_SettledExecutor` wraps the agent executor, and a `BoundaryQueue` holds the final event until the
  run has stopped, over `DefaultRequestHandlerV2` with the `KAgentTaskStore`. The wrapper approach is therefore known
  to work; if our SDK version still diverges from it, the fallback is a thin handler subclass, as the reference does
  (`_PersistingRequestHandler`), not a rewrite.
- In substrate mode the executor does **not** use the standalone concurrency behaviour: no "newest request supersedes
  older ones", no parallel requests merging memory (the one-active-turn rule replaces both; a concurrent send is
  refused with "session already has active work"). The per-conversation lock registry is unused.
- The conversation key is still computed by the adapter's `_conversation()` (lineage headers, else A2A context id),
  so a parent that forwards its chat id keeps getting its own conversation; what changes is where that conversation
  is stored.
- `A2A_TASK_DEADLINE_SECONDS`, cancellation, scratch files, HITL (`KagentHitl`) and form fill behave as today; the
  deadline remains below the caller's 600 s limit.
- `x-kagent-dispatch-id` is passed from the gRPC metadata to the store (rule 6).
- **Outbound identity:** the executor binds the person's token (`bind_outbound_token`) for the run, taking it from
  where kagent's `token_propagation` puts it (the builder confirms the carrier: gRPC metadata or message, and the
  `config_json.runtime.token_propagation` fields). The standalone message-parsing path (`_parse_auth_token`) is not
  used in this mode unless the carrier turns out to be the message. In substrate mode the service-token fallback in
  `mcp_client` (and the HTTP fetches that share its token selection) is **disabled**: a run with no bound token ends
  as a failed task with a message saying no person's token arrived. This applies to Core's MCP, the form-option and
  export fetches alike.

### 6. State: `/data` backend

- Extract a small persistence interface from `PostgresStatePersistence` (the calls the executor makes:
  `load_thread`, `save_turn`, `snapshot`, plus `StoredThread`), implement it twice: the existing Postgres class, and a
  new **file-backed** class used in substrate mode.
- Root: new setting `SUBSTRATE_DATA_DIR` (default `/data`). In substrate mode startup **fails** if the root is missing
  or not writable. There is no fallback to an ephemeral directory: that would run "fine" and lose memory on the
  first restore, which is the anti-goal. *(builder-check answer, my call)*
- Per-conversation files are kept whether a Session receives one parent chat or several: the conversation key logic
  is unchanged, so correctness does not depend on the open cluster question. *(my call)*
- Layout: `<SUBSTRATE_DATA_DIR>/orchestrator-agent/conversations/<sha256(conversation key)>.json`, written atomically (write to a
  temp file in the same directory, `fsync`, rename), holding the same `SearchState` JSON the Postgres snapshot holds
  (`snapshot_data`), so `read_state`'s tolerance for older shapes is reused.
- **Ordering:** the state is written before the final event is published and before `SettleTask`, so a checkpoint
  taken at any boundary contains the turn's memory.
- **Memory behind kagent is safe for reads; the one Core write is protected by a write-ahead record on `/data`, per
  tool call, so a replayed approval does not start twice** *(added 2026-12-14, after review; fixed the same day,
  write-ahead after the second review, narrowed after the third, the re-read path closed after the fourth)*: a turn
  whose boundary does not settle keeps no memory, also when it already called Core. A failed boundary after an
  approved start leaves the memory at "waiting for approval", and the same start is shown again. The start was
  recorded on `/data` before Core was called, apart from the memory, so approving the same approval again returns the
  recorded result, or says the outcome is unknown, and never calls Core. Only a call that never left the agent removes
  its record; any answer or failure from Core keeps it, and the model is told with the failed start that it may have
  reached Core (ruling R31). After a failed start the form closes, also when the page re-read fails, so a failed
  re-read does not invite a fresh approval (a page Core rejects is reopened and can: see the note at the top). Limits (see the note at the top): a new request is a new tool call, which the ledger
  does not stop (the person is told to check Core first); a failed update after the start, and a refusal that created
  nothing, make a replay "unknown"; a record on disk while the start said "not made" makes a replay a spurious
  "unknown"; an unreadable record blocks the start until an operator looks; `/data` must allow hard links; a fork
  copies the pending start with its ledger; a restore rewinds the ledger, not Core; no cleanup. Standalone has no
  ledger: any failure of the approving turn after the start shows the approval again.
- With one active turn per Session the merge step (`merge_turn`) is a no-op in this mode.
- Everything Postgres was used for besides conversation memory (read from `run_turn`'s use of `db.session`) is decided
  by the builder. **Preferred:** if nothing else needs it, `DATABASE_URI` is not required in substrate mode, which
  also removes Postgres from the Actor's required egress.

### 7. Drain and idle

- SIGTERM handling runs in the lifespan shutdown: set `draining`, wait for the active turn (bounded), abort it with
  the "send again" FAILED message, then `ReportIdle`. uvicorn's graceful-shutdown timeout and the pod's termination
  grace period must exceed the drain timeout; the Harness manifest sets what is needed.
- (Superseded by "Reference findings": the idle and drain timeouts are the controller's `KAGENT_IDLE_TIMEOUT` and
  `KAGENT_DRAIN_TIMEOUT` env vars, not a new setting.) An actor that wakes with no work reports idle after `SUBSTRATE_IDLE_SECONDS` (new setting, default taken from
  kagent's reference, the builder reads the default from `_idle.py`).

### 8. The artefact

- Image: `substrate` CI variant. The push job writes the image digest and a **ready-to-apply `Harness` manifest with
  that digest filled in** to the job summary. *(my call)*
- The `harness.yaml` in the repo keeps a visible placeholder (`@sha256:REPLACE_WITH_DIGEST`); a digest committed to
  the repo would always describe an older build. Applying the manifest needs a pushed image, so that step is the
  operator's, not the plan's.
- `deploy/kagent/harness.yaml` (new): a `Harness` of the `byo` variant: `workload.image` (`@sha256:` placeholder),
  `workload.command` identical to the Dockerfile `CMD`, `env: AGENT_MODE=substrate` and the agent's other settings as
  literal values, `substrate.workerPoolRef`, and `snapshotPolicy.location`. Secrets (API keys, tokens) are **not**
  literal env values; how a BYO Harness receives them is an open item below.
- `deploy/kagent/agent.example.yaml`: an `Agent` with `harnessRef` and a minimal `AgentTemplate`.
- Docs: a guide `docs/guides/kagent-harness.md` and rows in the configuration reference for the new settings.

## Testing

- Unit: `KAgentTaskStore` against an in-process fake `TaskStoreService` (grpc `aio` server on a local port), covering
  create/update versioning, conflict, retry of `UNAVAILABLE`, NOT_FOUND→new, the settle order, dispatch id, failed-save
  stops the run, drain refusal, busy refusal, idle report.
- Unit: the file backend (atomic write, concurrent read, corrupt file, older state shape), and that the Postgres and
  file backends satisfy the same interface tests (parametrized).
- Integration: a gRPC A2A client sends a message to the running mode with the fake store; one turn ends in
  `COMPLETED` after `SettleTask`; an input-required form turn settles and resumes on the same task.
- A guard test that, with `AGENT_MODE` unset, importing and starting the app imports no substrate module.
- Unit: with no person's token in substrate mode, a Core call fails the task with the "no token" message and never
  uses the service token; with `AGENT_MODE` unset the fallback is unchanged (parametrized).
- **Acceptance (decided by the user): a manual run on a real kagent 1.0 cluster is required to close the work.** The
  fake-store suite is necessary but not sufficient: it encodes the contract as read from kagent's docs and protos, and
  kagent is alpha. The run, which the plan turns into a short runbook and which uses a person's real token:
  create a Session, send a turn that makes a Core call as that person, checkpoint, send another turn, restore the
  checkpoint and confirm the agent's memory matches the checkpoint (not the later turn); fork and confirm the fork has
  the parent's memory at the checkpoint and diverges after; send a concurrent turn and see it refused; delete the
  pod mid-turn and see the drain ("send again"). The repo owner (the user) runs it on their cluster; the plan
  must hand them the runbook and must not mark the work done before it has run.

## Left to the builder

- The delivery format of `KAGENT_BOOTSTRAP_JSON` (path or inline) and the `config_json` fields we must honour
  (`token_propagation`, `max_content_length`): read kagent's `go/adk` and `python/packages/kagent-core` loaders.
- Whether `DefaultRequestHandlerV2` with a custom `TaskStore` and `GrpcHandler` is what kagent's gateway expects
  (the reference client subclasses it); confirm with the SDK source.
- Generating the stubs so their imports resolve against `a2a.types.a2a_pb2` (package `lf.a2a.v1`).
- Which parts of the DB remain needed (section 6) and the resulting `DATABASE_URI` requirement.
- `/readyz` semantics, idle timeout default, and graceful-shutdown timings.
- Which carrier `token_propagation` uses for the person's token and what the runtime config says about it
  (section 5 fixes the behaviour; the carrier is the builder's to find).

## Reference findings (2026-12-10, after approval, from kagent's `kagent-core` runtime)

Read while planning; they correct or sharpen the sections above.

- **Bootstrap.** `KAGENT_BOOTSTRAP_JSON` is a small JSON *descriptor*
  `{format_version: 1, revision, sha256, control_plane_url}`, not the bundle. The runtime uses the cached bundle at
  `/data/kagent/bootstrap/bundle.pb` when its revision matches, else fetches it from `BootstrapService.GetBootstrapConfig`
  (20 s budget, retry on UNAVAILABLE/DEADLINE_EXCEEDED, same `Bearer placeholder` metadata), verifies it, and saves it
  atomically. The digest is SHA-256 over `format_version` (u32 big-endian) then, for `revision`, `config_json`,
  `agent_card_json`, a u64 big-endian length and the bytes. kagent's own runtime writes under `/data`, which is
  evidence that `/data` exists for session runtimes (not yet proof for BYO).
- **Timeouts.** The controller passes `KAGENT_IDLE_TIMEOUT` (a Go duration; unset or invalid means idle reporting
  off) and `KAGENT_DRAIN_TIMEOUT` (default 1200 s) as env vars. There is no `SUBSTRATE_IDLE_SECONDS` setting.
- **Readiness and idle.** `/readyz` on 8081 is a bare asyncio listener answering `GET /readyz`, opened only after the
  gRPC port is bound; each successful probe marks a wakeup that arms the idle timer.
- **Drain.** After SIGTERM a session runtime must keep serving until it is suspended: exiting first crashes the Actor
  and loses its turn. The runtime exits at once only on a second SIGTERM, or when the control plane will not suspend
  it (`ReportIdle` failed for good). With uvicorn as the host this drain runs inside the lifespan shutdown and blocks
  there; whether a second SIGTERM then ends the process is checked at the cluster gate.
- **Call context.** gRPC invocation metadata becomes `call_context.state["headers"]` (lower-cased), and `x-user-id`
  becomes the call's user. That is the structure our executor already reads (`_headers`), so `x-kagent-source`, the
  lineage headers and `x-kagent-dispatch-id` need no new reading code. A client that disconnects does **not** cancel
  the run in kagent's runtime, so our `CancelOnDisconnectRequestHandler` behaviour is not ported.
- **`token_propagation` is not what the doc assumed.** `config_json.runtime.token_propagation.enabled` appears to
  govern kagent's own runtime forwarding *its* service-account token and an `X-User-Id` on outgoing calls (see
  `go/adk/pkg/auth/token.go`); nothing found says it delivers the person's OIDC token. The decision "Core sees the
  person, never the service" stands and is implemented fail-closed, but **whether any carrier delivers the person's
  token to this runtime is unverified and is a gate question**. If none does, v1 cannot call Core as the person; the
  options then are the message-metadata path the standalone mode already reads (`auth_token`), or Core accepting a
  kagent identity plus `x-user-id`, and that is a decision to bring back to the user, not to make in the plan.

## Order of work

**Amended 2026-12-10 (while planning).** The cluster cannot be asked anything until a runtime that speaks the
contract exists, so the gate comes after a thin vertical slice (stubs, task store, bootstrap, serve, drain) that is
needed anyway; a changed design then costs little. The implementation plan follows this order.

Milestone 0 is a gate, because three answers decide whether sections 6 and 8 hold: against a kagent 1.0 cluster (or
kagent's own test harness), confirm that (1) `/data` is mounted and snapshotted for a BYO workload, (2) a minimal
gRPC A2A server on `DefaultRequestHandlerV2` with a task store is accepted by the gateway, and (3) how LLM and Core
credentials reach a BYO Actor (see below). The design may change after milestone 0; the rest of the plan is ordered:
stubs and `KAgentTaskStore` with the fake store, the state interface and file backend, the executor wrapper, the mode
and lifecycle, then the artefact and docs.

## Open items that need a cluster to answer

- **Credentials.** A Harness `env` takes literal values only, so no API key can be set there. kagent's compilers
  instead inject credentials from the referenced `ModelConfig` and `RemoteMCPServer` secrets: the guest sees the
  placeholder `kagent-credential-injected`, and Substrate substitutes the real value at egress. Whether a BYO Actor
  gets this for the LLM key (and which `ModelConfig` the Agent must reference) is unconfirmed. If it does, `ModelConfig`
  moves into v1 scope despite the non-goal above, and our `AGENT_API_KEY` is the placeholder. Until confirmed, the
  manifest ships without a key and the gap is documented.

- Whether `/data` is mounted for a BYO workload and its size and sync behaviour on snapshot.
- Egress: the Actor is sandboxed (gVisor or microVM) and egress goes through a proxy governed by kagent egress
  policies. Core's MCP and API, the LLM endpoint, and (if still needed) Postgres must be allowed.
- Whether one Session can receive calls for several parent chats (decides whether per-conversation files matter or
  there is effectively one).
- *(added 2026-12-14)* Whether kagent activates its HITL extension on a Session's sends (the one that fills a form and
  the reply that approves its start) and whether that reply carries the person's token: without them a workflow is
  never started (gate question 7, acceptance step 10).
- *(added 2026-12-14)* Whether Core accepts the startup check's tool listing without a token
  (`OAUTH2_OUTBOUND_ACTIVE=false`, accepted by the owner): a 401 or 403 fails startup (gate question 8, acceptance
  step 1).

## Risks

- kagent is alpha; wire shapes and the TaskStore contract may change between releases. Mitigation: the vendored protos
  record their source commit; the fake-store tests encode the rules; the Harness manifest pins the kagent version we
  were tested on.
- Two A2A surfaces in one codebase (HTTP JSON-RPC and gRPC) share the executor. Mitigation: all substrate-only
  behaviour sits in wrappers, and standalone paths are not edited (guard test).
