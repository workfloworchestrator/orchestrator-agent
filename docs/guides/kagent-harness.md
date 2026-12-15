# How to run the agent as a kagent Harness

This guide shows you how to run the Orchestrator Agent as a runtime of [kagent](https://kagent.dev/docs/kagent) 1.0, so
that every conversation is a kagent **Session**: it can be suspended, snapshotted, checkpointed and forked. This is the
agent's **substrate mode**. To let a kagent agent call the agent as a remote tool instead, see
[How to connect another agent over A2A](a2a-planner.md).

!!! warning "Not yet verified on a cluster"
    The code, the manifests and this guide are written against kagent's published protos, its Harness and Agent CRDs
    and the source of its own runtime. kagent is alpha, and **nothing here has run on a kagent 1.0 cluster yet**. The
    cluster check (the *gate*) and the acceptance run are still to be done by the owner of the cluster, with
    [the cluster runbook](kagent-harness-cluster-run.md). The work is not done until the acceptance run has passed.
    Six facts that the cluster has to settle are listed under [What is not known yet](#what-is-not-known-yet).

## What it is

Kagent runs each Session as one *Actor* on a *WorkerPool*. For kagent's managed runtimes, the Actor has a durable
`/data` volume that is snapshotted with it; whether a BYO workload gets the same is not confirmed (see
[What is not known yet](#what-is-not-known-yet)). An `Agent` pairs a template with a **`Harness`** (`api.kagent.dev/v1alpha3`), and a Harness selects one runtime:
`kagent`, `codex`, `claude` or `byo`. In substrate mode this agent is a `byo` runtime: the same container image as the
standalone service, started with `AGENT_MODE=substrate`.

In this mode the agent:

- serves kagent's private A2A gRPC contract (port 80) and `/readyz` (port 8081), plus `GET /health` on 8080 that
  answers without a database. Kagent's control plane, not the agent, holds the A2A tasks.
- keeps each conversation's memory in files under `SUBSTRATE_DATA_DIR` (`/data` by default), so a checkpoint restore
  or a fork brings back exactly the memory of that moment.
- reuses the rest of the agent unchanged: the planner, the skills, the tools and the workflow form fill. The start of
  a workflow needs a person's approval as in standalone mode: a caller that activates kagent's HITL extension gets the
  start as an `input-required` pause and answers it on the same task (see
  [Workflow approval](#workflow-approval)).
- keeps configuring itself from its own [settings](../reference/configuration.md). The prompt, model and tools are
  not driven by the Agent's template.

With `AGENT_MODE` unset (or `standalone`) nothing changes: no substrate code is imported or started.

## Steps

1. **Get the image.** The `substrate` variant of the image is built with the `--extra substrate` dependencies
   (`grpcio`) and published next to the default one by the CI deploy job, with the tag suffix `-substrate`. The default
   image does not contain them and fails at startup in this mode. The tags are the default image's with the suffix
   appended: `latest-substrate`, `sha-<7 hex>-substrate`, and on a release `<version>-substrate` and
   `<major>.<minor>-substrate`. To build it yourself:

    ```shell
    docker build --build-arg UV_EXTRA_ARGS="--extra substrate" -t <registry>/orchestrator-agent:substrate .
    ```

2. **Take the Harness manifest with the image's digest.** A Harness pins its image by digest
   (`@sha256:<64 hex>`). The summary of the CI deploy job of the `substrate` variant prints the pushed digest and
   [`deploy/kagent/harness.yaml`](https://github.com/workfloworchestrator/orchestrator-agent/blob/main/deploy/kagent/harness.yaml)
   with it filled in. The file in the repository keeps the placeholder `REGISTRY/IMAGE@sha256:REPLACE_WITH_DIGEST`,
   because a digest committed to it would describe an older build.
3. **Fill in the rest of the Harness.** Replace `WFO_CORE_MCP_URL`, `AGENT_MODEL`, the worker pool and the snapshot
   location. Leave `workload.command` as it is: it is the image's own command. The variable names in `env` are
   literal values only; do not put a key, token, secret or password there.
4. **Apply the Harness, then the Agent.** The example
   [`deploy/kagent/agent.example.yaml`](https://github.com/workfloworchestrator/orchestrator-agent/blob/main/deploy/kagent/agent.example.yaml)
   selects it with `spec.harnessRef.name`, which cannot be changed afterwards.

    ```shell
    kubectl apply -f harness.yaml
    kubectl apply -f agent.example.yaml
    ```

5. **Allow the Actor to reach what it needs, and give it its credentials.** This is the part kagent decides, and it is
   not confirmed yet: see [What is not known yet](#what-is-not-known-yet).

## The manifests

The Harness is of the `byo` variant. Its shape, taken from kagent's Harness CRD:

| Field | Value |
| --- | --- |
| `spec.byo` | `{}`; selects the BYO runtime |
| `spec.workload.image` | The `substrate` image, pinned by digest |
| `spec.workload.command` | The Dockerfile's command: `uvicorn orchestrator_agent.app:app --host 0.0.0.0 --port 8080` |
| `spec.env` | Literal `name`/`value` pairs. `AGENT_MODE=substrate`, then the agent's non-secret settings |
| `spec.substrate.workerPoolRef.name` | The WorkerPool Actors run on |
| `spec.substrate.snapshotPolicy.location` | Where snapshots are stored |

Every setting of the agent is a plain environment variable, so everything in
[Configuration](../reference/configuration.md) that is not a secret can go into `env`. Leave `DATABASE_URI` **unset**:
PostgreSQL is not used in substrate mode, and an empty value is rejected on import by orchestrator-core's settings.
`KAGENT_BOOTSTRAP_JSON`, `KAGENT_IDLE_TIMEOUT` and `KAGENT_DRAIN_TIMEOUT` are set by kagent for each Actor; do not set
them by hand.

The example sets `OAUTH2_OUTBOUND_ACTIVE=false`, which the owner accepted on 2026-12-14. That turns off the
client-credentials service token, so no client secret is needed. Runs always use the person's token, whatever the
flag says. The one call made without a person, the check of Core's tool list at startup, then goes out without an
`Authorization` header. What is still **unconfirmed** is whether Core accepts that tokenless tool listing: if Core
answers it with 401 or 403, startup fails (the check skips only an unreachable Core). The cluster gate checks it
(item 6 of [What is not known yet](#what-is-not-known-yet)).

The example Agent has `harnessRef.name: orchestrator-agent` and a minimal `template.inline` with a description only; a
`modelConfig` is optional for BYO harnesses.

## What is not available in this mode

Only the private A2A gRPC surface and the health routes exist. These are **not** exposed:

- the AG-UI route and the chats API (so the chat popup does not work against it);
- the OpenAI chat completions endpoint (LibreChat);
- the MCP server;
- the public A2A HTTP endpoint and its agent card routes. The Agent Card kagent's bootstrap carries is served over
  gRPC.

There is no inbound authentication (`AuthMiddleware` is not added): access is kagent's mTLS boundary, as the gateway
dials the Actor. Conversations kept here are not visible to the chats API, which reads PostgreSQL.

## State on `/data`, checkpoints and forks

Each conversation is one file, `<SUBSTRATE_DATA_DIR>/orchestrator-agent/conversations/<sha-256 of the conversation key>.json`.
The key is whatever the standalone A2A adapter would use (the caller's lineage headers, else the A2A context id).
Each workflow start is recorded ahead in `<SUBSTRATE_DATA_DIR>/orchestrator-agent/started/` (the start ledger, see
[Known limitations](#known-limitations)). Kagent's bootstrap bundle is cached under
`<SUBSTRATE_DATA_DIR>/kagent/bootstrap/`.

- A turn's memory is written before its final event is published and before kagent is told the task has settled, so a
  checkpoint taken at any task boundary contains that turn's memory. A file is replaced atomically, so a snapshot never
  holds half a turn.
- A **checkpoint restore** returns `/data` to the checkpoint, so the agent remembers the turns up to it and none after.
  A **fork** starts with the parent's `/data` as of the checkpoint and diverges from there.
- The agent starts only when `SUBSTRATE_DATA_DIR` exists and is writable. There is no fallback to an ephemeral
  directory: that would work until the first restore and then lose the memory.
- A state file that cannot be read is moved aside as `<name>.corrupt-<n>` (never overwritten or deleted), the
  conversation starts empty and an error names the conversation's hash. Conversation content is never logged.

Whether `/data` is mounted and snapshotted for a BYO workload is **not confirmed** yet.

## Who Core sees

Core sees the person who asked, as in standalone mode, and in substrate mode **never the service**. The agent takes
the person's bearer token from the request (see [below](#what-is-not-known-yet) for where) and forwards it to Core's
MCP server (the tools and the workflow form fill, its option search included) and to Core's GraphQL API. With no
token, or a blank or malformed one, the task fails with

```text
No person's token reached the agent; Core is not called as the service.
```

and nothing is sent to Core. Standalone mode falls back to the service account's token in that case; substrate mode
does not. The one call made without a person is the check of Core's tool list at startup. The token is checked before
anything else of the request: a message that answers a waiting approval without a token fails the same way. That task
is then `failed` and nothing was started; the start still waits in the conversation's memory, so the person sends
again (with their token) and is shown the approval again.

## Workflow approval

A form is filled in the conversation, as in standalone mode; its start is `start_workflow`, which stops the run until
the person approved it. Over A2A that is kagent's HITL extension (`https://kagent.dev/extensions/hitl/v1`): for a call
that activates it, the task ends the turn in `input-required` with a `tool_approval_request`, and the message that
answers it on the same task carries the `tool_approval_response`. A caller that does not activate the extension can
have a form prepared, not started.

- The paused turn's memory, with the form and the start call that waits, is written before kagent is told the pause
  has settled, like any other turn's; the answer, a new turn on the same task, starts from it.
- A message on the paused task that carries no decision shows the waiting start again and runs nothing; its memory is
  left as it was.
- The reply must activate the extension too, not only the send that paused. A reply without it reaches the start as
  a caller that cannot approve: an approved start is then closed as *prepared*, and nothing is started.
- The reply must carry the person's token as every send does (see [Who Core sees](#who-core-sees)).
- Whether kagent's gateway activates the extension on the sends of a Session, the first one and the reply, and
  whether the reply carries the person's token, is **not confirmed** yet (item 5 of
  [What is not known yet](#what-is-not-known-yet)). Without the extension a form is prepared, not started; without
  the token every approval fails.

## Known limitations

- **No tracing and no watchdog.** The Langfuse and OpenTelemetry tracing and the event-loop watchdog are set up by the
  standalone lifespan; substrate mode does not set them up, whatever `LANGFUSE_ENABLED`, `OTEL_ENABLED` and
  `EVENT_LOOP_STALL_SECONDS` say. With `LANGFUSE_ENABLED` or `OTEL_ENABLED` set, startup logs one warning saying so.
- **One active turn per Session.** A turn holds the Session from the moment its send is admitted until kagent has
  settled it, after its memory was written; a send in that time, including one arriving at the same instant as the
  turn's own, is refused with `session already has active work`. Nothing is stored for the refused send, so the
  gateway may retry it. This replaces the standalone rules that a newer request supersedes an older one and that
  parallel requests of one conversation merge their memory. However a turn ends, the runtime lets go of the turn
  within a bounded time, without a restart: a turn whose final state the A2A SDK drops (its event processing failed
  under the turn) is let go, and its run stopped, as soon as the SDK closes its event stream, or after 30 s in which
  the turn made no call to kagent at the latest; its memory is not written.
- **Kagent still holds a turn the runtime let go of without a settled final state.** When the runtime frees its own
  hold on a turn, kagent does not necessarily free the Session with it. The two ways this can happen differ a lot:
  - *The A2A SDK saved its own `failed` while the agent was still running.* The task is `failed` in kagent but its
    final state is not settled. Kagent refuses new dispatches to the Session as busy until an idle report publishes
    the task, after `KAGENT_IDLE_TIMEOUT` (the controller's default is 5 minutes), or until the Session restarts;
    then the Session is suspended, and the next send wakes it.
  - *No final state was ever saved* (for example the 30 s grace ran out before the turn's final state reached
    kagent, or the SDK's own `failed` could not be saved). Kagent keeps the task **in progress**, and it refuses the
    idle report while a task without a saved final state looks busy. The runtime retries that report for as long as
    kagent says busy, so the idle timeout does not recover the Session: it stays busy until the Session restarts (and
    a drain can last until the worker kills the runtime).

  A turn the SDK fails *after* the agent stopped is settled as `failed` and does not hold the Session. For the
  drain: the worker's grace is 30 minutes, kagent's default drain timeout 20 minutes (25 at most), so the drain
  timeout plus the runtime's 30 s abort grace fits. These facts come from reading kagent at commit
  `573be1043ee0db91bebc4924dc61111bdacea507` (dispatch refuses while a task is submitted or working, or a saved
  final state is unpublished; the idle report treats a working task without a saved final state as busy) and are
  **not yet confirmed on a cluster**. Step 9 of the [acceptance run](kagent-harness-cluster-run.md#b-the-acceptance-run)
  observes only the first case (the SDK's own `failed`); the second cannot be provoked on purpose with the gate, so
  it stays unverified until it is seen, and it is the worse of the two.
- **An approved start is recorded ahead, per tool call, apart from the memory: approving the same approval again
  never starts it blindly, and a new request is told the outcome of an earlier failed one is unknown.** The
  memory may be behind kagent: that is safe for reads, and the one write to Core is protected by a write-ahead record
  on `/data`. The case it covers: the person approves; the turn calls `create_workflow` and Core starts the process;
  the turn then fails after all (its boundary `UpdateTask` or its commit fails), so the task store discards the turn's
  memory, in which the form was closed and the start answered. The memory is back at *waiting for approval*, and the
  next send shows the same start again, for the same tool call.

  The record is `<SUBSTRATE_DATA_DIR>/orchestrator-agent/started/<sha256 of the conversation>/<sha256 of the tool call
  id>.json` (mode `0600`, folders `0700`; written to a temporary file and synced, then linked or renamed into place;
  each folder on the way is synced too). The attempt is placed with a hard link, so **`/data` must allow hard links**:
  without them every start fails as "not recorded" (nothing is started; the log names the OS error). It holds the
  workflow, the status, and once started the process id and the result the model was told; no token and no other
  value. It is written in two steps:

  1. Before `create_workflow` is called, an *attempting* record, written only where the call has none. When it cannot
     be written, nothing is started: the model is told the start was not made, and the form stays complete.
  2. When Core answered with a process, the record becomes *started*. It is removed only when the call never left the
     agent (no person's token: nothing was sent, which holds because an MCP session is opened with the person's token
     or not at all). Every other outcome leaves it *attempting*: any answer from Core that is no process, Core's own
     refusal included, and a timeout, a dropped connection, a 5xx or a cancelled turn or crash. On the wire these look
     alike, and Core may have created the process before the error, so whether it did cannot be told. So the model is
     told, with the failed start, that the start may nevertheless have reached Core and that the person must check
     Core's processes before asking again. After a failed start the form closes, also when Core's verdict on its
     pages cannot be read again, so a failed re-read does not invite a fresh approval. When the verdict *can* be read
     and Core rejects a page, that page is reopened for the model to fix, and the model may then ask for a new
     approval in the same turn. That is a new tool call, which the ledger does not stop (see below): when the first
     start did reach Core (Core's rejection may itself show it, for example a value now in use), approving the new one
     starts a second process.

  Approving the same start again then reads the record first and never calls Core when there is one: *started* gives
  the model the result of the first start, and *attempting* tells it that the outcome of the earlier attempt is unknown
  and that the person must check the workflow's processes in Core before asking again; the form closes in both cases.
  So a start Core refused, which created nothing, also blocks a replay of that same approval: that is the safe side. A
  new request is a new tool call and is not blocked; the person was told to check Core first. A **rejection** of a start
  that has a record tells the truth too: the model is told the start had already been made (with its process id), or
  that its outcome is unknown, instead of "nothing was started", and what the person wrote with the rejection is kept.
  What remains:
  - *An update that fails after Core started the process* leaves the *attempting* record: the result still goes to the
    model, the failure is logged as an error (with the hashes only), and approving the start again is refused as
    "outcome unknown", not started a second time.
  - *A record that cannot be read* (damaged, not a file, or not a consistent record) fails every later decision on that
    start, a rejection as well as an approval: it is never made blindly, and the person cannot reject it either, until
    an operator looks at the file in `<SUBSTRATE_DATA_DIR>/orchestrator-agent/started/` (the log names its hashed
    path). Removing it means the next approval starts the workflow; first check Core's processes.
  - *A record that is on disk although the start said it was not* is possible: when syncing its folder fails after the
    record was written, or the turn is cancelled right then, the model is told the start was not made, while the
    *attempting* record exists. A replay of that call then says "outcome unknown": false, but safe.
  - *A new request after a failed start* has a new tool call, so the ledger does not stop it: when the earlier start
    did reach Core, approving the new one starts a second process. The model was told to have the person check Core
    first; that is all that stands between them.
  - *The approval card carries no warning.* After an uncertain start the person can be shown a fresh approval, for the
    new tool call, that says nothing about the first start possibly having reached Core: the warning is only in what
    the model was told. A follow-up should put it on the card when the conversation holds an *attempting* record for
    the same workflow.
  - *A replay of an approved start that arrives without the HITL extension* is answered "this client cannot approve a
    start, so nothing was started" before the record is read. That is false when the start was made, and it creates
    nothing by itself, but it can lead the person to a new request.
  - *Two `start_workflow` calls in one model response* (the same on `main`): the adapters answer only the last call,
    so every later decision on that conversation fails and it is stuck until the memory is dealt with; and if both
    were ever approved, both would create, because the tools run in parallel. A follow-up should make the tool
    sequential and deny the older unanswered calls.
  - *A record of another workflow under the same tool call* fails the turn: call ids are taken to be unique within a
    conversation, so this means something is wrong, and nothing is started.
  - *A fork copies the volume*, so the fork has the pending start together with its ledger: approving the same pending
    start in the original Session and in the fork starts the workflow twice, once in each. Within one volume, two
    turns cannot both start one call: the *attempting* record is written only where there is none (one turn per
    Session is the rule anyway).
  - *A restore rewinds the ledger with the memory*, because both are on `/data`; Core is not rewound. Restoring a
    checkpoint taken before a start and approving it again starts another process. That is inherent to restores.
  - The ledger grows by one small file per started workflow and is never cleaned up.
- **Standalone mode has no ledger**, and its exposure is wider than a failed save: any failure of the approving turn
  after the start rolls its memory back and shows the approval again. That is a model or provider error after the
  start, the task deadline reached with no results to show, a cancelled turn, or a failed database commit. Approving
  it again starts a second process, and rejecting it tells the model "nothing was started". An operator of a standalone
  agent who sees a start shown again after a failed turn should check the workflow's processes in Core before
  approving it, and reject it when the process exists.
- **Open decision:** whether the runtime should itself save and settle a `failed` task once the agent has stopped, for
  a turn kagent never saw a settled final state for, so that kagent frees the Session at once. It matters most for the
  second case above, where nothing else frees the Session short of a restart. It is left until step 9 of the
  acceptance run has shown what kagent does for the first case, since whether kagent accepts `SettleTask` for such a
  state is unverified and a wrong guess would publish a wrong task state.
- **A failed `SettleTask` after the memory was written** fails the call with the RPC's error while kagent keeps the
  turn's final state saved but not settled; the memory on `/data` already holds that turn. The Session is free for the
  next send.
- **A client that disconnects does not cancel the run**, as in kagent's own runtime.
- **Shutdown drains.** After SIGTERM the agent refuses new sends (`KAGENT_RUNTIME_DRAINING`), lets the running turn
  finish, and after `KAGENT_DRAIN_TIMEOUT` (kagent's default is 1200 s) aborts it with a failed task that says
  *The agent's worker shut down before this turn finished. Send the message again.* It then asks kagent to suspend the
  Session, once that failure is settled or 30 s after the abort at the latest; kagent refuses that report while the
  Session still looks busy to it (see above), and the runtime retries it. A second SIGTERM stops it at once.
  That a second SIGTERM ends the process under uvicorn is checked at the cluster gate.
- **The agent's own task deadline** (`A2A_TASK_DEADLINE_SECONDS`, 540 s) still applies, and ends a turn before the
  default drain timeout.
- **The contract is alpha.** The vendored kagent protos record the kagent commit they came from; a newer kagent can
  change the wire contract.

## What is not known yet

These six things decide whether the mode works on a real cluster. The code and manifests do not guess them; each is
stated as unconfirmed in the manifests too.

1. **How a BYO Actor gets its credentials.** A Harness `env` takes literal values only, so no API key can be set
   there. Kagent injects credentials from the `ModelConfig` and `RemoteMCPServer` secrets at egress: the workload sees
   the placeholder `kagent-credential-injected`. Whether a BYO Actor gets this for its LLM endpoint, and which
   `ModelConfig` the Agent must reference, is unconfirmed. Until it is, the manifests ship without a key.
2. **Which carrier delivers the person's token.** The agent reads the `Authorization: Bearer` header of the request
   the gateway makes, then the message metadata `auth_token` or `authToken`. Kagent's `token_propagation` setting
   appears to concern kagent's own service-account token and an `X-User-Id`, not the person's OIDC token. If no carrier
   delivers the token, every Core call fails as described above, and the options (the metadata path, or Core accepting
   a kagent identity with `x-user-id`) are a decision for the owner, not something the agent does by itself.
3. **Egress.** The Actor is sandboxed and needs to reach Core's MCP server and API and the LLM endpoint, and nothing
   else: PostgreSQL is not used. Whether the Actor can reach them, and the kagent policy that allows it, is
   unconfirmed. Kagent's Agent has an `egressPolicyRefs` field that names `EgressPolicy` resources; whether it applies
   to a BYO Actor is unconfirmed, and `deploy/kagent/agent.example.yaml` only points at it in a comment.
4. **`/data`.** Whether it is mounted for a BYO workload, its size and how it is snapshotted.
5. **Workflow approval.** The one way the agent writes to Core (starting a workflow) needs kagent to activate its HITL
   extension on the send that fills the form and on the reply that decides, and the reply to carry the person's
   token. Whether kagent does either for a Session is unconfirmed. Without the extension forms are prepared and never
   started; without the token every approval fails.
6. **Core's tool listing without a token.** With `OAUTH2_OUTBOUND_ACTIVE=false` (accepted by the owner), the startup
   check of Core's tool list goes out without an `Authorization` header. Whether Core answers it rather than refusing
   it is unconfirmed; a 401 or 403 fails startup. Runs are not affected: they always carry the person's token.

## Status of the cluster work

- The **cluster gate** (a first check with a throwaway app that answers the six questions above) has **not been run**.
  The gate app is still in the repository as `src/orchestrator_agent/substrate/gate.py`, and the results document
  `docs/superpowers/specs/2026-12-10-kagent-harness-gate-results.md` is still the empty template.
- The **acceptance run** has **not been run**.

Both are in [the cluster runbook](kagent-harness-cluster-run.md). For the owner, after the runs:

1. Record the gate results in the results document, and revise the design if an answer contradicts it.
2. Fill the unresolved facts into `deploy/kagent/harness.yaml` and this guide.
3. Run the acceptance run; the work counts as done only when it has passed.
4. Delete `src/orchestrator_agent/substrate/gate.py` once the gate results are recorded.

## Reference

- [Configuration: Substrate mode](../reference/configuration.md#substrate-mode)
- [Cluster runbook: the gate and the acceptance run](kagent-harness-cluster-run.md)
- [How to connect another agent over A2A](a2a-planner.md), for the remote-tool setup
