# kagent 1.0 Harness (substrate mode) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run this agent as a kagent 1.0 BYO runtime, switched on by `AGENT_MODE=substrate`, so a `Harness` of the `byo` variant gives it Sessions, snapshots and forks.

**Architecture:** One image, one app. In substrate mode `app.py` builds a different app: no HTTP adapters, a private A2A gRPC server (SDK `GrpcHandler` over `DefaultRequestHandlerV2`) with a task store that persists through kagent's `TaskStoreService`, a bare `/readyz` listener, a drain/idle lifecycle, and conversation state in files under the Actor's `/data` volume. The turn logic (`run_turn`, skills, tools) is reused; everything substrate lives in `src/orchestrator_agent/substrate/`, imported lazily.

**Tech Stack:** Python 3.11–3.13, `a2a-sdk[grpc]` 1.x (`GrpcHandler`, `DefaultRequestHandlerV2`, `a2a.types.a2a_pb2`), `grpcio`/`grpcio-tools`, FastAPI/uvicorn, pydantic-settings, pytest (asyncio_mode=auto), ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-12-10-kagent-harness-design.md` (read its "Reference findings" section too: it corrects the design where kagent's runtime code disagreed). kagent reference files (kagent-dev/kagent `main`, read-only): `proto/kagent/runtime/v1/{task_store,bootstrap}.proto`, `python/packages/kagent-core/src/kagent/core/{_bootstrap,_grpc}.py`, `.../core/a2a/{_task_store,_runtime,_idle,_requests}.py`, `.../core/_runtime_env.py`.

## Global Constraints

- Mode: `AGENT_MODE: Literal["standalone", "substrate"] = "standalone"`; explicit, never auto-detected. With it unset nothing substrate is imported or started (guard test).
- Standalone behaviour, endpoints, settings defaults and the default image's dependencies do not change.
- Packaging: optional extra `substrate = ["a2a-sdk[grpc]>=1.1.5,<2"]`; `grpcio-tools` in the dev group only; CI image variant `substrate` (`--extra substrate`).
- Ports: A2A gRPC on `runtime.port` (80), `/readyz` on 8081, HTTP health on 8080.
- No dependency on kagent Python packages (`kagent-proto` is unpublished). Vendored protos record their kagent commit.
- TaskStore rules: (1) refuse a send, before persisting anything, when draining (`UnsupportedOperationError("KAGENT_RUNTIME_DRAINING")`) or busy (`"session already has active work"`); (2) first save (SUBMITTED/WORKING) lands before any native work; (3) every save is `UpdateTask(expected_version)`, versions per request; (4) a boundary state (completed, canceled, failed, rejected, input-required, auth-required) is published only after the run has stopped, then `SettleTask(version)`; (5) retry `UNAVAILABLE`/`DEADLINE_EXCEEDED` 4 attempts, 0.1 s doubling, nothing else; after a failed save stop the run; (6) forward `x-kagent-dispatch-id` as `dispatch_id`; (7) on SIGTERM drain, abort after the timeout with a FAILED "send again", then `ReportIdle`.
- Every TaskStore/Bootstrap call carries metadata `("authorization", "Bearer placeholder")`; the session id is read from `/run/kagent/identity/name` (`session-<uuid>`).
- State lives under `SUBSTRATE_DATA_DIR` (default `/data`); startup fails if it is missing or not writable. No fallback directory.
- Core is called as the person who asked, never as the service, in substrate mode (fail closed). No secrets as Harness `env` values.
- Python style (project hooks): comprehensions/itertools over loops, no `break`/`continue`, `match` over `isinstance` chains, tests with `@pytest.mark.parametrize` (`pytest.param(..., id=...)`) never copy-pasted per data. Lines ≤ 120, `uv run ruff format`, mypy strict (tests relaxed).
- Commits: no `Co-Authored-By` line; run git with `PATH="$HOME/.local/bin:$PATH"` so pre-commit finds `uv`. Verify mypy once per task at most (it is slow; pre-commit runs it).
- Work on branch `docs/kagent-harness-design` or a branch cut from it, not on `main`.

## Review Focus

Behaviours the spec implies but no obvious task test would pin; each has its test in the owning task.

1. A state file that is corrupt or half-written (Task 9): never wipes memory silently and never crashes every turn.
2. A refused concurrent send (Task 5): exact message, and no task or state is persisted for the refused send.
3. The boundary save to the control plane fails (Tasks 3, 11): no `SettleTask`, state not committed, so memory is never ahead of kagent's task.
4. An empty, huge or odd conversation key (Task 9): stable file name, no path traversal.
5. A missing, blank or malformed person's token (Task 10): fails the task with a clear message, never the service token, on every path that reaches Core.

## File Structure

Create `src/orchestrator_agent/substrate/`: `__init__.py`; `stubs/` (generated gRPC code + vendored `proto/`); `controller.py` (gRPC channel + stubs); `task_store.py` (`KAgentTaskStore`); `bootstrap.py`; `executor.py` (`SettledExecutor`); `handler.py` (`SubstrateRequestHandler`); `runtime.py` (`SubstrateRuntime`); `idle.py` + `env.py`; `state_store.py` (`FileStatePersistence`); `identity.py`; `lifespan.py` (`substrate_lifespan`, `create_substrate_app`); `gate.py` (throwaway). Tests are flat `tests/test_substrate_*.py` with shared fakes in `tests/substrate_fakes.py`. Modify: `settings.py`, `pyproject.toml`, `.github/workflows/ci.yml`, `persistence.py`, `turn.py`, `mcp_client.py`, `adapters/a2a/adapter.py`, `app.py`, `mkdocs.yml`, docs.

---

### Task 1: Mode setting, extra, CI variant, guard

**Files:** Modify `src/orchestrator_agent/settings.py`, `pyproject.toml`, `.github/workflows/ci.yml` (add `substrate` to the `build` and `deploy` matrices, suffix `-substrate`), `uv.lock`; Create `src/orchestrator_agent/substrate/__init__.py` (docstring only); Test `tests/test_settings.py`, `tests/test_substrate_guard.py`.

**Interfaces:** Produces `agent_settings.AGENT_MODE: Literal["standalone","substrate"]` and `agent_settings.SUBSTRATE_DATA_DIR: Path` (default `Path("/data")`).

- [ ] **Step 1: Write failing tests.** In `tests/test_settings.py`, parametrized: `AGENT_MODE` unset → `"standalone"`; `"substrate"` accepted; `"Substrate"`/`"other"` raise `ValidationError`; `SUBSTRATE_DATA_DIR` defaults to `Path("/data")`. In `tests/test_substrate_guard.py`: run `python -I -c "import sys, orchestrator_agent.app; assert not any(m == 'grpc' or m.startswith(('grpc.', 'orchestrator_agent.substrate.')) for m in sys.modules)"` in a subprocess with `DATABASE_URI` set and `AGENT_MODE` unset; assert exit code 0.
- [ ] **Step 2: Run** `uv run pytest tests/test_settings.py tests/test_substrate_guard.py -v`; expect FAIL (unknown field).
- [ ] **Step 3: Implement.** Add the two fields to `AgentSettings` with descriptions (match neighbouring style). Add the `substrate` extra; add `grpcio-tools>=1.60` and `a2a-sdk[grpc]>=1.1.5,<2` to the dev group; `uv lock`. In `ci.yml` add `- variant: substrate / extra_args: "--extra substrate" / suffix: "-substrate"` to both matrices.
- [ ] **Step 4: Run** the same tests; expect PASS. Run `uv sync --frozen --extra substrate` succeeds.
- [ ] **Step 5: Commit** `Substrate mode: AGENT_MODE setting, substrate extra and image variant`.

### Task 2: Vendored protos and generated stubs

**Files:** Create `src/orchestrator_agent/substrate/stubs/proto/kagent/runtime/v1/{task_store,bootstrap}.proto` (vendored; header comment names the kagent commit from `gh api repos/kagent-dev/kagent/commits/main --jq .sha`, and says the `buf/validate` import and options were removed), generated `stubs/{task_store,bootstrap}_pb2.py`, `*_pb2_grpc.py` (+ `.pyi`), `stubs/__init__.py`, `scripts/gen_substrate_stubs.py`; Test `tests/test_substrate_stubs.py`.

**Interfaces:** Produces `from orchestrator_agent.substrate.stubs import task_store_pb2, task_store_pb2_grpc, bootstrap_pb2, bootstrap_pb2_grpc` with the kagent message and service names (`TaskStoreService`, `TaskStoreServiceCreateTaskRequest`, `StoredTask`, `BootstrapBundle`, …).

- [ ] **Step 1: Failing tests.** (a) round trip: `TaskStoreServiceCreateTaskRequest(session_id=str(uuid4()), task=a2a_pb2.Task(id="t", context_id="c"))` serialises and parses equal, importing `a2a.types.a2a_pb2` first; (b) `bootstrap_pb2.BootstrapBundle` has fields `format_version, revision, config_json, agent_card_json, sha256`; (c) drift: `scripts/gen_substrate_stubs.py --check` exits 0 (regenerates to a temp dir and diffs against the committed stubs).
- [ ] **Step 2: Run;** expect FAIL (module missing).
- [ ] **Step 3: Implement `scripts/gen_substrate_stubs.py`** (`main(argv: Sequence[str]) -> int`, flag `--check`): runs `grpc_tools.protoc` over the vendored protos with `a2a.proto` from the same kagent commit as an include path only (not vendored, not packaged), rewrites the generated absolute imports to `orchestrator_agent.substrate.stubs.…`, writes `stubs/`. The generated `task_store_pb2` must resolve `lf.a2a.v1.Task` against the descriptor the SDK registered: import `a2a.types.a2a_pb2` at the top of `stubs/__init__.py`, and confirm the dependency file name equals the one the SDK registered (`a2a_pb2.DESCRIPTOR.name`); if it differs, set the `protoc` `--proto_path` layout so they match.
- [ ] **Step 4: Run** the tests; expect PASS. Add ruff/mypy excludes for `stubs/` in `pyproject.toml` only if the hooks fail on generated code.
- [ ] **Step 5: Commit** `Substrate: vendor kagent task-store and bootstrap protos with generated stubs`.

### Task 3: `KAgentTaskStore`

**Files:** Create `src/orchestrator_agent/substrate/controller.py`, `substrate/task_store.py`, `tests/substrate_fakes.py`; Test `tests/test_substrate_task_store.py`.

**Interfaces:**
- `controller.py`: `class ControllerClient: def __init__(self, url: str, *, timeout: float = 30.0, channel: grpc.aio.Channel | None = None)`; attributes `.task_store: TaskStoreServiceStub`, `.bootstrap: BootstrapServiceStub`, `.timeout: float`; `async def aclose(self) -> None`. `http://host:port` → insecure, `https://` → TLS with roots from `SSL_CERT_FILE` (mirror `_grpc.py::_target_from_url`).
- `task_store.py`: `AUTHORIZATION_METADATA = (("authorization", "Bearer placeholder"),)`; `DISPATCH_HEADER = "x-kagent-dispatch-id"`; `BEFORE_SETTLE_KEY = "kagent.task_store.before_settle"` (an `Callable[[], Awaitable[None]]` the executor may put on `context.state`; awaited after the boundary `UpdateTask` and before `SettleTask`); `RUNTIME_DRAINING_REASON = "KAGENT_RUNTIME_DRAINING"`; `class KAgentTaskStore(TaskStore)` with `__init__(self, client: ControllerClient, identity_path: Path = Path("/run/kagent/identity/name"))`, `save/get/list/delete` per the SDK `TaskStore`, `async def has_session(self) -> bool`, `async def report_idle(self, session_id: str) -> None`, attributes `draining: bool`, `aborted: bool`, `_execution_lock: asyncio.Lock`, `_executions: dict[str, asyncio.Event]`.
- `tests/substrate_fakes.py`: `class FakeTaskStoreService(TaskStoreServiceServicer)` served by `async with fake_controller() as (client, fake)` on a local `grpc.aio` port; records `fake.calls: list[tuple[str, ...]]` (`("CreateTask", task_id)`, `("UpdateTask", task_id, expected_version)`, `("SettleTask", task_id, version)`, `("ReportIdle",)`), keeps `(task, version)` per id (CreateTask → 1, UpdateTask checks `expected_version`, mismatch → `ABORTED`), `fake.fail(rpc, code, times)`, and records the metadata of each call.

- [ ] **Step 1: Failing tests** (parametrize where the data differs). Names and assertions:
  - `test_first_save_creates_then_updates_with_the_returned_version`: after `get` → NOT_FOUND→0, `save` → `CreateTask`; second `save` → `UpdateTask` with `expected_version == 1`; `get` returns the stored task.
  - `test_every_call_carries_the_placeholder_authorization_and_the_session_id`: all recorded metadata equal `AUTHORIZATION_METADATA`; every request's `session_id` is the uuid from the identity file `session-<uuid>`.
  - `test_a_bad_identity_is_an_internal_error` (params: `"agent-x"`, `"session-not-a-uuid"`, empty file): `InternalError("unexpected runtime actor name")` / `ValueError` mapped to it; and `has_session()` is False.
  - `test_transient_codes_retry_four_times` (params: UNAVAILABLE×3 → success; UNAVAILABLE×4 → raises; DEADLINE_EXCEEDED×1 → success; ABORTED×1 → raises with no retry; NOT_FOUND on update → raises), asserting call counts.
  - `test_dispatch_id_is_forwarded_on_the_first_save`: `context.state["headers"] = {DISPATCH_HEADER: <uuid>}` → request `dispatch_id` equals it; absent → unset.
  - `test_a_failed_save_stops_the_run_and_poisons_later_saves`: producer task registered in `context.state["kagent.task_store.producer"]` is cancelled; the next `save` raises `InternalError("task persistence failed")` and makes no RPC.
  - `test_a_boundary_state_settles_after_the_hook` (params: COMPLETED, CANCELED, FAILED, REJECTED, INPUT_REQUIRED, AUTH_REQUIRED settle; SUBMITTED, WORKING do not): calls are `UpdateTask`, then the `BEFORE_SETTLE_KEY` hook, then `SettleTask(version)` when `context.state["kagent.task_store.native_settled"]` is true; with the run still unwinding (`_executions[task_id]` unset) settle waits.
  - `test_settle_is_skipped_when_the_boundary_save_fails` (Review Focus 3): `UpdateTask` fails → hook not called, no `SettleTask`.
  - `test_delete_is_refused`: `InvalidParamsError("task retention is managed by the session API")`.
- [ ] **Step 2: Run** `uv run pytest tests/test_substrate_task_store.py -v`; expect FAIL.
- [ ] **Step 3: Implement** following `_task_store.py::KAgentTaskStore.save/get/list/_call` exactly for rules 2–6; the hook call and the `before_settle` key are ours. Use the key names `kagent.task_store.{versions,persisted,native_settled,producer,failed_save,idle_activity}` as in the reference so the Task 5 wrapper and the store agree (define them as module constants).
- [ ] **Step 4: Run** the tests; expect PASS.
- [ ] **Step 5: Commit** `Substrate: KAgentTaskStore over the controller's TaskStoreService`.

### Task 4: Bootstrap loader

**Files:** Create `src/orchestrator_agent/substrate/bootstrap.py`; Test `tests/test_substrate_bootstrap.py` (add a `FakeBootstrapService` to `tests/substrate_fakes.py`).

**Interfaces:** Produces
```python
@dataclass(frozen=True)
class RuntimeSettings:  # from config_json["runtime"]; accepts snake_case and camelCase
    control_plane_url: str; gateway_url: str; name: str; namespace: str
    log_level: str = "info"; port: int = 80; max_content_length: int = 0
    token_propagation_enabled: bool = False
@dataclass(frozen=True)
class Bootstrap: runtime: RuntimeSettings; agent_card: AgentCard; revision: str
def bundle_digest(bundle: BootstrapBundle) -> str
async def load_bootstrap(raw_descriptor: str, *, directory: Path = Path("/data/kagent/bootstrap")) -> Bootstrap
```
Behaviour per `_bootstrap.py::load_bundle` (descriptor `{format_version: 1, revision, sha256, control_plane_url}`; cached `bundle.pb`; fetch with 20 s budget, 3 s per attempt, jittered 0.1–0.3 s retry on UNAVAILABLE/DEADLINE_EXCEEDED; atomic save; payload ≤ 256 KiB). The blocking gRPC part runs through `orchestrator_agent.offload.off_loop`.

- [ ] **Step 1: Failing tests.** `test_bundle_digest_matches_kagents_vector`: use the vector in kagent's `go/api/bootstrap/testdata/digest.json` (copy its values into the test). Parametrized rejections (`ValueError`): bad `format_version`, revision not 64 lowercase hex, `control_plane_url` with userinfo, digest mismatch, payload over the limit, `directory` or `bundle.pb` a symlink, `bundle.pb` not a regular file. Plus: `test_a_matching_cached_bundle_is_used_without_a_fetch`; `test_a_cached_bundle_of_another_revision_is_replaced_by_a_fetch`; `test_a_corrupt_cached_bundle_is_fatal`; `test_transient_fetch_errors_are_retried_until_the_deadline` (use a monkeypatched clock; `TimeoutError` at the deadline); `test_runtime_settings_read_both_spellings` (params `control_plane_url`/`controlPlaneUrl`, `token_propagation`/`tokenPropagation`); `test_the_agent_card_is_parsed_from_agent_card_json`.
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement** the functions; parse `config_json` with `json.loads` and read `["runtime"]` tolerating unknown fields; parse the card with `google.protobuf.json_format.Parse(agent_card_json, AgentCard())`.
- [ ] **Step 4: Run;** expect PASS.
- [ ] **Step 5: Commit** `Substrate: bootstrap descriptor and bundle loader`.

### Task 5: Settled executor and request handler

**Files:** Create `src/orchestrator_agent/substrate/executor.py`, `substrate/handler.py`; Test `tests/test_substrate_executor.py`.

**Interfaces:**
- `class SettledExecutor(AgentExecutor)`: `__init__(self, executor: AgentExecutor, store: KAgentTaskStore)`; `execute(context, events)` and `cancel(context, events)` port `_SettledExecutor` and its `BoundaryQueue` from `_task_store.py` (first event persisted before the wrapped executor runs; boundary event held until the run has stopped; an event after the boundary → `InternalError("runtime emitted an event after its final boundary")`; `store._execution_lock` serialises runs; a drain abort replaces an unfinished run's boundary by FAILED with `RUNTIME_DRAIN_ABORTED_MESSAGE = "The agent's worker shut down before this turn finished. Send the message again."`).
- `class SubstrateRequestHandler(DefaultRequestHandlerV2)`: `__init__(self, *, agent_executor: AgentExecutor, task_store: KAgentTaskStore, agent_card: AgentCard, **kwargs)`; wraps the executor in `SettledExecutor`; `on_message_send`, `on_message_send_stream`, `on_cancel_task` port `_PersistingRequestHandler` (admission via `_admit`, idle activity begin/end, surface `kagent.task_store.failed_save` as `InternalError("task persistence failed")`). It does not cancel a run when the client disconnects.

- [ ] **Step 1: Failing tests** with a scripted executor and `fake_controller()`:
  - `test_the_first_save_lands_before_the_executor_does_any_work`: the executor appends to a list; assert `fake.calls[0]` is `CreateTask` and the executor's first line comes after it.
  - `test_the_boundary_is_saved_and_settled_only_after_the_run_has_stopped`: executor emits COMPLETED then awaits an event before returning; assert no boundary `UpdateTask`/`SettleTask` until the event is set, then order `UpdateTask`, hook, `SettleTask`.
  - `test_a_second_send_while_busy_is_refused_and_persists_nothing` (Review Focus 2): second `on_message_send` raises `UnsupportedOperationError("session already has active work")`; `fake.calls` has no entry for the second task id.
  - `test_a_send_while_draining_is_refused`: `store.draining = True` → `UnsupportedOperationError("KAGENT_RUNTIME_DRAINING")`.
  - `test_a_failed_save_cancels_the_run`: `UpdateTask` fails with INTERNAL mid-run; executor's loop counter stops increasing and the call raises `InternalError`.
  - `test_an_event_after_the_boundary_is_an_error`.
  - `test_a_drain_abort_ends_an_unfinished_run_as_failed_with_the_resend_message`: `store.aborted = True` mid-run → final task state FAILED with that exact text.
  - `test_a_client_that_disconnects_does_not_cancel_the_run`.
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement** by porting the reference; keep names of the shared state keys from Task 3.
- [ ] **Step 4: Run;** expect PASS.
- [ ] **Step 5: Commit** `Substrate: settled executor and persisting request handler`.

### Task 6: Runtime server and readiness

**Files:** Create `src/orchestrator_agent/substrate/runtime.py`; Test `tests/test_substrate_runtime.py`.

**Interfaces:** Produces
```python
class HeaderCallContextBuilder(DefaultGrpcServerCallContextBuilder):
    def build(self, context: grpc.aio.ServicerContext) -> ServerCallContext  # state["headers"] lower-cased; x-user-id -> user; x-kagent-source -> state["kagent_source"]
class SubstrateRuntime:
    def __init__(self, handler: SubstrateRequestHandler, runtime: RuntimeSettings, *, address: str | None = None, readiness_port: int = 8081, on_ready: Callable[[], Awaitable[None]] | None = None) -> None
    async def __aenter__(self) -> "SubstrateRuntime"; async def __aexit__(self, *exc: object) -> None
    grpc_port: int  # bound port, set after __aenter__
    async def set_serving(self, serving: bool) -> None  # health servicer + used while draining
```
`address` defaults to `f"[::]:{runtime.port}"`. Readiness: bare `asyncio.start_server` answering `HTTP/1.1 200 OK` to a request line starting `GET /readyz ` and 404 otherwise, opened only after the gRPC server started; each 200 calls an injectable `on_ready: Callable[[], Awaitable[None]]` (constructor kwarg, default no-op). On exit: health NOT_SERVING, `server.stop(grace=5)`.

- [ ] **Step 1: Failing tests** (ephemeral ports: `address="127.0.0.1:0"`, `readiness_port=0` exposed as `readiness_port` attribute):
  - `test_readyz_is_ok_only_after_grpc_is_bound` (connect attempt before `__aenter__` completes is refused; after → `200`), `test_other_paths_are_404`, `test_each_ok_probe_calls_on_ready`.
  - `test_gateway_metadata_reaches_the_executor_as_lowercase_headers`: a gRPC `SendMessage` through `a2a_pb2_grpc.A2AServiceStub` with metadata `("X-Kagent-Source","agent"),("x-user-id","u1")`; the executor sees `state["headers"] == {...lowercase...}` and `context.call_context.user.user_name == "u1"`.
  - `test_binding_failure_is_an_error`: a port in use raises `RuntimeError("failed to bind A2A gRPC server to …")`.
  - `test_the_agent_card_is_served`: `GetExtendedAgentCard` or the SDK's card call returns the bootstrap card name.
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement** after `_runtime.py::A2AServer.listen` (gRPC aio server, `GrpcHandler(handler, context_builder=HeaderCallContextBuilder())`, grpc health servicer set to SERVING for the A2AService name). No OpenTelemetry interceptor.
- [ ] **Step 4: Run;** expect PASS.
- [ ] **Step 5: Commit** `Substrate: A2A gRPC server and readiness listener`.

### Task 7: Idle reporting and drain

**Files:** Create `src/orchestrator_agent/substrate/env.py`, `substrate/idle.py`; Modify `substrate/task_store.py`, `substrate/runtime.py`; Test `tests/test_substrate_lifecycle.py`.

**Interfaces:** `env.py`: `idle_timeout_seconds() -> float | None` (`KAGENT_IDLE_TIMEOUT`, Go duration like `"300s"`, `"1m30s"`; unset, invalid or ≤ 0 → `None`), `drain_timeout_seconds() -> float` (`KAGENT_DRAIN_TIMEOUT`, default `1200.0`, invalid → default). `idle.py`: port of `IdleMonitor` and `IdleActivity` (`_idle.py`: one timer per wakeup, paused while work runs, generations, retry codes UNAVAILABLE/DEADLINE_EXCEEDED/ABORTED/FAILED_PRECONDITION/RESOURCE_EXHAUSTED/CANCELLED/INTERNAL/UNKNOWN/UNIMPLEMENTED with jittered backoff 1→30 s, terminal NOT_FOUND/PERMISSION_DENIED). `KAgentTaskStore` gains `enable_idle_reporting(timeout: float) -> IdleMonitor`, `async def drain(self, timeout: float) -> bool` (sets `draining`; waits for the monitor to go inactive, bounded; on timeout sets `aborted`, cancels running turns, waits again; returns whether the idle report was accepted). `SubstrateRuntime` gains `async def drain_until_suspended(self) -> None`: if the store has no session identity return; `set_serving(False)`; `if not await store.drain(drain_timeout_seconds()): return`; then `await asyncio.Event().wait()` (a cancel, i.e. a second SIGTERM, ends it). The readiness `on_ready` is wired to the monitor's `on_ready`.

- [ ] **Step 1: Failing tests.** `test_go_durations` (params: `"300s"→300`, `"1m30s"→90`, `"2h"→7200`, `"1.5s"→1.5`, `"abc"→None`, `""→None`, `"0s"→None`); `test_drain_timeout_default_and_invalid`; `test_an_idle_runtime_reports_idle_after_the_timeout_and_a_probe_rearms_it` (fake clock); `test_work_pauses_the_idle_timer`; `test_busy_and_transient_report_errors_are_retried_terminal_ones_stop` (params per code); `test_drain_waits_for_the_running_turn_then_reports_idle`; `test_drain_aborts_a_turn_that_outlasts_the_timeout_and_the_turn_fails_with_the_resend_message`; `test_drain_returns_false_when_the_control_plane_refuses_for_good` (`NOT_FOUND`); `test_drain_until_suspended_returns_at_once_without_a_session_identity`; `test_drain_until_suspended_blocks_until_cancelled_once_idle_is_accepted`.
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement** the modules and methods above by porting `_idle.py`, `_runtime_env.py`, and `KAgentTaskStore.drain/enable_idle_reporting/_cancel_running_turns`.
- [ ] **Step 4: Run;** expect PASS.
- [ ] **Step 5: Commit** `Substrate: idle reporting and drain`.

### Task 8: Lifespan, gate app, cluster gate (user-run)

**Files:** Create `src/orchestrator_agent/substrate/lifespan.py`, `substrate/gate.py` (throwaway), `docs/superpowers/specs/2026-12-10-kagent-harness-gate-results.md`; Test `tests/test_substrate_lifespan.py`.

**Interfaces:** `lifespan.py`:
```python
def substrate_lifespan(build_executor: Callable[[Bootstrap], AgentExecutor]) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]
def create_substrate_app(build_executor: Callable[[Bootstrap], AgentExecutor], *, title: str) -> FastAPI  # only /health; no middleware
```
Startup: require `SUBSTRATE_DATA_DIR` exists and is writable (else `RuntimeError` naming the path); read `KAGENT_BOOTSTRAP_JSON` (missing → `RuntimeError`); `load_bootstrap`; build `ControllerClient(bootstrap.runtime.control_plane_url)`, `KAgentTaskStore`, enable idle reporting from `env.idle_timeout_seconds()`, `SubstrateRequestHandler`, `SubstrateRuntime`; enter it; on shutdown `await runtime.drain_until_suspended()` then exit the runtime and close the client. `GET /health` returns `{"status": "ok"}` without any database. `gate.py`: `app = create_substrate_app(lambda b: EchoExecutor(), title="substrate gate")`; `EchoExecutor` appends each message text to `<SUBSTRATE_DATA_DIR>/gate/log.txt`, writes one line per call with the sorted header *names* and whether `authorization` starts with `Bearer ` and the `x-user-id` value, tries a TCP connect to every `host:port` in env `GATE_PROBE_HOSTS` (comma-separated) and logs success/failure, then completes with the file's line count.

- [ ] **Step 1: Failing tests:** `test_startup_fails_without_a_writable_data_dir` (params: missing dir, read-only dir; message names the path); `test_startup_fails_without_the_bootstrap_variable`; `test_health_needs_no_database`; `test_the_app_serves_a_turn_over_grpc_with_a_fake_controller` (monkeypatch `ControllerClient` to the fake from `tests/substrate_fakes.py`, `EchoExecutor`; a gRPC send ends COMPLETED and `SettleTask` was called).
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement** `lifespan.py` and `gate.py`.
- [ ] **Step 4: Run;** expect PASS. Then `uv run ruff format && uv run ruff check .`.
- [ ] **Step 5: Commit** `Substrate: lifespan and a gate app for the first cluster check`.
- [ ] **Step 6 (user): Build and pin the gate image.** `docker build --build-arg UV_EXTRA_ARGS="--extra substrate" -t <registry>/orchestrator-agent-gate:dev .`, push, and note the `@sha256:` digest (CI only pushes from `main` and tags).
- [ ] **Step 7 (user): Run the gate on the cluster.** A `Harness` (`byo`) with that digest, `workload.command: ["uvicorn","orchestrator_agent.substrate.gate:app","--host","0.0.0.0","--port","8080"]`, `env`: `AGENT_MODE=substrate`, `GATE_PROBE_HOSTS=<core-host:port>,<llm-host:port>,<postgres-host:port>`, plus a worker pool and snapshot location; an `Agent` using it. Record every answer in `docs/superpowers/specs/2026-12-10-kagent-harness-gate-results.md`:
  1. Did the Session start and answer a message (gateway accepted the runtime; task COMPLETED visible in kagent)?
  2. Is `/data` mounted (the log file exists) and does a checkpoint restore bring back the log as of the checkpoint, and a fork the parent's log up to the checkpoint?
  3. Which header names reach the runtime, does `authorization` hold a bearer, what is `x-user-id`? (The person-token carrier question.)
  4. Which of Core, the LLM endpoint and Postgres can the Actor reach? How does a BYO Actor get an LLM key (ModelConfig placeholder injection or other)?
  5. Delete the pod mid-turn: is the turn refused/aborted with the resend message; does a second SIGTERM end the process under uvicorn?
  6. Does a concurrent second send get the busy refusal?
- [ ] **Step 8: Decide.** If any answer contradicts the spec (no `/data`, no person-token carrier, gateway rejects the runtime), stop and bring the results back to the user to revise the design before Task 9. Otherwise continue.

### Task 9: State backend seam and the `/data` backend

**Files:** Modify `src/orchestrator_agent/persistence.py`, `src/orchestrator_agent/turn.py`; Create `src/orchestrator_agent/substrate/state_store.py`; Test `tests/test_substrate_state_store.py`, extend `tests/test_turn.py`.

**Interfaces:**
```python
class StatePersistence(Protocol):            # persistence.py
    async def load_thread(self) -> StoredThread | None
    async def save_turn(self, state: SearchState, base: StoredThread | None) -> SearchState
    async def commit(self) -> None            # make the saved turn durable
    async def rollback(self) -> None
class StateBackend(Protocol):                # persistence.py
    def open(self, conversation: str, run_id: UUID) -> StatePersistence
    @property
    def run_session(self) -> Session | None   # what run_turn records its run in; None: no run record
class PostgresStateBackend: ...              # persistence.py: open() -> PostgresStatePersistence(thread_id, run_id, db.session) (lazy `from orchestrator.core.db import db`); run_session -> db.session
```
`PostgresStatePersistence` gains `commit()` (`self.session.commit()`) and `rollback()`. `turn.run_turn(agent, db_session: Session | None, …)`: records the `AgentRunTable` row and commits only when `db_session` is not None. `FileStatePersistence(root: Path, conversation: str, run_id: UUID)` in `state_store.py` implements `StatePersistence`: `load_thread()` reads `<root>/orchestrator-agent/conversations/<sha256(conversation)>.json` (`{"state": …, "sequence": n, "agent_type": "a2a", "updated_at": iso}`, built with `persistence.snapshot_data`/`read_state` so older shapes load); `save_turn` writes the new state to a staged temp file in the same directory (`fsync`) and returns it unchanged (one active turn: no merge); `commit()` renames the staged file over the target; `rollback()` removes it. `class FileStateBackend(root: Path)` implements `StateBackend` with `run_session -> None`.

- [ ] **Step 1: Failing tests.** `test_run_turn_without_a_session_records_no_run` (extend `tests/test_turn.py` using its stubs: no `AgentRunTable` added, no commit). In `tests/test_substrate_state_store.py`: `test_save_then_commit_then_load_round_trips`; `test_nothing_is_visible_before_commit_and_nothing_after_rollback`; `test_a_crash_between_save_and_commit_leaves_the_previous_state` (staged file left behind is ignored and cleaned on next `save_turn`); **Review Focus 1** `test_a_corrupt_file_is_quarantined_and_the_conversation_starts_empty` (params: truncated JSON, empty file, wrong shape): `load_thread()` returns `None`, the file is renamed `*.corrupt-<n>`, an error is logged, and the next save works; **Review Focus 4** `test_any_conversation_key_maps_to_one_file_under_the_root` (params: `""`, `"../../etc/passwd"`, `"a/b"`, 10 000 chars, unicode, NUL): exactly one file, inside `conversations/`; `test_two_keys_do_not_share_a_file`; `test_an_older_state_shape_still_loads` (reuse a fixture used by `tests/test_persistence_read.py`); a type check that both `PostgresStatePersistence` and `FileStatePersistence` satisfy `StatePersistence` (`typing.assert_type`-style helper function included in mypy run).
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement** the Protocols, the Postgres `commit`/`rollback`/backend, the `run_turn` change and `state_store.py`. Atomic write: temp file in the same directory, `os.fsync`, `os.replace`.
- [ ] **Step 4: Run** `uv run pytest tests/test_substrate_state_store.py tests/test_turn.py tests/test_persistence_read.py -v`; expect PASS.
- [ ] **Step 5: Commit** `State backends: a persistence interface and a file backend for substrate mode`.

### Task 10: Strict outbound identity

**Files:** Modify `src/orchestrator_agent/mcp_client.py`; Create `src/orchestrator_agent/substrate/identity.py`; Test `tests/test_substrate_identity.py`, extend `tests/test_mcp_client.py`.

**Interfaces:** `mcp_client.py`: `class NoPersonTokenError(Exception)`; `def forbid_service_token_for_runs() -> None` (module flag; set once at substrate startup); `@contextmanager def service_identity() -> Iterator[None]` (the only place the service token is allowed once forbidden: startup `verify_tool_contract`, which lists tool definitions for no person). `_ContextVarBearerAuth.async_auth_flow` raises `NoPersonTokenError("no person's token reached the agent; Core is not called as the service")` when no per-run token exists and the service token is forbidden outside `service_identity()`. `identity.py`: `def person_token(context: RequestContext) -> str | None` reads `state["headers"]["authorization"]` (`Bearer <token>`, case-insensitive scheme, non-blank token) then message metadata `auth_token`/`authToken` (as `WFOAgentExecutor._parse_auth_token`); the gate (Task 8 answer 3) decides which carrier is real, and this function is the single place to change.

- [ ] **Step 1: Failing tests** (parametrize): `person_token` cases `Bearer abc → abc`, `bearer abc → abc`, `Bearer  → None`, `Basic abc → None`, missing → None, metadata `auth_token` used when no header, header wins over metadata. **Review Focus 5**: with the service token forbidden, a request with no bound token raises `NoPersonTokenError` and never calls `token_manager.get_token` (assert the mock is not awaited); with a bound token it sends that token; inside `service_identity()` it uses the service token; with the flag unset (standalone) the service-token fallback is unchanged. Add a test that fails the build if a new `token_manager.get_token` call site appears outside `mcp_client.py`/`auth.py` (`grep`-style test over `src/`), since each such site would bypass the guard.
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement.** First `grep -rn "token_manager\.\|get_token\|refresh_token" src --include=*.py`; every call site other than `auth.py` and `_ContextVarBearerAuth` must be routed through the guard, and the HTTP fetches of form options and exports share `_ContextVarBearerAuth`'s selection (verify in `form_fill/widgets.py`; fix any that do not).
- [ ] **Step 4: Run;** expect PASS, plus `uv run pytest tests/test_mcp_client.py tests/test_auth.py -v` unchanged.
- [ ] **Step 5: Commit** `Substrate: Core is called as the person, never as the service`.

### Task 11: The agent as the substrate executor

**Files:** Modify `src/orchestrator_agent/adapters/a2a/adapter.py`, `src/orchestrator_agent/turn.py` (add `SingleSessionTurns`), `src/orchestrator_agent/app.py`, `src/orchestrator_agent/substrate/lifespan.py`; Test `tests/test_substrate_agent.py`.

**Interfaces:** `WFOAgentExecutor.__init__(self, agent, transports=None, *, state: StateBackend | None = None, turns: ConversationLocks | None = None, commit_before_settle: bool = False)`; defaults reproduce today's behaviour exactly (`PostgresStateBackend()`, `ConversationLocks()`, commit immediately). `turn.SingleSessionTurns(ConversationLocks)`: `turn()` yields without superseding or gating, `shared()`/`exclusive()` return `contextlib.nullcontext()`. With `commit_before_settle` the executor, after `save_turn`, puts `persistence.commit` on `context.call_context.state[BEFORE_SETTLE_KEY]` instead of committing, and on any failure or cancel calls `persistence.rollback()`. In substrate mode the executor binds `person_token(context)` instead of `_parse_auth_token`, and turns `NoPersonTokenError` into a failed task with its message. `app.py`: `create_app()` returns today's FastAPI app unchanged when `AGENT_MODE == "standalone"`; otherwise `create_substrate_app(build_agent_executor, title="WFO Search Agent")` where `build_agent_executor(bootstrap)` builds the model, form-fill skill and agent as `lifespan` does today, calls `forbid_service_token_for_runs()`, runs `verify_tool_contract` inside `service_identity()`, and returns `WFOAgentExecutor(agent, state=FileStateBackend(agent_settings.SUBSTRATE_DATA_DIR), turns=SingleSessionTurns(), commit_before_settle=True)`. Module-level `app = create_app()`; `DATABASE_URI` and `init_database` are not used in substrate mode.

- [ ] **Step 1: Failing tests** (stub the agent turn as `tests/test_concurrent_requests.py` does: `mock_event_stream`, `stub_a2a_persistence` from `tests/conftest.py`; fake controller from Task 3):
  - `test_a_turn_over_grpc_stores_memory_in_the_data_dir_and_settles` (`tmp_path` as `SUBSTRATE_DATA_DIR`): completed task; the conversation file exists; **order**: the state file is committed after the boundary `UpdateTask` and before `SettleTask` (assert via the fake's call log and a spy on `commit`).
  - **Review Focus 3** `test_a_failed_boundary_save_leaves_the_memory_as_it_was`: boundary `UpdateTask` fails → no `SettleTask`, the state file unchanged, the staged file removed.
  - `test_a_second_turn_continues_the_first_ones_memory_after_a_simulated_restore`: build a new executor on the same dir; the second turn's `prior_state` carries the first turn's history.
  - `test_the_conversation_key_still_follows_the_lineage_headers`: `x-kagent-root-context-id` selects the file.
  - `test_no_person_token_fails_the_task_with_the_clear_message` (**Review Focus 5**, end to end: Core is never called, task FAILED).
  - `test_standalone_executor_defaults_are_unchanged`: the existing `tests/test_adapters.py`, `tests/test_concurrent_requests.py`, `tests/test_concurrent_turns.py` pass untouched.
  - `test_create_app_in_standalone_mode_is_the_same_app` (routes equal the pre-change set, `AuthMiddleware` present) and `test_create_app_in_substrate_mode_has_only_health` (no `/mcp`, `/v1`, `/agui`, no `AuthMiddleware`).
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Implement.** Edit `adapter.py` minimally: constructor parameters, `self._state.open(conversation, run_id)` in place of the direct `PostgresStatePersistence(...)`, `persistence.commit()/rollback()` in place of `db.session.commit()/rollback()`, `run_turn(self.agent, self._state.run_session, …)`, and the deferred-commit branch. Move nothing else.
- [ ] **Step 4: Run** `uv run pytest -q` (whole suite); expect PASS and the guard test from Task 1 still green.
- [ ] **Step 5: Commit** `Substrate mode: the agent as the runtime's executor`.

### Task 12: The artefact, docs, runbook, cleanup

**Files:** Create `deploy/kagent/harness.yaml`, `deploy/kagent/agent.example.yaml`, `docs/guides/kagent-harness.md`, `docs/guides/kagent-harness-cluster-run.md`; Modify `.github/workflows/ci.yml` (deploy job), `mkdocs.yml`, `docs/reference/configuration.md`, `README.md`; Delete `src/orchestrator_agent/substrate/gate.py`; Test `tests/test_substrate_manifests.py`.

**Interfaces:** none produced for code. The deploy job gives the `substrate` variant's push step an `id: push` and a following step that writes to `$GITHUB_STEP_SUMMARY` the digest (`${{ steps.push.outputs.digest }}`) and the contents of `deploy/kagent/harness.yaml` with `@sha256:REPLACE_WITH_DIGEST` replaced by `<image>@<digest>`.

- [ ] **Step 1: Failing test** `tests/test_substrate_manifests.py` (parse with `yaml.safe_load_all`): `harness.yaml` has `apiVersion: api.kagent.dev/v1alpha3`, `kind: Harness`, a `byo` runtime variant, `workload.image` equal to the placeholder or matching `^[^[:space:]@]+@sha256:[a-f0-9]{64}$`, `workload.command` equal to the Dockerfile `CMD` list, `env` containing `AGENT_MODE=substrate`, `substrate.workerPoolRef` and `substrate.snapshotPolicy.location`; **no env name contains `KEY`, `TOKEN`, `SECRET` or `PASSWORD`**; `agent.example.yaml` has `harnessRef.name` equal to the Harness's name. Take exact field names from kagent's Harness CRD (`helm/kagent-crds/templates/api.kagent.dev_harnesses.yaml` in kagent-dev/kagent) and from `go/harness/claude/README.md` for the surrounding shape.
- [ ] **Step 2: Run;** expect FAIL.
- [ ] **Step 3: Write the manifests** from the gate results (what the BYO Actor needs for credentials and egress, recorded in the gate-results doc; state any unresolved gap in the manifest comments and the guide).
- [ ] **Step 4: Docs.** `docs/guides/kagent-harness.md` (what it is, how to enable `AGENT_MODE=substrate`, the image variant, the Harness, what is not available in this mode, state on `/data`, the identity rule), rows for `AGENT_MODE` and `SUBSTRATE_DATA_DIR` in `docs/reference/configuration.md`, a README paragraph, mkdocs nav entry under Guides. `docs/guides/kagent-harness-cluster-run.md` is the user's runbook (the acceptance run from the spec's Testing section): create a Session; send a turn that makes a Core call as a real person; checkpoint; send another turn; restore the checkpoint and confirm the agent's memory is the checkpoint's; fork and confirm the fork has the parent's memory at the checkpoint and diverges after; send a concurrent turn and see it refused; delete the pod mid-turn and see the drain ("send again"). Each step names the expected observation.
- [ ] **Step 5: Remove the gate.** `git rm src/orchestrator_agent/substrate/gate.py`; keep the gate-results document.
- [ ] **Step 6: Verify once.** `uv run ruff format . && uv run ruff check . && uv run mypy src/ && uv run pytest -q && uv run mkdocs build --strict`; all pass.
- [ ] **Step 7: Commit** `Substrate: Harness manifests, guide and cluster runbook`.
- [ ] **Step 8 (user, required before the work counts as done): run `docs/guides/kagent-harness-cluster-run.md` on the cluster.** Record the outcome in the gate-results document; the work is not done until it has passed.
