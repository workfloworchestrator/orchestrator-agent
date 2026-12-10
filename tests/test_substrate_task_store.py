"""Tests for ``KAgentTaskStore``: A2A tasks persisted through the controller's TaskStoreService.

Each test runs the store against :class:`tests.substrate_fakes.FakeTaskStoreService` over a real local gRPC server.
"""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import asyncio
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

import grpc
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import a2a_pb2
from a2a.utils.errors import InternalError, InvalidParamsError

from orchestrator_agent.substrate import controller as controller_module
from orchestrator_agent.substrate.controller import ControllerClient, target_from_url
from orchestrator_agent.substrate.stubs import task_store_pb2, task_store_pb2_grpc
from orchestrator_agent.substrate.task_store import (
    AUTHORIZATION_METADATA,
    BEFORE_SETTLE_KEY,
    DISPATCH_HEADER,
    FAILED_SAVE_KEY,
    NATIVE_SETTLED_KEY,
    PERSISTED_KEY,
    PRODUCER_KEY,
    VERSIONS_KEY,
    KAgentTaskStore,
)
from tests.substrate_fakes import FakeTaskStoreService, fake_controller, within

SESSION_ID = str(uuid4())
TASK_ID = "task-1"
DISPATCH_ID = str(uuid4())


def make_task(state: a2a_pb2.TaskState = a2a_pb2.TASK_STATE_SUBMITTED) -> a2a_pb2.Task:
    return a2a_pb2.Task(id=TASK_ID, context_id="context-1", status=a2a_pb2.TaskStatus(state=state))


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    path = tmp_path / "name"
    path.write_text(f"session-{SESSION_ID}\n")
    return path


@pytest.fixture
async def controller() -> AsyncIterator[tuple[ControllerClient, FakeTaskStoreService]]:
    async with fake_controller() as pair:
        yield pair


@pytest.fixture
def fake(controller: tuple[ControllerClient, FakeTaskStoreService]) -> FakeTaskStoreService:
    return controller[1]


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def store(
    controller: tuple[ControllerClient, FakeTaskStoreService], identity: Path, sleeps: list[float]
) -> KAgentTaskStore:
    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    return KAgentTaskStore(controller[0], identity, sleep=record_sleep)


async def updated_to(context: ServerCallContext, version: int) -> None:
    """Return once the request's save of the task has landed at ``version``."""
    while context.state.get(VERSIONS_KEY, {}).get(TASK_ID) != version:
        await asyncio.sleep(0.001)


async def test_first_save_creates_then_updates_with_the_returned_version(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    context = ServerCallContext()

    assert await store.get(TASK_ID, context) is None
    await store.save(make_task(a2a_pb2.TASK_STATE_SUBMITTED), context)
    await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)

    assert fake.calls == [("GetTask", TASK_ID), ("CreateTask", TASK_ID), ("UpdateTask", TASK_ID, 1)]
    assert await store.get(TASK_ID, ServerCallContext()) == make_task(a2a_pb2.TASK_STATE_WORKING)


async def test_every_call_carries_the_placeholder_authorization_and_the_session_id(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    context = ServerCallContext(state={NATIVE_SETTLED_KEY: True})

    await store.save(make_task(a2a_pb2.TASK_STATE_SUBMITTED), context)
    await store.save(make_task(a2a_pb2.TASK_STATE_COMPLETED), context)
    listed = await store.list(a2a_pb2.ListTasksRequest(), context)
    await store.report_idle(SESSION_ID)

    assert [call[0] for call in fake.calls] == [
        "GetTask",
        "CreateTask",
        "UpdateTask",
        "SettleTask",
        "ListTasks",
        "ReportIdle",
    ]
    assert list(listed.tasks) == [make_task(a2a_pb2.TASK_STATE_COMPLETED)]
    assert fake.metadata == [AUTHORIZATION_METADATA] * len(fake.calls)
    assert {request.session_id for request in fake.requests} == {SESSION_ID}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("agent-x", id="not-a-session"),
        pytest.param("session-not-a-uuid", id="session-without-uuid"),
        pytest.param("", id="empty"),
    ],
)
async def test_a_bad_identity_is_an_internal_error(
    store: KAgentTaskStore, fake: FakeTaskStoreService, identity: Path, name: str
) -> None:
    identity.write_text(name)

    with pytest.raises(InternalError, match="unexpected runtime actor name"):
        await store.get(TASK_ID, ServerCallContext())
    assert not await store.has_session()
    assert fake.calls == []


@pytest.mark.parametrize(
    ("write_identity", "expected"),
    [pytest.param(True, True, id="session-identity"), pytest.param(False, False, id="no-identity-file")],
)
async def test_has_session_reads_the_identity_file(
    store: KAgentTaskStore, identity: Path, write_identity: bool, expected: bool
) -> None:
    if not write_identity:
        identity.unlink()

    assert await store.has_session() is expected


@pytest.mark.parametrize(
    ("code", "times", "update_calls", "delays", "succeeds"),
    [
        pytest.param(grpc.StatusCode.UNAVAILABLE, 3, 4, [0.1, 0.2, 0.4], True, id="unavailable-x3-recovers"),
        pytest.param(grpc.StatusCode.UNAVAILABLE, 4, 4, [0.1, 0.2, 0.4], False, id="unavailable-x4-gives-up"),
        pytest.param(grpc.StatusCode.DEADLINE_EXCEEDED, 1, 2, [0.1], True, id="deadline-exceeded-x1-recovers"),
        pytest.param(grpc.StatusCode.ABORTED, 1, 1, [], False, id="aborted-not-retried"),
        pytest.param(grpc.StatusCode.NOT_FOUND, 1, 1, [], False, id="not-found-on-update-not-retried"),
    ],
)
async def test_transient_codes_retry_four_times(
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    sleeps: list[float],
    code: grpc.StatusCode,
    times: int,
    update_calls: int,
    delays: list[float],
    succeeds: bool,
) -> None:
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_SUBMITTED), context)
    fake.fail("UpdateTask", code, times)

    if succeeds:
        await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
    else:
        with pytest.raises(grpc.aio.AioRpcError) as raised:
            await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
        assert raised.value.code() == code

    assert [call for call in fake.calls if call[0] == "UpdateTask"] == [("UpdateTask", TASK_ID, 1)] * update_calls
    assert sleeps == pytest.approx(delays)


@pytest.mark.parametrize(
    ("headers", "dispatch_id"),
    [
        pytest.param({DISPATCH_HEADER: DISPATCH_ID}, DISPATCH_ID, id="present"),
        pytest.param({}, "", id="absent"),
        pytest.param({DISPATCH_HEADER: ""}, "", id="empty-is-absent"),
    ],
)
async def test_dispatch_id_is_forwarded_on_the_first_save(
    store: KAgentTaskStore, fake: FakeTaskStoreService, headers: dict[str, str], dispatch_id: str
) -> None:
    await store.save(make_task(), ServerCallContext(state={"headers": headers}))

    [create] = [request for call, request in zip(fake.calls, fake.requests, strict=True) if call[0] == "CreateTask"]
    assert create.dispatch_id == dispatch_id
    assert create.HasField("dispatch_id") is bool(dispatch_id)


async def test_a_failed_save_stops_the_run_and_poisons_later_saves(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_SUBMITTED), context)
    producer = asyncio.create_task(asyncio.sleep(60))
    context.state[PRODUCER_KEY] = producer
    fake.fail("UpdateTask", grpc.StatusCode.ABORTED)

    with pytest.raises(grpc.aio.AioRpcError):
        await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
    with suppress(asyncio.CancelledError):
        await producer
    calls = list(fake.calls)

    assert producer.cancelled()
    with pytest.raises(InternalError, match="task persistence failed"):
        await store.save(make_task(a2a_pb2.TASK_STATE_FAILED), context)
    assert fake.calls == calls


@pytest.mark.parametrize(
    ("state", "native_settled", "settles"),
    [
        pytest.param(a2a_pb2.TASK_STATE_COMPLETED, True, True, id="completed"),
        pytest.param(a2a_pb2.TASK_STATE_CANCELED, True, True, id="canceled"),
        pytest.param(a2a_pb2.TASK_STATE_FAILED, True, True, id="failed"),
        pytest.param(a2a_pb2.TASK_STATE_REJECTED, True, True, id="rejected"),
        pytest.param(a2a_pb2.TASK_STATE_INPUT_REQUIRED, True, True, id="input-required"),
        pytest.param(a2a_pb2.TASK_STATE_AUTH_REQUIRED, True, True, id="auth-required"),
        pytest.param(a2a_pb2.TASK_STATE_SUBMITTED, True, False, id="submitted"),
        pytest.param(a2a_pb2.TASK_STATE_WORKING, True, False, id="working"),
        pytest.param(a2a_pb2.TASK_STATE_COMPLETED, False, False, id="completed-before-the-run-settled"),
    ],
)
async def test_a_boundary_state_settles_after_the_hook(
    store: KAgentTaskStore,
    fake: FakeTaskStoreService,
    state: a2a_pb2.TaskState,
    native_settled: bool,
    settles: bool,
) -> None:
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
    first = len(fake.calls)

    async def before_settle() -> None:
        fake.calls.append(("before_settle",))

    context.state[NATIVE_SETTLED_KEY] = native_settled
    context.state[BEFORE_SETTLE_KEY] = before_settle
    await store.save(make_task(state), context)

    settled = [("before_settle",), ("SettleTask", TASK_ID, 2)] if settles else []
    assert fake.calls[first:] == [("UpdateTask", TASK_ID, 1), *settled]


async def test_a_boundary_settle_waits_for_the_run_to_unwind(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
    first = len(fake.calls)
    unwound = asyncio.Event()
    store._executions[TASK_ID] = unwound

    async def before_settle() -> None:
        fake.calls.append(("before_settle",))

    context.state[NATIVE_SETTLED_KEY] = True
    context.state[BEFORE_SETTLE_KEY] = before_settle
    save = asyncio.create_task(store.save(make_task(a2a_pb2.TASK_STATE_CANCELED), context))
    await within(updated_to(context, 2))

    assert not save.done()
    assert ("before_settle",) not in fake.calls
    unwound.set()
    await save
    assert fake.calls[first:] == [("UpdateTask", TASK_ID, 1), ("before_settle",), ("SettleTask", TASK_ID, 2)]


async def test_settle_is_skipped_when_the_boundary_save_fails(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
    first = len(fake.calls)
    hook_calls: list[str] = []

    async def before_settle() -> None:
        hook_calls.append("called")

    context.state[NATIVE_SETTLED_KEY] = True
    context.state[BEFORE_SETTLE_KEY] = before_settle
    fake.fail("UpdateTask", grpc.StatusCode.ABORTED)

    with pytest.raises(grpc.aio.AioRpcError):
        await store.save(make_task(a2a_pb2.TASK_STATE_COMPLETED), context)
    assert hook_calls == []
    assert fake.calls[first:] == [("UpdateTask", TASK_ID, 1)]
    assert fake.tasks[TASK_ID][1] == 1


async def test_delete_is_refused(store: KAgentTaskStore, fake: FakeTaskStoreService) -> None:
    with pytest.raises(InvalidParamsError, match="task retention is managed by the session API"):
        await store.delete(TASK_ID, ServerCallContext())
    assert fake.calls == []


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        pytest.param("http://controller:8083", ("controller:8083", False), id="http-is-insecure"),
        pytest.param("https://controller.kagent.svc/", ("controller.kagent.svc", True), id="https-is-tls"),
        pytest.param("grpc://controller:8083", None, id="other-scheme"),
        pytest.param("http://controller:8083/api", None, id="with-path"),
        pytest.param("controller:8083", None, id="no-scheme"),
    ],
)
def test_the_controller_url_is_a_scheme_and_an_authority(url: str, expected: tuple[str, bool] | None) -> None:
    if expected is None:
        with pytest.raises(ValueError, match="controller API URL"):
            target_from_url(url)
    else:
        assert target_from_url(url) == expected


def test_the_settle_hook_module_imports_without_grpc() -> None:
    script = (
        "import sys; sys.modules['grpc'] = None; import orchestrator_agent.settle_hook; "
        "assert 'orchestrator_agent.substrate' not in sys.modules"
    )
    env = {**os.environ, "DATABASE_URI": "postgresql://test:test@localhost:5432/test"}

    # The command is this interpreter and a constant script.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", script], env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


async def test_the_saved_task_is_the_task_as_it_was_passed(store: KAgentTaskStore, fake: FakeTaskStoreService) -> None:
    context = ServerCallContext()
    await store.get(TASK_ID, context)
    task = make_task(a2a_pb2.TASK_STATE_SUBMITTED)
    session_id = store._session_id

    async def session_id_while_the_sdk_moves_on() -> str:
        # The SDK mutates its cached task in place while a save awaits.
        task.status.state = a2a_pb2.TASK_STATE_COMPLETED
        return await session_id()

    store._session_id = session_id_while_the_sdk_moves_on  # type: ignore[method-assign]
    await store.save(task, context)

    [create] = [request for call, request in zip(fake.calls, fake.requests, strict=True) if call[0] == "CreateTask"]
    assert create.task.status.state == a2a_pb2.TASK_STATE_SUBMITTED
    assert create.session_id == SESSION_ID


@pytest.mark.parametrize(
    ("state", "fails", "persisted"),
    [
        pytest.param(a2a_pb2.TASK_STATE_SUBMITTED, False, True, id="submitted"),
        pytest.param(a2a_pb2.TASK_STATE_WORKING, False, True, id="working"),
        pytest.param(a2a_pb2.TASK_STATE_COMPLETED, False, False, id="boundary"),
        pytest.param(a2a_pb2.TASK_STATE_SUBMITTED, True, False, id="failed-save"),
    ],
)
async def test_the_first_save_is_signalled_only_once_an_active_state_landed(
    store: KAgentTaskStore, fake: FakeTaskStoreService, state: a2a_pb2.TaskState, fails: bool, persisted: bool
) -> None:
    signal = asyncio.Event()
    context = ServerCallContext(state={PERSISTED_KEY: signal})
    if fails:
        fake.fail("CreateTask", grpc.StatusCode.ABORTED)

    with suppress(grpc.aio.AioRpcError):
        await store.save(make_task(state), context)

    assert signal.is_set() is persisted


async def test_a_save_cancelled_in_flight_counts_as_failed(store: KAgentTaskStore, fake: FakeTaskStoreService) -> None:
    context = ServerCallContext()
    release = fake.hold("CreateTask")
    saving = asyncio.create_task(store.save(make_task(), context))
    await within(fake.wait_for_call(lambda call: call[0] == "CreateTask"))

    saving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await within(saving)
    release.set()

    # It may have committed: every later save of the request fails without calling the controller.
    assert isinstance(context.state[FAILED_SAVE_KEY], asyncio.CancelledError)
    calls = list(fake.calls)
    with pytest.raises(InternalError, match="task persistence failed"):
        await store.save(make_task(a2a_pb2.TASK_STATE_FAILED), context)
    assert fake.calls == calls


async def test_a_failed_save_by_the_producer_itself_does_not_cancel_it(
    store: KAgentTaskStore, fake: FakeTaskStoreService
) -> None:
    context = ServerCallContext()
    await store.save(make_task(a2a_pb2.TASK_STATE_SUBMITTED), context)
    fake.fail("UpdateTask", grpc.StatusCode.ABORTED)

    async def produce() -> str:
        context.state[PRODUCER_KEY] = asyncio.current_task()
        with suppress(grpc.aio.AioRpcError):
            await store.save(make_task(a2a_pb2.TASK_STATE_WORKING), context)
        # A cancellation the save requested of this very task would be delivered here.
        await asyncio.sleep(0)
        return "survived"

    assert await within(asyncio.create_task(produce())) == "survived"
    assert isinstance(context.state[FAILED_SAVE_KEY], grpc.aio.AioRpcError)


async def test_closing_the_client_leaves_an_injected_channel_open(
    controller: tuple[ControllerClient, FakeTaskStoreService],
) -> None:
    target = controller[0].target
    async with grpc.aio.insecure_channel(target) as channel:
        client = ControllerClient(f"http://{target}", channel=channel)
        await client.aclose()

        stub = task_store_pb2_grpc.TaskStoreServiceStub(channel)  # type: ignore[no-untyped-call]
        await stub.ReportIdle(task_store_pb2.TaskStoreServiceReportIdleRequest(session_id=SESSION_ID), timeout=5.0)

    assert controller[1].calls == [("ReportIdle",)]


@pytest.mark.parametrize(
    ("roots", "expected"),
    [
        pytest.param(b"-----BEGIN CERTIFICATE-----\n", b"-----BEGIN CERTIFICATE-----\n", id="ssl-cert-file"),
        pytest.param(None, None, id="bundled-roots"),
    ],
)
def test_tls_trusts_ssl_cert_file_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roots: bytes | None, expected: bytes | None
) -> None:
    seen: list[bytes | None] = []
    monkeypatch.setattr(grpc, "ssl_channel_credentials", lambda root_certificates=None: seen.append(root_certificates))
    if roots is None:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    else:
        (tmp_path / "ca.pem").write_bytes(roots)
        monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "ca.pem"))

    controller_module._tls_credentials()

    assert seen == [expected]
