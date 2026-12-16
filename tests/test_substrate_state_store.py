# Copyright 2019-2026 SURF, GÉANT.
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

"""The state backends: the file backend under ``/data`` and the Postgres one, behind one interface."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

os.environ.setdefault("DATABASE_URI", "postgresql://test:test@localhost:5432/test")

import pytest  # noqa: E402
from structlog.testing import capture_logs  # noqa: E402

from orchestrator_agent.persistence import (  # noqa: E402
    PostgresStateBackend,
    PostgresStatePersistence,
    StateBackend,
    StatePersistence,
    read_state,
    snapshot_data,
)
from orchestrator_agent.state import FormPhase, SearchState  # noqa: E402
from orchestrator_agent.substrate.state_store import FileStateBackend, FileStatePersistence  # noqa: E402

CONVERSATION = "2d2900fa-e77a-428c-a385-7f46cf16a457"


def _digest(conversation: str) -> str:
    return hashlib.sha256(conversation.encode("utf-8", errors="surrogatepass")).hexdigest()


def _folder(root: Path) -> Path:
    return root / "orchestrator-agent" / "conversations"


def _file(root: Path, conversation: str = CONVERSATION) -> Path:
    return _folder(root) / f"{_digest(conversation)}.json"


def _persistence(root: Path, conversation: str = CONVERSATION) -> FileStatePersistence:
    return FileStatePersistence(root, conversation, uuid4())


def _files(root: Path) -> list[str]:
    return sorted(path.name for path in _folder(root).iterdir()) if _folder(root).exists() else []


async def _saved(root: Path, state: SearchState, conversation: str = CONVERSATION) -> None:
    persistence = _persistence(root, conversation)
    await persistence.save_turn(state, None)
    await persistence.commit()


class TestRoundTrip:
    @pytest.mark.asyncio
    async def test_save_then_commit_then_load_round_trips(self, tmp_path: Path) -> None:
        state = SearchState(owner="alice", user_input="find", message_history=[{"kind": "request", "parts": []}])
        writer = _persistence(tmp_path)

        returned = await writer.save_turn(state, None)
        await writer.commit()

        assert returned is state
        thread = await _persistence(tmp_path).load_thread()
        assert thread is not None
        assert (thread.thread_id, thread.agent_type) == (CONVERSATION, "a2a")
        assert thread.state == state
        assert thread.updated_at.tzinfo is not None
        assert json.loads(_file(tmp_path).read_text()).keys() == {"state", "sequence", "agent_type", "updated_at"}

    @pytest.mark.asyncio
    async def test_there_is_no_thread_before_the_first_save(self, tmp_path: Path) -> None:
        assert await _persistence(tmp_path).load_thread() is None

    @pytest.mark.asyncio
    async def test_a_later_turn_replaces_the_state_and_counts_on(self, tmp_path: Path) -> None:
        await _saved(tmp_path, SearchState(owner="first"))
        second = _persistence(tmp_path)
        base = await second.load_thread()

        await second.save_turn(SearchState(owner="second"), base)
        await second.commit()

        assert json.loads(_file(tmp_path).read_text())["sequence"] == 1
        thread = await _persistence(tmp_path).load_thread()
        assert thread is not None and thread.state.owner == "second"
        assert _files(tmp_path) == [_file(tmp_path).name]

    @pytest.mark.asyncio
    async def test_an_older_state_shape_still_loads(self, tmp_path: Path) -> None:
        stale_query: dict[str, Any] = {"aggregate": {"aggregations": []}}  # a shape a later model no longer takes
        data = snapshot_data(SearchState(owner="alice"), 3) | {
            "agent_type": "a2a",
            "updated_at": "2026-10-20T00:00:00Z",
        }
        data["state"] = data["state"] | {"query": stale_query}
        _folder(tmp_path).mkdir(parents=True)
        _file(tmp_path).write_text(json.dumps(data))

        thread = await _persistence(tmp_path).load_thread()

        assert thread is not None
        assert (thread.state.owner, thread.state.query) == ("alice", None)
        assert _files(tmp_path) == [_file(tmp_path).name]  # readable once the cache is let go: not quarantined


# A waiting form as the code before workflow approval became the framework's tool approval wrote it: fields that are
# gone since (``values``, ``resolved``, ``pending``, ...) and a status of its own (``opening``).
_OLDER_FORM_FILL: dict[str, Any] = {
    "workflow_key": "create_port",
    "values": {"port_mode": "tagged"},
    "pages": [],
    "page_inputs": [{"port_mode": "tagged"}],
    "resolved": {"customer": {"value": "c-1", "label": "SURF"}},
    "waiting": [],
    "consents": {},
    "asked": [],
    "interpreted": {},
    "pending": {"ask": [{"name": "port_mode"}]},
    "unseen": True,
}


class TestAnOlderFormFillShape:
    """A conversation file written before the form-fill rework loads, or is moved aside, as ``read_state`` decides."""

    @pytest.mark.parametrize(
        ("status", "loads"),
        [
            pytest.param("gathering", True, id="gathering-loads-without-the-fields-that-are-gone"),
            pytest.param("confirming", True, id="confirming-loads-without-the-fields-that-are-gone"),
            pytest.param("done", True, id="done-loads"),
            pytest.param("opening", False, id="opening-no-longer-exists-and-is-moved-aside"),
        ],
    )
    @pytest.mark.asyncio
    async def test_it_loads_or_is_quarantined_exactly_when_read_state_would_drop_it(
        self, tmp_path: Path, status: str, loads: bool
    ) -> None:
        state = snapshot_data(SearchState(owner="alice"), 2)["state"] | {
            "form_fill": _OLDER_FORM_FILL | {"status": status}
        }
        _folder(tmp_path).mkdir(parents=True)
        _file(tmp_path).write_bytes(_document(state=state, sequence=2))

        with capture_logs() as logs:
            thread = await _persistence(tmp_path).load_thread()

        assert (read_state({"state": state}, "t") is not None) is loads  # the standalone reading agrees
        if loads:
            assert thread is not None and thread.state.form_fill is not None
            form = thread.state.form_fill
            assert (form.workflow_key, form.status, form.page_inputs) == (
                "create_port",
                FormPhase(status),
                [{"port_mode": "tagged"}],
            )
            assert thread.state.owner == "alice"
            assert _files(tmp_path) == [_file(tmp_path).name]
        else:
            assert thread is None
            assert _files(tmp_path) == [f"{_file(tmp_path).name}.corrupt-1"]
            (error,) = (entry for entry in logs if entry["log_level"] == "error")
            assert error["reason"] == "the state no longer validates (form_fill: enum)"
            assert "tagged" not in str(logs) and "SURF" not in str(logs)  # never the content


class TestAtomicity:
    @pytest.mark.asyncio
    async def test_nothing_is_visible_before_commit_and_nothing_after_rollback(self, tmp_path: Path) -> None:
        await _saved(tmp_path, SearchState(owner="before"))
        turn = _persistence(tmp_path)

        await turn.save_turn(SearchState(owner="after"), None)
        seen_before_commit = await _persistence(tmp_path).load_thread()
        await turn.rollback()
        await turn.rollback()  # nothing is staged any more
        await turn.commit()  # and nothing is committed
        seen_after_rollback = await _persistence(tmp_path).load_thread()

        assert seen_before_commit is not None and seen_before_commit.state.owner == "before"
        assert seen_after_rollback is not None and seen_after_rollback.state.owner == "before"
        assert _files(tmp_path) == [_file(tmp_path).name]

    @pytest.mark.asyncio
    async def test_commit_is_idempotent_and_safe_with_nothing_staged(self, tmp_path: Path) -> None:
        idle = _persistence(tmp_path)
        await idle.commit()
        await idle.rollback()
        assert _files(tmp_path) == []

        turn = _persistence(tmp_path)
        await turn.save_turn(SearchState(owner="alice"), None)
        await turn.commit()
        await turn.commit()

        thread = await _persistence(tmp_path).load_thread()
        assert thread is not None and thread.state.owner == "alice"

    @pytest.mark.asyncio
    async def test_a_crash_between_save_and_commit_leaves_the_previous_state(self, tmp_path: Path) -> None:
        await _saved(tmp_path, SearchState(owner="before"))
        crashed = _persistence(tmp_path)
        await crashed.save_turn(SearchState(owner="lost"), None)  # the process dies here: no commit, no rollback
        assert len(_files(tmp_path)) == 2

        thread = await _persistence(tmp_path).load_thread()
        assert thread is not None and thread.state.owner == "before"  # the leftover is ignored

        restarted = _persistence(tmp_path)
        await restarted.save_turn(SearchState(owner="after"), thread)
        assert len(_files(tmp_path)) == 2  # the leftover is gone: only this turn's staged file is there
        await restarted.commit()

        assert _files(tmp_path) == [_file(tmp_path).name]
        final = await _persistence(tmp_path).load_thread()
        assert final is not None and final.state.owner == "after"

    @pytest.mark.asyncio
    async def test_a_leftover_of_another_conversation_is_not_touched(self, tmp_path: Path) -> None:
        other = _persistence(tmp_path, "other")
        await other.save_turn(SearchState(owner="other"), None)

        await _saved(tmp_path, SearchState(owner="mine"))

        await other.commit()
        thread = await _persistence(tmp_path, "other").load_thread()
        assert thread is not None and thread.state.owner == "other"


def _document(**changes: Any) -> bytes:
    """A stored file with a whole envelope, the given fields replaced."""
    document: dict[str, Any] = {"state": {}, "sequence": 0, "agent_type": "a2a", "updated_at": "2026-10-20T00:00:00Z"}
    return json.dumps(document | changes).encode()


# Strings that only the stored content holds: no log line may carry one of them.
CONTENT = ("not a list", "SECRET-MARKER")
_LEAKY_STATE = {"message_history": "not a list", "owner": ["SECRET-MARKER"], "query": {"x": "SECRET-MARKER"}}

CORRUPT = [
    pytest.param(b'{"state": {"owner": "al', id="truncated-json"),
    pytest.param(b"", id="empty-file"),
    pytest.param(b"\xff\xfe not text", id="not-utf8"),
    pytest.param(b'["a", "list"]', id="wrong-shape-list"),
    pytest.param(b'{"sequence": 1}', id="wrong-shape-no-state"),
    pytest.param(_document(state=_LEAKY_STATE), id="state-no-longer-validates"),
    pytest.param(_document(updated_at="yesterday"), id="updated-at-is-not-a-timestamp"),
    pytest.param(_document(sequence="x"), id="sequence-is-text"),
    pytest.param(_document(sequence=True), id="sequence-is-a-bool"),
    pytest.param(_document(sequence=-1), id="sequence-is-negative"),
]


class TestCorruptFile:
    @pytest.mark.parametrize("content", CORRUPT)
    @pytest.mark.asyncio
    async def test_a_corrupt_file_is_quarantined_and_the_conversation_starts_empty(
        self, tmp_path: Path, content: bytes
    ) -> None:
        _folder(tmp_path).mkdir(parents=True)
        _file(tmp_path).write_bytes(content)
        persistence = _persistence(tmp_path)

        with capture_logs() as logs:
            thread = await persistence.load_thread()

        assert thread is None
        quarantined = _file(tmp_path).with_name(_file(tmp_path).name + ".corrupt-1")
        assert _files(tmp_path) == [quarantined.name]
        assert quarantined.read_bytes() == content  # kept for a person to look at, not wiped
        (error,) = (entry for entry in logs if entry["log_level"] == "error")
        assert error["conversation"] == _digest(CONVERSATION)
        assert error["reason"]
        assert CONVERSATION not in str(logs)
        assert not [text for text in CONTENT if text in str(logs)]  # never the content

        await persistence.save_turn(SearchState(owner="fresh"), None)
        await persistence.commit()
        reread = await _persistence(tmp_path).load_thread()
        assert reread is not None and reread.state.owner == "fresh"
        assert quarantined.read_bytes() == content

    @pytest.mark.asyncio
    async def test_a_quarantine_never_overwrites_an_earlier_one(self, tmp_path: Path) -> None:
        _folder(tmp_path).mkdir(parents=True)
        _file(tmp_path).write_bytes(b"first")
        assert await _persistence(tmp_path).load_thread() is None
        _file(tmp_path).write_bytes(b"second")

        assert await _persistence(tmp_path).load_thread() is None

        kept = {path.name.rsplit(".", 1)[1]: path.read_bytes() for path in _folder(tmp_path).iterdir()}
        assert kept == {"corrupt-1": b"first", "corrupt-2": b"second"}


KEYS = [
    pytest.param("", id="empty"),
    pytest.param("../../etc/passwd", id="path-traversal"),
    pytest.param("a/b", id="slash"),
    pytest.param("x" * 10_000, id="10000-characters"),
    pytest.param("café ☃ 会話 \U0001f600", id="unicode"),
    pytest.param("a\x00b", id="nul"),
    pytest.param("lone\ud800surrogate", id="lone-surrogate"),
    pytest.param(".", id="dot"),
]


class TestConversationKey:
    @pytest.mark.parametrize("conversation", KEYS)
    @pytest.mark.asyncio
    async def test_any_conversation_key_maps_to_one_file_under_the_root(
        self, tmp_path: Path, conversation: str
    ) -> None:
        root = tmp_path / "data"
        root.mkdir()

        await _saved(root, SearchState(owner="alice"), conversation)

        assert [path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()] == [
            f"orchestrator-agent/conversations/{_digest(conversation)}.json"
        ]
        assert [path.name for path in tmp_path.iterdir()] == ["data"]  # nothing escaped the root
        thread = await _persistence(root, conversation).load_thread()
        assert thread is not None and (thread.thread_id, thread.state.owner) == (conversation, "alice")

    @pytest.mark.asyncio
    async def test_two_keys_do_not_share_a_file(self, tmp_path: Path) -> None:
        keys = ["a", "a/", "A", "a\x00", "a\ud800", "�", ""]

        for key in keys:
            await _saved(tmp_path, SearchState(owner=key.encode("unicode_escape").decode()), key)

        assert len(_files(tmp_path)) == len(keys)
        for key in keys:
            thread = await _persistence(tmp_path, key).load_thread()
            assert thread is not None and thread.state.owner == key.encode("unicode_escape").decode()


class TestPermissions:
    @pytest.mark.asyncio
    async def test_the_folders_and_files_are_private_to_the_runtime(self, tmp_path: Path) -> None:
        previous = os.umask(0)  # what a loose umask would allow: the modes are set, not inherited
        try:
            turn = _persistence(tmp_path)
            await turn.save_turn(SearchState(owner="alice"), None)
            staged = next(_folder(tmp_path).iterdir())
            staged_mode = staged.stat().st_mode & 0o777
            await turn.commit()
        finally:
            os.umask(previous)

        modes = {
            "orchestrator-agent": (tmp_path / "orchestrator-agent").stat().st_mode & 0o777,
            "conversations": _folder(tmp_path).stat().st_mode & 0o777,
            "staged": staged_mode,
            "committed": _file(tmp_path).stat().st_mode & 0o777,
        }
        assert modes == {"orchestrator-agent": 0o700, "conversations": 0o700, "staged": 0o600, "committed": 0o600}


class TestBackend:
    @pytest.mark.asyncio
    async def test_the_file_backend_opens_a_persistence_for_the_conversation_and_records_no_run(
        self, tmp_path: Path
    ) -> None:
        backend = FileStateBackend(tmp_path)

        persistence = backend.open(CONVERSATION, uuid4())
        await persistence.save_turn(SearchState(owner="alice"), None)
        await persistence.commit()

        assert backend.run_session is None
        assert _file(tmp_path).exists()

    def test_the_postgres_backend_opens_a_persistence_on_the_database_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        database = MagicMock()
        monkeypatch.setattr("orchestrator.core.db.db", database)
        run_id = uuid4()
        backend = PostgresStateBackend()

        persistence = backend.open(CONVERSATION, run_id)

        assert isinstance(persistence, PostgresStatePersistence)
        assert (persistence.thread_id, persistence.run_id, persistence.session) == (
            CONVERSATION,
            run_id,
            database.session,
        )
        assert backend.run_session is database.session

    @pytest.mark.parametrize("action", ["commit", "rollback"])
    @pytest.mark.asyncio
    async def test_the_postgres_persistence_commits_and_rolls_back_its_session(self, action: str) -> None:
        session = MagicMock()
        persistence = PostgresStatePersistence("t", uuid4(), session)

        await getattr(persistence, action)()

        getattr(session, action).assert_called_once_with()
        assert {name for name in ("commit", "rollback") if getattr(session, name).called} == {action}


def _persistence_conforms(
    postgres: PostgresStatePersistence, file: FileStatePersistence, a: PostgresStateBackend, b: FileStateBackend
) -> list[StatePersistence | StateBackend]:
    """Checked by mypy, never called: both implementations satisfy the interfaces they are used through."""
    persistence_pg: StatePersistence = postgres
    persistence_file: StatePersistence = file
    backend_pg: StateBackend = a
    backend_file: StateBackend = b
    return [persistence_pg, persistence_file, backend_pg, backend_file]
