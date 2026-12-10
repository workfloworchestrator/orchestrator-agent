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

"""Turns of one conversation that run at once: a planner fanning out several requests over one conversation.

They no longer queue behind each other; each saves what it added on top of whatever the others saved first.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator_agent.adapters.a2a import WFOAgentExecutor
from orchestrator_agent.persistence import PostgresStatePersistence, StoredThread, merge_turn
from orchestrator_agent.state import FormFillSession, FormPhase, SearchState
from orchestrator_agent.turn import ConversationLocks


def _prompt(text: str) -> dict[str, Any]:
    return {"kind": "request", "parts": [{"part_kind": "user-prompt", "content": text}]}


def _answer(text: str) -> dict[str, Any]:
    return {"kind": "response", "parts": [{"part_kind": "text", "content": text}]}


def _exchange(question: str) -> list[dict[str, Any]]:
    """One turn's messages: its prompt, a tool round and the answer, as the history stores them."""
    return [
        _prompt(question),
        {"kind": "response", "parts": [{"part_kind": "tool-call", "tool_name": "aggregate"}]},
        {"kind": "request", "parts": [{"part_kind": "tool-return", "tool_name": "aggregate"}]},
        _answer(f"answer to {question}"),
    ]


EARLIER = _exchange("earlier")


class TestLocks:
    @pytest.mark.parametrize(
        ("exclusive", "overlap"),
        [pytest.param(True, False, id="exclusive-one-at-a-time"), pytest.param(False, True, id="others-run-at-once")],
    )
    @pytest.mark.asyncio
    async def test_turns_overlap_only_when_not_exclusive(self, exclusive: bool, overlap: bool):
        locks, running, most = ConversationLocks(), 0, 0

        async def turn(request: str) -> None:
            nonlocal running, most
            async with locks.turn("chat", request=request, exclusive=exclusive):
                running += 1
                most = max(most, running)
                await asyncio.sleep(0.01)
                running -= 1

        await asyncio.gather(*(turn(f"request {i}") for i in range(4)))

        assert (most > 1) is overlap
        assert not locks

    @pytest.mark.asyncio
    async def test_a_retry_still_supersedes_a_turn_that_runs_alongside_others(self):
        locks, release = ConversationLocks(), asyncio.Event()

        async def turn(request: str, **kwargs: Any) -> str:
            async with locks.turn("chat", request=request, exclusive=False, **kwargs):
                await release.wait()
                return request

        other = asyncio.create_task(turn("fetch Y"))
        first = asyncio.create_task(turn("aggregate X"))
        await asyncio.sleep(0)
        retry = asyncio.create_task(turn("aggregate X", supersede=True))
        await asyncio.sleep(0.01)
        release.set()
        results = await asyncio.gather(other, first, retry, return_exceptions=True)

        assert first.cancelled()
        assert [results[0], results[2]] == ["fetch Y", "aggregate X"]
        assert not locks


class TestGate:
    """Shared turns run together; an exclusive one runs alone and goes before shared turns that come after it."""

    @staticmethod
    async def _hold(locks: ConversationLocks, mode: str, log: list[str], name: str, gate: asyncio.Event) -> None:
        async with locks.shared("chat") if mode == "shared" else locks.exclusive("chat"):
            log.append(f"{name} in")
            await gate.wait()
            log.append(f"{name} out")

    @pytest.mark.parametrize(
        ("first", "second", "together"),
        [
            pytest.param("shared", "shared", True, id="shared-with-shared"),
            pytest.param("shared", "exclusive", False, id="exclusive-waits-for-shared"),
            pytest.param("exclusive", "shared", False, id="shared-waits-for-exclusive"),
            pytest.param("exclusive", "exclusive", False, id="exclusive-alone"),
        ],
    )
    @pytest.mark.asyncio
    async def test_who_runs_together(self, first: str, second: str, together: bool):
        locks, log, gate = ConversationLocks(), list[str](), asyncio.Event()
        tasks = [
            asyncio.create_task(self._hold(locks, mode, log, name, gate))
            for mode, name in ((first, "1"), (second, "2"))
        ]
        await asyncio.sleep(0.01)
        assert ("2 in" in log) is together
        gate.set()
        await asyncio.gather(*tasks)
        assert log[-1] == "2 out"

    @pytest.mark.asyncio
    async def test_a_waiting_exclusive_turn_goes_before_later_shared_ones_and_a_cancelled_one_lets_them_in(self):
        locks, log, gate = ConversationLocks(), list[str](), asyncio.Event()
        running = asyncio.create_task(self._hold(locks, "shared", log, "running", gate))
        await asyncio.sleep(0)
        waiting = asyncio.create_task(self._hold(locks, "exclusive", log, "form", gate))
        await asyncio.sleep(0)
        later = asyncio.create_task(self._hold(locks, "shared", log, "later", gate))
        await asyncio.sleep(0.01)
        assert log == ["running in"]  # the later shared turn waits behind the waiting exclusive one

        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await asyncio.sleep(0.01)
        assert "later in" in log  # the exclusive one gave up: the shared ones go on
        gate.set()
        await asyncio.gather(running, later)


class TestHoldChoosesHowTheTurnRuns:
    """The A2A executor runs a turn alongside the others unless it continues a form (or carries a form response)."""

    @pytest.mark.parametrize(
        ("form_open", "asks", "together"),
        [
            pytest.param(False, True, True, id="questions-run-together"),
            pytest.param(True, True, False, id="a-question-while-a-form-is-open-runs-alone"),
            pytest.param(False, False, False, id="a-form-response-runs-alone"),
        ],
    )
    @pytest.mark.asyncio
    async def test_turns_overlap_only_when_none_continues_a_form(self, form_open: bool, asks: bool, together: bool):
        state = SearchState(
            form_fill=FormFillSession(workflow_key="create_x", status=FormPhase.CONFIRMING) if form_open else None
        )
        persistence = MagicMock()
        persistence.load_thread = AsyncMock(return_value=_stored(state, 1))
        executor, running, most = WFOAgentExecutor(MagicMock()), 0, 0

        async def turn() -> None:
            nonlocal running, most
            async with executor._hold("chat", persistence, asks=asks) as base:
                assert base is not None and base.state.form_fill == state.form_fill
                running += 1
                most = max(most, running)
                await asyncio.sleep(0.01)
                running -= 1

        await asyncio.gather(turn(), turn(), turn())

        assert (most > 1) is together


class TestMergeTurn:
    def test_both_turns_keep_their_whole_exchange_in_save_order(self):
        base = SearchState(message_history=EARLIER)
        latest = SearchState(user_input="B", message_history=EARLIER + _exchange("B"))
        own = SearchState(user_input="A", message_history=EARLIER + _exchange("A"), turn_messages=_exchange("A"))

        merged = merge_turn(base, own, latest)

        assert merged.message_history == EARLIER + _exchange("B") + _exchange("A")
        assert merged.user_input == "A"

    @pytest.mark.parametrize(
        ("own_query_id", "expected"),
        [
            pytest.param("own", "own", id="a-query-the-turn-ran-wins"),
            pytest.param("base", "latest", id="an-untouched-field-keeps-the-latest-value"),
        ],
    )
    def test_other_fields_come_from_the_turn_only_where_it_changed_them(self, own_query_id: str, expected: str):
        ids = {name: uuid.uuid5(uuid.NAMESPACE_URL, name) for name in ("base", "latest", "own")}
        base = SearchState(query_id=ids["base"])
        latest = SearchState(query_id=ids["latest"], owner="someone")
        own = SearchState(query_id=ids[own_query_id], user_input="A", turn_messages=_exchange("A"))

        merged = merge_turn(base, own, latest)

        assert merged.query_id == ids[expected]
        assert merged.owner == "someone"

    def test_a_first_turn_of_a_new_thread_merges_into_one_that_saved_meanwhile(self):
        latest = SearchState(message_history=_exchange("B"))
        own = SearchState(user_input="A", message_history=_exchange("A"), turn_messages=_exchange("A"))

        assert merge_turn(None, own, latest).message_history == _exchange("B") + _exchange("A")

    def test_a_turn_whose_history_was_trimmed_still_adds_its_own_exchange_whole(self):
        """The window cut the history (and the turn's own prompt): the run's own messages are what is merged."""
        latest = SearchState(message_history=EARLIER + _exchange("B"))
        own = SearchState(user_input="A", message_history=_exchange("A")[2:], turn_messages=_exchange("A"))

        assert merge_turn(SearchState(message_history=EARLIER), own, latest).message_history == (
            EARLIER + _exchange("B") + _exchange("A")
        )


def _stored(state: SearchState, minute: int) -> StoredThread:
    return StoredThread("chat", "a2a", datetime(2026, 12, 10, 10, minute, tzinfo=UTC), state)


class TestSaveTurn:
    @pytest.mark.parametrize(
        ("base", "latest", "expected_history"),
        [
            pytest.param(None, None, _exchange("A"), id="new-thread"),
            pytest.param(
                _stored(SearchState(message_history=EARLIER), 1),
                _stored(SearchState(message_history=EARLIER), 1),
                EARLIER + _exchange("A"),
                id="nobody-saved-in-between",
            ),
            pytest.param(
                _stored(SearchState(message_history=EARLIER), 1),
                _stored(SearchState(message_history=EARLIER + _exchange("B")), 2),
                EARLIER + _exchange("B") + _exchange("A"),
                id="another-turn-saved-in-between",
            ),
            pytest.param(
                None,
                _stored(SearchState(message_history=_exchange("B")), 2),
                _exchange("B") + _exchange("A"),
                id="two-first-turns-of-a-new-thread",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_save_locks_the_thread_and_merges_what_saved_since(
        self, base: StoredThread | None, latest: StoredThread | None, expected_history: list[dict[str, Any]]
    ):
        session = MagicMock()
        persistence = PostgresStatePersistence(thread_id="chat", run_id=uuid.uuid4(), session=session)
        persistence.load_thread = AsyncMock(return_value=latest)  # type: ignore[method-assign]
        persistence.snapshot = AsyncMock()  # type: ignore[method-assign]
        persistence._saved_at = MagicMock(return_value=latest.updated_at if latest else None)  # type: ignore[method-assign]
        start = base.state.message_history if base else []
        own = SearchState(user_input="A", message_history=start + _exchange("A"), turn_messages=_exchange("A"))

        saved = await persistence.save_turn(own, base)

        statement, params = session.execute.call_args_list[0].args
        assert "pg_try_advisory_xact_lock" in str(statement) and params == {"thread": "chat"}
        persistence.snapshot.assert_awaited_once_with(saved)
        assert saved.message_history == expected_history
        moved_on = latest is not None and (base is None or latest.updated_at != base.updated_at)
        assert persistence.load_thread.await_count == int(moved_on)  # the whole state is read only to merge

    @pytest.mark.asyncio
    async def test_a_lock_held_on_another_pod_is_waited_out_without_blocking_the_loop(self, monkeypatch):
        monkeypatch.setattr("orchestrator_agent.persistence.SAVE_LOCK_POLL_SECONDS", 0.01)
        session = MagicMock()
        session.execute.return_value.scalar.side_effect = [False, False, True]  # the other pod commits
        persistence = PostgresStatePersistence(thread_id="chat", run_id=uuid.uuid4(), session=session)
        persistence.load_thread = AsyncMock(return_value=None)
        persistence.snapshot = AsyncMock()
        persistence._saved_at = MagicMock(return_value=None)
        ticks = 0

        async def ticker() -> None:  # runs only while the save is waiting, not blocking
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.005)

        other = asyncio.create_task(ticker())
        await persistence.save_turn(SearchState(user_input="A"), None)
        other.cancel()

        assert session.execute.call_count == 3
        assert ticks > 1

    @pytest.mark.asyncio
    async def test_saves_of_one_thread_in_one_process_take_turns_before_the_database(self):
        inside, most = 0, 0

        async def snapshot(state: SearchState) -> None:
            nonlocal inside, most
            inside += 1
            most = max(most, inside)
            await asyncio.sleep(0.01)
            inside -= 1

        def persistence() -> PostgresStatePersistence:
            made = PostgresStatePersistence(thread_id="chat", run_id=uuid.uuid4(), session=MagicMock())
            made.load_thread = AsyncMock(return_value=None)  # type: ignore[method-assign]
            made.snapshot = AsyncMock(side_effect=snapshot)  # type: ignore[method-assign]
            made._saved_at = MagicMock(return_value=None)  # type: ignore[method-assign]
            return made

        await asyncio.gather(*(persistence().save_turn(SearchState(user_input=q), None) for q in "ABC"))

        assert most == 1
