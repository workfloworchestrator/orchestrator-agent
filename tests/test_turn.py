"""What the form-carrying adapters share: one turn at a time per conversation."""

from __future__ import annotations

import asyncio
import csv
import os
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart, ToolReturnPart
from structlog.testing import capture_logs

from orchestrator_agent.artifacts import QueryArtifact, RenderedBlock
from orchestrator_agent.rendering.tables import aggregate_to_markdown
from orchestrator_agent.scratch import SavedFile, file_line
from orchestrator_agent.turn import (
    ConversationLocks,
    RunIncompleteError,
    _run_model,
    _ToolRounds,
    request_key,
    run_turn,
)
from tests.conftest import make_artifact_event, make_non_artifact_event, make_text_result_event, mock_event_stream


class TestConversationLocks:
    @pytest.mark.asyncio
    async def test_turns_of_one_conversation_run_one_at_a_time(self):
        locks, running, overlapped = ConversationLocks(), 0, False

        async def turn(conversation: str) -> None:
            nonlocal running, overlapped
            async with locks.turn(conversation):
                running += 1
                overlapped = overlapped or running > 1
                await asyncio.sleep(0)
                running -= 1

        await asyncio.gather(*(turn("chat-1") for _ in range(5)))
        assert not overlapped
        assert not locks  # nothing is kept once no turn runs or waits

    @pytest.mark.asyncio
    async def test_other_conversations_are_not_held_up(self):
        locks = ConversationLocks()
        async with locks.turn("chat-1"):
            assert len(locks) == 1
            await asyncio.wait_for(self._one_turn(locks, "chat-2"), timeout=1)
            assert len(locks) == 1  # chat-2's turn is over, chat-1's still runs
        assert not locks

    @staticmethod
    async def _one_turn(locks: ConversationLocks, conversation: str) -> None:
        async with locks.turn(conversation):
            pass

    @pytest.mark.asyncio
    async def test_a_failing_turn_releases_its_conversation(self):
        locks = ConversationLocks()
        with pytest.raises(RuntimeError):
            async with locks.turn("chat-1"):
                raise RuntimeError("the run failed")
        assert not locks


class TestSupersede:
    """A turn that supersedes takes the place of the turns of its conversation that run or wait."""

    @staticmethod
    async def _run(locks: ConversationLocks, conversation: str, log: list[str], name: str, **kwargs: Any) -> None:
        try:
            async with locks.turn(conversation, **kwargs):
                log.append(f"{name} started")
                await asyncio.sleep(10)
                log.append(f"{name} finished")
        except asyncio.CancelledError:
            log.append(f"{name} cancelled")
            raise

    @pytest.mark.parametrize("older", [1, 2, 3])
    @pytest.mark.asyncio
    async def test_the_newest_turn_cancels_the_older_ones_instead_of_queueing_behind_them(self, older: int):
        locks, log = ConversationLocks(), list[str]()
        tasks = [asyncio.create_task(self._run(locks, "chat", log, f"old{i}")) for i in range(older)]
        await asyncio.sleep(0)  # the first holds the lock, the others wait for it

        with capture_logs() as logs:
            newest = asyncio.create_task(self._run(locks, "chat", log, "new", supersede=True))
            await asyncio.wait_for(asyncio.wait(tasks, return_when=asyncio.ALL_COMPLETED), timeout=1)
            await asyncio.sleep(0)
            assert "new started" in log  # it starts as soon as the older ones are gone: nobody waited 10 s
        assert all(task.cancelled() for task in tasks)
        assert [e for e in logs if e["log_level"] == "warning"][0]["cancelled"] == older
        newest.cancel()
        await asyncio.gather(newest, return_exceptions=True)
        assert not locks

    @pytest.mark.parametrize(
        ("older_text", "newer_text", "superseded"),
        [
            pytest.param("aggregate X", "aggregate X", True, id="identical-request-supersedes"),
            pytest.param("aggregate  X\n", " aggregate\tX", True, id="whitespace-normalised-identical-supersedes"),
            pytest.param("aggregate X", "fetch subscription Y", False, id="different-request-queues"),
        ],
    )
    @pytest.mark.asyncio
    async def test_only_a_retry_of_the_same_request_supersedes(
        self, older_text: str, newer_text: str, superseded: bool
    ):
        locks, log, release = ConversationLocks(), list[str](), asyncio.Event()

        async def run(name: str, text: str, **kwargs: bool) -> None:
            try:
                async with locks.turn("chat", request=request_key(text), **kwargs):
                    log.append(f"{name} started")
                    await release.wait()
                    log.append(f"{name} finished")
            except asyncio.CancelledError:
                log.append(f"{name} cancelled")
                raise

        older = asyncio.create_task(run("older", older_text))
        await asyncio.sleep(0)
        with capture_logs() as logs:
            newer = asyncio.create_task(run("newer", newer_text, supersede=True))
            await asyncio.sleep(0.01)
        decisions = [e["decision"] for e in logs if "decision" in e]
        assert decisions == (["superseded"] if superseded else ["kept"])
        assert all("reason" in e for e in logs if "decision" in e)

        release.set()
        results = await asyncio.gather(older, newer, return_exceptions=True)
        if superseded:
            assert older.cancelled() and log == ["older started", "older cancelled", "newer started", "newer finished"]
        else:  # both complete, one after the other
            assert not any(results)
            assert log == ["older started", "older finished", "newer started", "newer finished"]
        assert not locks

    @pytest.mark.asyncio
    async def test_a_retry_supersedes_only_its_own_request_among_several_in_flight(self):
        locks, log = ConversationLocks(), list[str]()
        other = asyncio.create_task(self._run(locks, "chat", log, "other", request="fetch Y"))
        await asyncio.sleep(0)
        first = asyncio.create_task(self._run(locks, "chat", log, "first", request="aggregate X"))
        await asyncio.sleep(0)
        retry = asyncio.create_task(self._run(locks, "chat", log, "retry", supersede=True, request="aggregate X"))
        await asyncio.sleep(0.01)
        assert first.cancelled() and not other.done() and not retry.done()
        for task in (other, retry):
            task.cancel()
        await asyncio.gather(other, first, retry, return_exceptions=True)
        assert not locks

    @pytest.mark.parametrize(
        ("text", "key"),
        [("a  b\n c", "a b c"), ("  ", ""), (None, ""), ("a b", "a b")],
    )
    def test_request_key_normalises_whitespace(self, text: str | None, key: str):
        assert request_key(text) == key

    @pytest.mark.asyncio
    async def test_other_conversations_are_left_running(self):
        locks, log = ConversationLocks(), list[str]()
        other = asyncio.create_task(self._run(locks, "chat-2", log, "other"))
        await asyncio.sleep(0)
        newest = asyncio.create_task(self._run(locks, "chat-1", log, "new", supersede=True))
        await asyncio.sleep(0)
        assert not other.done() and log == ["other started", "new started"]
        for task in (other, newest):
            task.cancel()
        await asyncio.gather(other, newest, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_without_supersede_a_new_turn_still_queues(self):
        locks, log = ConversationLocks(), list[str]()
        first = asyncio.create_task(self._run(locks, "chat", log, "first"))
        await asyncio.sleep(0)
        second = asyncio.create_task(self._run(locks, "chat", log, "second"))
        await asyncio.sleep(0)
        assert not first.done() and log == ["first started"]
        for task in (first, second):
            task.cancel()
        await asyncio.gather(first, second, return_exceptions=True)


def _block_event(text: str, *, total_results: int = 3) -> FunctionToolResultEvent:
    """A query result carrying a rendered table, as the aggregate and search tools return it."""
    artifact = QueryArtifact(
        description="aggregate",
        query_id="q",
        total_results=total_results,
        rendered_block=RenderedBlock(type="markdown", content=text),
    )
    return make_artifact_event("aggregate", artifact)


def _round_events(*results: str | None) -> list[Any]:
    """One tool round: a call per result, then the results; ``None`` is a scalar result without a block.

    A string is a rendered block; ``"~text"`` is a block of a query that found nothing.
    """
    calls = [FunctionToolCallEvent(part=ToolCallPart(tool_name="aggregate", args={})) for _ in results]
    outcomes = [
        make_non_artifact_event("count", content="42")
        if text is None
        else _block_event(text.removeprefix("~"), total_results=0 if text.startswith("~") else 3)
        for text in results
    ]
    return [*calls, *outcomes]


def _agent_streaming(*events: Any) -> MagicMock:
    agent = MagicMock()

    @asynccontextmanager
    async def _run(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        yield mock_event_stream(*events, make_text_result_event("The answer."))

    agent.run_stream_events = MagicMock(side_effect=_run)
    return agent


class TestRunModelBlocks:
    """Only the last round that produced a block is appended; ``on_artifact`` still sees every artifact."""

    @pytest.mark.parametrize(
        ("rounds", "appended"),
        [
            pytest.param([["probe"], ["final"]], ["final"], id="probe-round-then-final-round"),
            pytest.param(
                [["probe"], ["final-1", "final-2"]], ["final-1", "final-2"], id="final-round-keeps-all-its-blocks"
            ),
            pytest.param([["probe-1", "probe-2"], ["final"]], ["final"], id="parallel-probes-dropped"),
            pytest.param([["probe"], [None]], ["probe"], id="final-scalar-round-keeps-previous-blocks"),
            pytest.param([["probe"], ["final"], [None]], ["final"], id="trailing-scalar-round-keeps-last-block-round"),
            pytest.param([["~empty"], ["final"]], ["final"], id="empty-result-skipped"),
            pytest.param([["probe"], ["~empty"]], ["probe"], id="empty-final-round-keeps-previous-blocks"),
            pytest.param([["~empty"]], [], id="only-empty-result-appends-nothing"),
            pytest.param([["final", "final"]], ["final"], id="same-block-twice-appended-once"),
            pytest.param([["a", "b", "a"]], ["a", "b"], id="duplicates-dropped-order-kept"),
            pytest.param([[None]], [], id="no-block-appends-nothing"),
            pytest.param([], [], id="no-tool-calls"),
        ],
    )
    @pytest.mark.asyncio
    async def test_appends_the_blocks_of_the_last_round_that_has_one(
        self, rounds: list[list[str | None]], appended: list[str]
    ) -> None:
        events = [event for results in rounds for event in _round_events(*results)]

        output = await _run_model(_agent_streaming(*events), "q", MagicMock(), None, None)

        assert output == "\n\n".join(["The answer.", *appended])

    @pytest.mark.parametrize(
        "rounds",
        [
            pytest.param([["probe"], ["final"]], id="probe-and-final"),
            pytest.param([["~empty"], ["a", "a"], [None]], id="empty-duplicate-and-scalar"),
        ],
    )
    @pytest.mark.asyncio
    async def test_on_artifact_fires_for_every_artifact(self, rounds: list[list[str | None]]) -> None:
        events = [event for results in rounds for event in _round_events(*results)]
        seen: list[str] = []

        async def on_artifact(part: ToolReturnPart) -> None:
            seen.append(part.tool_name)

        await _run_model(_agent_streaming(*events), "q", MagicMock(), None, on_artifact)

        expected = sum(text is not None for results in rounds for text in results)
        assert seen == ["aggregate"] * expected


def _agent_ending(*events: Any, then: BaseException | None = None, hang: bool = False) -> MagicMock:
    """An agent whose stream yields ``events`` and then fails with ``then``, or hangs (a model step that never ends)."""
    agent = MagicMock()

    async def _stream() -> AsyncIterator[Any]:
        for event in events:
            yield event
        if then is not None:
            raise then
        if hang:
            await asyncio.sleep(3600)

    @asynccontextmanager
    async def _run(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        yield _stream()

    agent.run_stream_events = MagicMock(side_effect=_run)
    return agent


_EMPTY_OUTPUT = UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation")


class TestRunModelEndsEarly:
    """A run that ends without the model's answer returns what it gathered, marked incomplete; or raises."""

    @pytest.mark.parametrize(
        ("ending", "reason"),
        [
            pytest.param({"then": _EMPTY_OUTPUT}, "the model returned no usable answer", id="model-returns-nothing"),
            pytest.param({"hang": True}, "the time limit of 0.05 seconds was reached", id="time-limit"),
        ],
    )
    @pytest.mark.parametrize(
        ("rounds", "appended"),
        [
            pytest.param([["probe"], ["final"]], ["final"], id="blocks-of-the-last-round"),
            pytest.param([["only"]], ["only"], id="one-block"),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_gathered_results_follow_a_note_that_the_run_is_incomplete(
        self, ending: dict[str, Any], reason: str, rounds: list[list[str | None]], appended: list[str]
    ) -> None:
        events = [event for results in rounds for event in _round_events(*results)]
        agent = _agent_ending(*events, **ending)

        output = await _run_model(agent, "q", MagicMock(), None, None, deadline=0.05)

        note = f"Incomplete result: the run stopped because {reason}, so there is no summary."
        assert output.startswith(note)
        assert output.removeprefix(note).split("\n\n")[1:] == appended  # after the rest of the note: the blocks

    @pytest.mark.parametrize(
        ("ending", "reason"),
        [
            pytest.param({"then": _EMPTY_OUTPUT}, "the model returned no usable answer", id="model-returns-nothing"),
            pytest.param({"hang": True}, "the time limit of 0.05 seconds was reached", id="time-limit"),
        ],
    )
    @pytest.mark.parametrize(
        "rounds",
        [
            pytest.param([], id="no-tool-calls"),
            pytest.param([[None]], id="only-results-without-a-block"),
            pytest.param([["~empty"]], id="only-an-empty-query-result"),
        ],
    )
    @pytest.mark.asyncio
    async def test_without_results_to_show_the_run_is_incomplete(
        self, ending: dict[str, Any], reason: str, rounds: list[list[str | None]]
    ) -> None:
        events = [event for results in rounds for event in _round_events(*results)]

        with pytest.raises(RunIncompleteError) as raised:
            await _run_model(_agent_ending(*events, **ending), "q", MagicMock(), None, None, deadline=0.05)

        assert raised.value.reason == reason

    @pytest.mark.asyncio
    async def test_the_artifacts_of_an_interrupted_run_have_gone_out_already(self) -> None:
        seen: list[str] = []

        async def on_artifact(part: ToolReturnPart) -> None:
            seen.append(part.tool_name)

        agent = _agent_ending(*_round_events("table"), hang=True)
        await _run_model(agent, "q", MagicMock(), None, on_artifact, deadline=0.05)

        assert seen == ["aggregate"]

    @pytest.mark.parametrize("deadline", [None, 5.0])
    @pytest.mark.asyncio
    async def test_a_run_within_its_time_is_not_touched(self, deadline: float | None) -> None:
        output = await _run_model(
            _agent_streaming(*_round_events("table")), "q", MagicMock(), None, None, deadline=deadline
        )

        assert output == "The answer.\n\ntable"

    @pytest.mark.asyncio
    async def test_another_timeout_is_not_taken_for_the_time_limit(self) -> None:
        agent = _agent_ending(then=TimeoutError("the model endpoint timed out"))

        with pytest.raises(TimeoutError, match="model endpoint"):
            await _run_model(agent, "q", MagicMock(), None, None, deadline=60)

    @pytest.mark.asyncio
    async def test_any_other_failure_still_propagates(self) -> None:
        with pytest.raises(RuntimeError, match="boom"):
            await _run_model(_agent_ending(then=RuntimeError("boom")), "q", MagicMock(), None, None, deadline=60)


CONVERSATION = "2d2900fa-e77a-428c-a385-7f46cf16a457"


def _buckets(count: int, query_id: str) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "results": [{"group_values": {"customer": f"c{n}"}, "aggregations": {"count": n}} for n in range(count)],
    }


def _call() -> FunctionToolCallEvent:
    return FunctionToolCallEvent(part=ToolCallPart(tool_name="aggregate", args={}))


def _rows_event(payload: dict[str, Any], *, rendered: bool = True) -> FunctionToolResultEvent:
    """An aggregate result as the agent receives it: the payload is the content, the table is the block."""
    markdown = aggregate_to_markdown(payload)
    artifact = QueryArtifact(
        description="aggregate",
        query_id=payload["query_id"],
        total_results=len(payload["results"]),
        rendered_block=RenderedBlock(type="markdown", content=markdown) if rendered and markdown else None,
    )
    return make_artifact_event("aggregate", artifact, content=payload)


def _data_rows(table: str) -> list[str]:
    """The bucket rows of a table: the buckets are named c0, c1, ..."""
    return [line for line in table.splitlines() if re.match(r"\| c\d+ \|", line)]


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestRunModelScratch:
    """The final round is saved for the calling agent, and the reply says so; otherwise nothing changes."""

    @pytest.mark.asyncio
    async def test_final_round_is_saved_and_the_reply_names_it(self, tmp_path: Path) -> None:
        events = [_call(), _rows_event(_buckets(150, "q9"))]

        output = await _run_model(_agent_streaming(*events), "q", MagicMock(), None, None, scratch=tmp_path)

        assert len(_csv_rows(tmp_path / "q-q9.csv")) == 150
        assert output.endswith(file_line(tmp_path.name, "/data", SavedFile("q-q9.csv", 150, ("customer", "count"))))
        assert len(_data_rows(output)) == 20
        assert "| **Total** |" in output
        assert "… 150 rows in total; all rows are in /data/q-q9.csv" in output

    @pytest.mark.asyncio
    async def test_probe_rounds_are_not_saved(self, tmp_path: Path) -> None:
        events = [_call(), _rows_event(_buckets(3, "q1")), _call(), _rows_event(_buckets(4, "q2"))]

        await _run_model(_agent_streaming(*events), "q", MagicMock(), None, None, scratch=tmp_path)

        assert os.listdir(tmp_path) == ["q-q2.csv"]

    @pytest.mark.asyncio
    async def test_small_result_is_saved_and_keeps_its_whole_table(self, tmp_path: Path) -> None:
        payload = _buckets(3, "q1")

        output = await _run_model(
            _agent_streaming(_call(), _rows_event(payload)), "q", MagicMock(), None, None, scratch=tmp_path
        )

        saved = SavedFile("q-q1.csv", 3, ("customer", "count"))
        assert output == "\n\n".join(
            ["The answer.", aggregate_to_markdown(payload) or "", file_line(tmp_path.name, "/data", saved)]
        )

    @pytest.mark.asyncio
    async def test_a_saved_result_without_a_block_still_gets_its_file_line(self, tmp_path: Path) -> None:
        events = [_call(), _call(), _rows_event(_buckets(3, "qa")), _rows_event(_buckets(2, "qb"), rendered=False)]

        output = await _run_model(_agent_streaming(*events), "q", MagicMock(), None, None, scratch=tmp_path)

        assert sorted(os.listdir(tmp_path)) == ["q-qa.csv", "q-qb.csv"]
        assert output.endswith(file_line(tmp_path.name, "/data", SavedFile("q-qb.csv", 2, ("customer", "count"))))
        assert file_line(tmp_path.name, "/data", SavedFile("q-qa.csv", 3, ("customer", "count"))) in output

    @pytest.mark.asyncio
    async def test_a_result_over_the_file_limit_is_reported_and_keeps_its_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("orchestrator_agent.turn.agent_settings.SCRATCH_MAX_FILE_BYTES", 10)
        payload = _buckets(150, "q9")

        output = await _run_model(
            _agent_streaming(_call(), _rows_event(payload)), "q", MagicMock(), None, None, scratch=tmp_path
        )

        assert os.listdir(tmp_path) == []
        assert output == "\n\n".join(
            [
                "The answer.",
                aggregate_to_markdown(payload) or "",
                "Not saved for run_python: 150 rows exceed the scratch file limit",
            ]
        )

    @pytest.mark.asyncio
    async def test_no_scratch_is_unchanged(self) -> None:
        payload = _buckets(150, "q9")

        output = await _run_model(
            _agent_streaming(_call(), _rows_event(payload)), "q", MagicMock(), None, None, scratch=None
        )

        assert output == "\n\n".join(["The answer.", aggregate_to_markdown(payload) or ""])

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
    async def test_unwritable_scratch_leaves_the_answer_unchanged(self, tmp_path: Path) -> None:
        folder = tmp_path / CONVERSATION
        folder.mkdir()
        events = [_call(), _rows_event(_buckets(150, "q9"))]
        expected = await _run_model(_agent_streaming(*events), "q", MagicMock(), None, None, scratch=None)

        folder.chmod(0o500)
        try:
            with capture_logs() as logs:
                output = await _run_model(_agent_streaming(*events), "q", MagicMock(), None, None, scratch=folder)
        finally:
            folder.chmod(0o700)

        assert output == expected
        assert os.listdir(folder) == []
        (error,) = [log for log in logs if log["log_level"] == "error"]
        assert (error["conversation"], error["tool_name"]) == (CONVERSATION, "aggregate")
        assert error["error"]


def _label(part: ToolReturnPart) -> str:
    """The text of the block of a query result; the content of any other result."""
    match part:
        case ToolReturnPart(metadata=QueryArtifact(rendered_block=RenderedBlock(content=text))):
            return text
        case _:
            return str(part.content)


class TestToolRounds:
    @pytest.mark.parametrize(
        ("rounds", "expected"),
        [
            pytest.param([["probe"], ["final"]], ["final"], id="the-final-round-not-the-probe"),
            pytest.param([["probe"], [None]], ["probe"], id="a-later-round-without-a-block-is-skipped"),
            pytest.param([["a", None, "b"]], ["a", "42", "b"], id="results-without-a-block-stay-in-their-round"),
            pytest.param([[None]], [], id="no-block-no-results"),
        ],
    )
    def test_final_results_are_the_parts_of_the_round_that_final_blocks_takes(
        self, rounds: list[list[str | None]], expected: list[str]
    ) -> None:
        tool_rounds = _ToolRounds()
        for event in (event for results in rounds for event in _round_events(*results)):
            match event:
                case FunctionToolCallEvent():
                    tool_rounds.call()
                case FunctionToolResultEvent(part=part):
                    tool_rounds.result(part)

        assert [_label(part) for part in tool_rounds.final_results()] == expected


class TestRunTurnRecordsItsRun:
    """The run is recorded in the backend's session, when it has one."""

    @staticmethod
    async def _run(session: Any) -> str:
        _, output = await run_turn(
            _agent_streaming(),
            session,
            thread=CONVERSATION,
            run_id=uuid.uuid4(),
            agent_type="a2a",
            prior_state=None,
            user_input="q",
            hitl=False,
            form_input=None,
            auth_token=None,
        )
        return output

    @pytest.mark.asyncio
    async def test_run_turn_without_a_session_records_no_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        row = MagicMock()
        monkeypatch.setattr("orchestrator_agent.turn.AgentRunTable", row)

        assert await self._run(None) == "The answer."

        row.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_session_gets_the_run_row_and_a_commit(self) -> None:
        session = MagicMock()

        assert await self._run(session) == "The answer."

        (row,) = (call.args[0] for call in session.add.call_args_list)
        assert (row.thread_id, row.agent_type) == (CONVERSATION, "a2a")
        session.commit.assert_called_once_with()
