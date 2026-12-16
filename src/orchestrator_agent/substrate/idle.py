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

"""Report a substrate runtime that woke and got no work, so the control plane may suspend it.

Ported from kagent's ``kagent.core.a2a._idle``. Each wakeup (a readiness probe) arms one idle timer; admitted work
pauses it, and when the last work ends without settling a turn, a new countdown starts. A settled turn is left to the
control plane, which suspends a session after its turn settles. When a countdown runs out, the monitor reports idle
until the report is accepted, retrying busy and transient refusals with a jittered back-off for as long as it takes,
and stopping on a refusal that is final.

Every wakeup, admission and settled boundary bumps a generation, so a timer or report loop of an earlier state stops
instead of reporting stale idleness.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

import grpc
import structlog

__all__ = ["IdleActivity", "IdleMonitor", "jittered", "next_backoff"]

logger = structlog.get_logger(__name__)

INITIAL_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 30.0
# Busy and transient refusals, including a control plane that failed mid-query. The retries must outlast an orphaned
# dispatch lease or a controller rollout, so they have no total budget.
RETRY_CODES = frozenset(
    {
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.DEADLINE_EXCEEDED,
        grpc.StatusCode.ABORTED,
        grpc.StatusCode.FAILED_PRECONDITION,
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        grpc.StatusCode.CANCELLED,
        grpc.StatusCode.INTERNAL,
        grpc.StatusCode.UNKNOWN,
        # An older controller may still serve during a rolling upgrade.
        grpc.StatusCode.UNIMPLEMENTED,
    }
)
# The session is gone, or no longer this runtime's: expected, and final. Any other code is final too, but unexpected.
TERMINAL_CODES = frozenset({grpc.StatusCode.NOT_FOUND, grpc.StatusCode.PERMISSION_DENIED})

_Sleep = Callable[[float], Awaitable[object]]


def jittered(backoff: float, sample: float) -> float:
    """Spread ``backoff`` over its upper half, for a ``sample`` in [0, 1)."""
    return backoff * (0.5 + 0.5 * sample)


def next_backoff(backoff: float) -> float:
    return min(backoff * 2, MAX_BACKOFF_SECONDS)


class IdleActivity:
    """One admitted request; call it once, when the request ends (later calls do nothing)."""

    def __init__(self, monitor: IdleMonitor, admission: int) -> None:
        self._monitor = monitor
        self._admission = admission
        self._ended = False

    def __call__(self) -> None:
        if self._ended:
            return
        self._ended = True
        self._monitor._end(self._admission)

    def settled(self) -> None:
        """Record that this request's turn was settled (``SettleTask`` succeeded).

        Ignored while a request admitted later still runs: that request decides whether the runtime is idle.
        """
        self._monitor._settle(self._admission)


class IdleMonitor:
    """Arm one idle timer per wakeup, pause it while admitted work runs, and report idle when it runs out.

    A ``timeout`` of ``None`` (or ≤ 0) disables the timer only: admitted work is still counted, so a draining runtime
    can wait for it, and :meth:`report_now` still reports. ``session_id`` reads the runtime's session identity, which
    a snapshot restored into another session changes, so it is read again on every wakeup and before every report.
    ``sleep`` and ``jitter`` are the countdown's and the back-off's clock and randomness, replaceable in tests.
    """

    def __init__(
        self,
        timeout: float | None,
        session_id: Callable[[], Awaitable[str]],
        report: Callable[[str], Awaitable[object]],
        *,
        sleep: _Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        # 0 disables the countdown.
        self._timeout = timeout if timeout is not None and timeout > 0 else 0.0
        self._session_id = session_id
        self._report = report
        self._sleep = sleep
        self._jitter = jitter
        self._generation = 0
        self._active = 0
        self._settled = False
        # Numbers each admitted request; _running holds the numbers of those not yet ended.
        self._admissions = 0
        self._running: set[int] = set()
        self._timer: asyncio.Task[None] | None = None
        self._inactive = asyncio.Event()
        self._inactive.set()

    @property
    def enabled(self) -> bool:
        return self._timeout > 0

    async def on_ready(self) -> None:
        """Start a fresh countdown for a wakeup; a probe never fails because of it."""
        if not self.enabled:
            return
        session_id = await self._current_session_id()
        if session_id is None or self._active:
            return
        self._arm(session_id)

    def begin(self) -> IdleActivity:
        """Pause idle reporting for admitted work; call the result once the work ends."""
        self._active += 1
        self._inactive.clear()
        self._admissions += 1
        self._running.add(self._admissions)
        self._settled = False
        self._disarm()
        return IdleActivity(self, self._admissions)

    async def wait_inactive(self) -> None:
        """Wait until no admitted work is in progress."""
        await self._inactive.wait()

    async def report_now(self) -> bool:
        """Stop any countdown and report idle until the report is accepted or refused for good, even when disabled.

        Returns whether it was accepted, so the control plane will suspend this runtime: not when there is no session
        identity, the session is gone, or the report failed for good.
        """
        self._disarm()
        session_id = await self._current_session_id()
        if session_id is None:
            return False
        return await self._report_until_done(session_id, lambda: True)

    async def aclose(self) -> None:
        """Stop the countdown or report in progress, and wait for it to end."""
        timer = self._timer
        self._disarm()
        if timer is not None:
            await asyncio.gather(timer, return_exceptions=True)

    def _end(self, admission: int) -> None:
        self._running.discard(admission)
        self._active -= 1
        if self._active:
            return
        self._inactive.set()
        if self.enabled and not self._settled:
            self._arm()

    def _settle(self, admission: int) -> None:
        """Leave a settled boundary to the control plane's suspension after a turn."""
        if any(running > admission for running in self._running):
            return
        self._settled = True
        if not self._active:
            # A non-blocking send can settle after its execution ended, which armed a countdown.
            self._disarm()

    def _arm(self, session_id: str | None = None) -> None:
        """Start a new countdown for ``session_id``, read when the countdown starts if not given."""
        self._disarm()
        self._timer = asyncio.create_task(self._expire(self._generation, session_id))

    def _disarm(self) -> None:
        self._generation += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _idle(self, generation: int) -> bool:
        return generation == self._generation and not self._active

    async def _current_session_id(self) -> str | None:
        try:
            return await self._session_id()
        except Exception:
            # No session identity: a local run, or a template being prepared. Nothing to report.
            return None

    async def _expire(self, generation: int, session_id: str | None) -> None:
        if session_id is None and (session_id := await self._current_session_id()) is None:
            return
        await self._sleep(self._timeout)
        await self._report_until_done(session_id, lambda: self._idle(generation))

    async def _report_until_done(self, session_id: str, current: Callable[[], bool]) -> bool:
        """Report idle while ``current()`` holds; return whether the report was accepted."""
        backoff = INITIAL_BACKOFF_SECONDS
        while current():
            # A restored snapshot can run an old timer before its first probe: never report a session this runtime
            # no longer belongs to.
            if await self._current_session_id() != session_id or not current():
                return False
            if (accepted := await self._report_once(session_id)) is not None:
                return accepted
            await self._sleep(jittered(backoff, self._jitter()))
            backoff = next_backoff(backoff)
        return False

    async def _report_once(self, session_id: str) -> bool | None:
        """Report idle once: ``True`` when accepted, ``False`` when refused for good, ``None`` to retry."""
        try:
            await self._report(session_id)
        except grpc.aio.AioRpcError as error:
            code = error.code()
            if code in RETRY_CODES:
                logger.debug("idle report deferred", code=code.name, details=error.details())
                return None
            # A session that is gone is expected; any other code stops reporting without suspending this runtime.
            log = logger.info if code in TERMINAL_CODES else logger.error
            log("idle report stopped", code=code.name, details=error.details())
            return False
        except Exception:
            logger.exception("idle report failed")
            return False
        logger.info("reported idle", session_id=session_id)
        return True
