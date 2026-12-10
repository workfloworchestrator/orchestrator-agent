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

"""The lifecycle timeouts kagent's controller passes a substrate runtime as environment variables.

Ported from kagent's ``kagent.core._runtime_env``. The controller passes these as Go duration strings (``"300s"``,
``"1m30s"``) rather than as typed runtime config fields, so that runtime images that predate them keep working; the
names and the default mirror ``go/core/pkg/env/runtime.go``.
"""

from __future__ import annotations

import os
import re

import structlog

__all__ = [
    "DEFAULT_DRAIN_TIMEOUT_SECONDS",
    "DRAIN_TIMEOUT_ENV",
    "IDLE_TIMEOUT_ENV",
    "drain_timeout_seconds",
    "idle_timeout_seconds",
]

logger = structlog.get_logger(__name__)

IDLE_TIMEOUT_ENV = "KAGENT_IDLE_TIMEOUT"
DRAIN_TIMEOUT_ENV = "KAGENT_DRAIN_TIMEOUT"
# Mirrors DefaultRuntimeDrainTimeout, which stays below the substrate worker's own drain budget.
DEFAULT_DRAIN_TIMEOUT_SECONDS = 1200.0

_DURATION_UNITS = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}
_DURATION_PART = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|us|µs|ms|s|m|h)")


def _parse_go_duration(value: str) -> float | None:
    """The seconds of a Go duration such as ``"300s"`` or ``"1m30s"``; ``None`` for anything else."""
    if not value or _DURATION_PART.sub("", value):
        return None
    return sum(float(number) * _DURATION_UNITS[unit] for number, unit in _DURATION_PART.findall(value))


def idle_timeout_seconds() -> float | None:
    """How long a woken runtime waits for work before it reports idle; ``None`` (unset, invalid, ≤ 0) disables it."""
    value = os.environ.get(IDLE_TIMEOUT_ENV, "").strip()
    if not value:
        return None
    seconds = _parse_go_duration(value)
    if seconds is None:
        logger.warning(
            "ignoring an invalid idle timeout; idle reporting is disabled", env=IDLE_TIMEOUT_ENV, value=value
        )
        return None
    return seconds if seconds > 0 else None


def drain_timeout_seconds() -> float:
    """How long a drain lets running work finish before aborting it; the default when unset, invalid or ≤ 0."""
    value = os.environ.get(DRAIN_TIMEOUT_ENV, "").strip()
    if not value:
        return DEFAULT_DRAIN_TIMEOUT_SECONDS
    seconds = _parse_go_duration(value)
    if seconds is None or seconds <= 0:
        logger.warning(
            "ignoring an invalid drain timeout",
            env=DRAIN_TIMEOUT_ENV,
            value=value,
            default=DEFAULT_DRAIN_TIMEOUT_SECONDS,
        )
        return DEFAULT_DRAIN_TIMEOUT_SECONDS
    return seconds
