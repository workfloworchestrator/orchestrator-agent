# Copyright 2019-2025 SURF, GÉANT.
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

"""The hooks a run leaves for the task store around the settling of its final state, and the keys they share.

An executor puts a :data:`BeforeSettle` callable on ``ServerCallContext.state`` under :data:`BEFORE_SETTLE_KEY`. In
substrate mode the task store awaits it after the boundary ``UpdateTask`` succeeded and before ``SettleTask``, so work
that must not be ahead of the control plane's task (committing conversation state) happens only once that task is
durable. When the boundary cannot be settled (its save fails, before or in its RPC, or the ``BeforeSettle`` hook
raises), the store awaits the :data:`OnUnsettled` callable under :data:`ON_UNSETTLED_KEY` instead, once, so the run's
staged work is discarded rather than left behind.

:data:`PERSISTED_KEY` is set by the substrate's settled executor, which announces a new task (and waits for its first
save) before the native run starts; a native executor that finds it knows its task was announced already.

This module is deliberately free of gRPC and substrate imports, so the standalone A2A adapter can use it too.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TypeAlias

BEFORE_SETTLE_KEY = "kagent.task_store.before_settle"
ON_UNSETTLED_KEY = "kagent.task_store.on_unsettled"
# An asyncio.Event the store sets once a SUBMITTED/WORKING save landed; native work waits for it (rule 2).
PERSISTED_KEY = "kagent.task_store.persisted"

BeforeSettle: TypeAlias = Callable[[], Awaitable[None]]
OnUnsettled: TypeAlias = Callable[[], Awaitable[None]]
