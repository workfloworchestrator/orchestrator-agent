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

"""The SDK request handler of a substrate runtime: admission, and persistence failures surfaced to the caller.

Ported from kagent's ``kagent.core.a2a._task_store._PersistingRequestHandler``. It runs the agent's executor inside a
:class:`~orchestrator_agent.substrate.executor.SettledExecutor` over a ``KAgentTaskStore`` and:

- refuses a send before anything is persisted while the runtime drains (``KAGENT_RUNTIME_DRAINING``) or a turn is
  going (``session already has active work``), so kagent's gateway may retry it (rule 1);
- reports a failed save as ``InternalError("task persistence failed")``, whether the SDK raised it or swallowed it;
- holds an idle activity of the store's idle monitor for each request, so a drain waits for it and no idle countdown
  runs while it does.

A client that disconnects does not cancel the run: in kagent the run belongs to the session, not to the request, so
this handler, unlike the standalone ``CancelOnDisconnectRequestHandler``, leaves the SDK's behaviour as it is.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from a2a.server.agent_execution import AgentExecutor
from a2a.server.context import ServerCallContext
from a2a.server.events import Event
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.request_handlers.request_handler import validate_request_params
from a2a.types import a2a_pb2
from a2a.utils.errors import InternalError, UnsupportedOperationError

from orchestrator_agent.substrate.executor import SettledExecutor
from orchestrator_agent.substrate.task_store import (
    FAILED_SAVE_KEY,
    IDLE_ACTIVITY_KEY,
    RUNTIME_DRAINING_REASON,
    KAgentTaskStore,
)

__all__ = ["BUSY_MESSAGE", "SubstrateRequestHandler"]

BUSY_MESSAGE = "session already has active work"


def _admit(store: KAgentTaskStore) -> None:
    """Refuse a send before anything is persisted, so the gateway may retry it."""
    if store.draining:
        raise UnsupportedOperationError(RUNTIME_DRAINING_REASON)
    if store._execution_lock.locked():
        raise UnsupportedOperationError(BUSY_MESSAGE)


def _raise_if_a_save_failed(context: ServerCallContext) -> None:
    """Report the request's failed save, which the SDK may have raised as the store's error or not raised at all."""
    if failure := context.state.get(FAILED_SAVE_KEY):
        raise InternalError("task persistence failed") from failure


class SubstrateRequestHandler(DefaultRequestHandlerV2):
    """The SDK's request handler over a ``KAgentTaskStore``, with its executor wrapped in a ``SettledExecutor``."""

    def __init__(
        self,
        *,
        agent_executor: AgentExecutor,
        task_store: KAgentTaskStore,
        agent_card: a2a_pb2.AgentCard,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            agent_executor=SettledExecutor(agent_executor, task_store),
            task_store=task_store,
            agent_card=agent_card,
            **kwargs,
        )
        self.store = task_store

    @validate_request_params
    async def on_cancel_task(
        self, params: a2a_pb2.CancelTaskRequest, context: ServerCallContext
    ) -> a2a_pb2.Task | None:
        end_activity = self.store.idle.begin()
        # The cancel's settled boundary is reported to this request's activity.
        context.state[IDLE_ACTIVITY_KEY] = end_activity
        try:
            result = await super().on_cancel_task(params, context)
        except Exception:
            _raise_if_a_save_failed(context)
            raise
        finally:
            end_activity()
        _raise_if_a_save_failed(context)
        return result

    @validate_request_params
    async def on_message_send(
        self, params: a2a_pb2.SendMessageRequest, context: ServerCallContext
    ) -> a2a_pb2.Message | a2a_pb2.Task:
        _admit(self.store)
        # The execution holds an activity of its own, so a non-blocking send returning early does not start an idle
        # countdown while its turn goes on.
        end_activity = self.store.idle.begin()
        try:
            result = await super().on_message_send(params, context)
        except Exception:
            _raise_if_a_save_failed(context)
            raise
        finally:
            end_activity()
        _raise_if_a_save_failed(context)
        return result

    @validate_request_params
    async def on_message_send_stream(
        self, params: a2a_pb2.SendMessageRequest, context: ServerCallContext
    ) -> AsyncGenerator[Event, None]:
        _admit(self.store)
        end_activity = self.store.idle.begin()
        try:
            async for event in super().on_message_send_stream(params, context):
                yield event
        except Exception:
            _raise_if_a_save_failed(context)
            raise
        finally:
            end_activity()
        # The SDK can end a subscription without raising a failed save, when its fallback FAILED save fails too.
        _raise_if_a_save_failed(context)
