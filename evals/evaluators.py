"""Custom evaluators for the golden set.

``TrajectoryMatch`` and ``ArgumentCorrectness`` judge the route the agent took. ``AnyTrajectoryMatch`` does so for a
case with several accepted routes. ``ToolResultContains`` judges what the route produced, so a run that reaches the
right data by a different route is not marked down for it.
"""

import json
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import Field, PositiveInt
from pydantic_evals.evaluators import (
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    TrajectoryMatch,
    TrajectoryOrder,
)

EvalInput = str | Annotated[list[str], Field(min_length=2)]
TURN_ATTRIBUTE = "eval.turn"

_TOOL_NAME = "gen_ai.tool.name"
# The instrumentation versions of pydantic-ai record a tool's return value under different attribute names
_RESULT_ATTRIBUTES = ("gen_ai.tool.call.result", "tool_response")


def _compact(recorded: object) -> str:
    """A recorded tool result as compact JSON text, whatever shape the instrumentation stored it in.

    The result may be stored as the JSON of the returned object or as the JSON of a string holding that JSON;
    both are unwrapped so the expected strings in the dataset can be written once, in compact form.
    """
    if not isinstance(recorded, str):
        return json.dumps(recorded, separators=(",", ":"), ensure_ascii=False)
    try:
        return _compact(json.loads(recorded))
    except ValueError:
        return recorded


@dataclass(repr=False)
class AnyTrajectoryMatch(Evaluator[object, object, object]):
    """``TrajectoryMatch`` against each accepted route, keeping the best score.

    Reported as ``TrajectoryMatch``, so reports and baselines read the same whichever of the two a case uses.
    """

    expected_trajectories: list[list[str]]
    order: TrajectoryOrder = "in_order"

    def get_default_evaluation_name(self) -> str:
        return TrajectoryMatch.get_serialization_name()

    def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> EvaluationReason:
        results = [TrajectoryMatch(route, order=self.order).evaluate(ctx) for route in self.expected_trajectories]
        return max(results, key=lambda result: float(result.value))


@dataclass(repr=False)
class ToolResultContains(Evaluator[object, object, object]):
    """Pass when the last successful call to ``tool_name`` returned every string in ``contains`` and none in ``excludes``.

    When several tools can supply the same facts, check the last result among them. A turn is one-based.
    Strings are matched against the result as compact JSON (no spaces after ``:`` or ``,``).
    """

    tool_name: str | list[str]
    contains: list[str] = field(default_factory=list)
    excludes: list[str] = field(default_factory=list)
    turn: PositiveInt | None = None

    def get_default_evaluation_name(self) -> str:
        name = super().get_default_evaluation_name()
        return name if self.turn is None else f"{name}[{self.turn}]"

    def evaluate(self, ctx: EvaluatorContext[object, object, object]) -> EvaluationReason:
        names = [self.tool_name] if isinstance(self.tool_name, str) else self.tool_name
        calls = sorted(
            (
                node
                for node in ctx.span_tree
                if node.attributes.get(_TOOL_NAME) in names and node.status != "error"
                if self.turn is None
                or any(parent.attributes.get(TURN_ATTRIBUTE) == self.turn for parent in node.ancestors)
            ),
            key=lambda node: node.start_timestamp,
        )
        results = [
            _compact(node.attributes[name]) for node in calls for name in _RESULT_ATTRIBUTES if name in node.attributes
        ]
        if not results:
            return EvaluationReason(False, f"no successful {self.tool_name} call returned a recorded result")
        result = results[-1]
        missing = [text for text in self.contains if text not in result]
        unexpected = [text for text in self.excludes if text in result]
        if missing or unexpected:
            return EvaluationReason(False, f"last {self.tool_name} result: missing {missing}, unexpected {unexpected}")
        return EvaluationReason(True)
