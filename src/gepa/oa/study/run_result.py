"""Why one evaluator result cannot be recorded as a counted run, if it cannot."""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from gepa.oa.study.entities import EvaluationResult, RunContext
from gepa.oa.study.item_scores import recorded_item_scores, run_problem

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

_HELD_OUT_OPEN = " At rung confirm the held-out data is now open, so this study's one look is used."


def _finite(value: Any) -> bool:
    """Return whether a metric is a real number that the ledger can store."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def result_problem(study: Study, result: Any, context: RunContext, runs: dict[str, dict[str, Any]]) -> str | None:
    """Return why an evaluator result is unusable, if it is."""
    if not isinstance(result, EvaluationResult):
        return f"evaluator returned {type(result).__name__}, expected EvaluationResult"
    required = {study.claim.metric, *(guard.name for guard in study.claim.guards)}
    missing = sorted(required.difference(result.metrics))
    if missing:
        return f"evaluator did not return metrics {missing}"
    for metric, value in result.metrics.items():
        if not _finite(value):
            opened = _HELD_OUT_OPEN if context.rung.role == "confirm" else ""
            return (
                f"metric {metric!r} is {value!r} for arm {context.arm.name} at rung {context.rung.label}, "
                f"seed {context.seed}; return a finite score, for example a capped loss, if divergence should count."
                f"{opened}"
            )
    if study.claim.covers == "seeds_and_items":
        for item, score in recorded_item_scores(result.info).items():
            if not _finite(score):
                return (
                    f"item {item} score is {score!r} for arm {context.arm.name} at rung {context.rung.label}, "
                    f"seed {context.seed}; return a finite score for every item"
                )
        return run_problem(result.info, context.rung.label, runs)
    return None


def storable_info(value: Any, _path: frozenset[int] = frozenset()) -> Any:
    """Return a run's info as the ledger writes it: non-finite floats as text, and any other unwritable value as its repr."""
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, (dict, list, tuple)):
        if id(value) in _path:
            return repr(value)
        path = _path | {id(value)}
        if isinstance(value, dict):
            return {str(key): storable_info(item, path) for key, item in value.items()}
        return [storable_info(item, path) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return storable_info(asdict(value), _path)
    if isinstance(value, Enum):
        return storable_info(value.value, _path)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return repr(value)
