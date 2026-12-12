"""Why one evaluator result cannot be recorded as a counted run, if it cannot."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from gepa.oa.study.entities import EvaluationResult, RunContext
from gepa.oa.study.item_scores import run_problem

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


def _finite(value: Any) -> bool:
    """Return whether a metric is a real number that the ledger can store."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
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
            return (
                f"metric {metric!r} is {value!r} for arm {context.arm.name} at rung {context.rung.label}, "
                f"seed {context.seed}; return a finite score, for example a capped loss, if divergence should count"
            )
    if study.claim.covers == "seeds_and_items":
        return run_problem(result.info, context.rung.label, runs)
    return None
