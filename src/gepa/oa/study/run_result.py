"""Why one evaluator result cannot be recorded as a counted run, and how its info is stored.

``storable_info`` never raises: a value the ledger cannot write is stored as text, so the run stands.
That text is at most ``INFO_TEXT_LIMIT`` characters; past that, or when its ``repr`` fails, the value is
stored as a placeholder naming its type. Strings and numbers the ledger can write are stored as given.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from gepa.oa.study.entities import EvaluationResult
from gepa.oa.study.item_scores import SCORE_LIMIT, run_problem

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

INFO_TEXT_LIMIT = 100_000
REASON_TEXT_LIMIT = 200
_INT_LIMIT = 10**4300
_DEPTH_LIMIT = 100


def shown(value: Any, form: Callable[[Any], str] = repr, limit: int = INFO_TEXT_LIMIT) -> str:
    """Return a value's text, or a placeholder naming its type when making the text fails or it is over ``limit``."""
    kind = type(value).__name__
    try:
        text = form(value)
    except Exception as exc:
        return f"<{kind}: {form.__name__}() raised {type(exc).__name__}>"
    return text if len(text) <= limit else f"<{kind}: {form.__name__}() is over {limit:,} characters>"


def _usable(value: Any) -> bool:
    """Return whether a score is a real number no larger than ``SCORE_LIMIT`` in size, which the analysis can use."""
    try:
        return abs(float(value)) <= SCORE_LIMIT
    except (TypeError, ValueError, OverflowError):
        return False


def _cost_problem(info: Any) -> str | None:
    """Return why a numeric ``info["cost"]`` cannot be charged to the budget, if it cannot."""
    cost = info.get("cost") if isinstance(info, dict) else None
    if not isinstance(cost, (int, float)) or isinstance(cost, bool) or (_usable(cost) and cost >= 0):
        return None
    return (
        f"info['cost'] is {shown(cost, limit=REASON_TEXT_LIMIT)}; the gate charges a numeric cost to the budget, "
        f"so return a number from 0 to {SCORE_LIMIT:g}, or a non-number when the cost was not measured"
    )


def result_problem(study: Study, result: Any, rung: str, runs: dict[str, dict[str, Any]]) -> str | None:
    """Return why an evaluator result is unusable, if it is."""
    if not isinstance(result, EvaluationResult):
        return f"evaluator returned {type(result).__name__}, expected EvaluationResult"
    required = {study.claim.metric, *(guard.name for guard in study.claim.guards)}
    missing = sorted(required.difference(result.metrics))
    if missing:
        return f"evaluator did not return metrics {missing}"
    for metric, value in result.metrics.items():
        if not _usable(value):
            return (
                f"metric {metric!r} is {shown(value, limit=REASON_TEXT_LIMIT)}; "
                f"return a finite score no larger than {SCORE_LIMIT:g} in size, for example a capped loss, "
                "if divergence should count"
            )
    cost = _cost_problem(result.info)
    if cost is not None:
        return cost
    if study.claim.covers == "seeds_and_items":
        scores = result.info.get("item_scores") if isinstance(result.info, dict) else None
        for item, score in scores.items() if isinstance(scores, Mapping) else ():
            if isinstance(score, (int, float)) and not _usable(score):
                shown_item, shown_score = shown(item, str, REASON_TEXT_LIMIT), shown(score, limit=REASON_TEXT_LIMIT)
                return (
                    f"item {shown_item} score is {shown_score}; "
                    f"return a finite score no larger than {SCORE_LIMIT:g} in size for every item"
                )
        return run_problem(result.info, rung, runs)
    return None


def storable_info(value: Any, _path: frozenset[int] = frozenset()) -> Any:
    """Return a run's info as the ledger writes it: non-finite floats as text, and any other unwritable value as its repr."""
    try:
        return _storable(value, _path)
    except Exception:
        return shown(value)


def _storable(value: Any, path: frozenset[int]) -> Any:
    """Convert one info value, handing each value inside it back to ``storable_info``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, (dict, list, tuple)):
        if id(value) in path or len(path) >= _DEPTH_LIMIT:
            return shown(value)
        inner = path | {id(value)}
        if isinstance(value, dict):
            return {shown(key, str): storable_info(item, inner) for key, item in value.items()}
        return [storable_info(item, inner) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return storable_info(asdict(value), path)
    if isinstance(value, Enum):
        return storable_info(value.value, path)
    if isinstance(value, int) and not isinstance(value, bool):
        return value if -_INT_LIMIT < value < _INT_LIMIT else shown(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    return shown(value)
