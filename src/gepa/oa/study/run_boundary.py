"""One run, from the evaluator call to the ledger line, with everything that can fail inside one boundary.

``_built_record`` calls the evaluator, reads its result, checks the metrics, guards, and item scores, and
serializes the whole run record to the exact line the ledger will write. Any exception there, of any type
derived from ``Exception``, becomes a crashed run and an INADMISSIBLE verdict. After the boundary the run
only writes text that is already built. A failed write raises ``OSError`` and leaves the ledger at its
last complete record, so rerunning the same command resumes the study.
"""

from __future__ import annotations

from typing import Any

from gepa.oa.study.checks import _previous_run, crash_verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.run_result import normalized, result_problem, shown, storable_info
from gepa.oa.study.spec import Arm, RunContext, RunExcludedError, Study, as_evaluation_result
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult

HELD_OUT_OPEN = " At rung confirm the held-out data is now open, so this study's one look is used."


def _payload(key: str, context: RunContext, status: str, **fields: Any) -> dict[str, Any]:
    """Return one run record payload."""
    payload: dict[str, Any] = {
        "key": key,
        "arm": context.arm.name,
        "rung": context.rung.label,
        "seed": context.seed,
        "split": context.split.name,
        "status": status,
    }
    payload.update((name, value) for name, value in fields.items() if value is not None)
    return payload


def _built_record(
    study: Study, ledger: Ledger, key: str, context: RunContext, runs: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], str]:
    """Return the run's ledger record and its exact line, recording anything that fails as a crashed run."""
    where = f"arm {context.arm.name} at rung {context.rung.label}, seed {context.seed}"
    step = "the evaluator raised"
    try:
        try:
            returned = study.evaluator(context.arm.candidate, context)
        except RunExcludedError as exc:
            return ledger.prepare("run", _payload(key, context, "excluded", reason=shown(exc.reason, str)))
        step = "its result could not be checked or recorded:"
        result = normalized(as_evaluation_result(returned))
        problem = result_problem(study, result, context.rung.label, runs)
        if problem is None:
            metrics = {metric: float(value) for metric, value in result.metrics.items()}
            counted = _payload(key, context, "counted", metrics=metrics, info=storable_info(result.info))
            return ledger.prepare("run", counted)
    except Exception as exc:
        problem = f"{step} {type(exc).__name__}: {shown(exc, str)}"
    opened = HELD_OUT_OPEN if context.rung.role == "confirm" else ""
    return ledger.prepare("run", _payload(key, context, "crashed", reason=f"{where}: {problem.rstrip('.')}.{opened}"))


def run_one(
    study: Study, ledger: Ledger, rung: Rung, arm: Arm, seed: int, runs: dict[str, dict[str, Any]]
) -> StudyResult | None:
    """Evaluate one arm, rung, and seed, write its record, and return the verdict when it crashed."""
    key = f"{arm.name}|{rung.label}|{seed}"
    seen, outcome = _previous_run(study, ledger, runs.get(key))
    if seen:
        return outcome
    context = RunContext(rung=rung, arm=arm, seed=seed, split=study.splits.for_role(rung.role))
    payload = ledger.write(*_built_record(study, ledger, key, context, runs))["payload"]
    runs[key] = payload
    return crash_verdict(study, ledger, payload) if payload["status"] == "crashed" else None
