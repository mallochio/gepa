"""Confirm-mode runner for fixed two-arm studies.

The runner walks the ladder in order. Before each rung it runs preflight checks
for both arms and the declared power check. The first screen is the only rung
that may kill for a small effect. Later screens can kill only on a guard
violation; otherwise they promote, or stop as UNAFFORDABLE if their point
estimate is non-positive. The confirm rung opens the sealed split once, runs
fresh seeds, and returns the claim's verdict.

Every run is appended to a hash-chained ``ledger.jsonl``. Resuming reads the
same ledger and skips completed ``(arm, rung, seed)`` entries. The spec is
hashed at registration and again before the verdict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gepa.oa.study.checks import budget_stop, power_stop, previous_run, run_preflight
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger, LedgerIntegrityError
from gepa.oa.study.rung_gate import apply_gate
from gepa.oa.study.search_runner import resolve_treatment
from gepa.oa.study.spec import Arm, EvaluationResult, RunContext, RunExcludedError, Study
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult, record_verdict, result_from_ledger
from gepa.optimize_anything import optimize_anything

__all__ = ["StudyResult", "open_confirm_split", "run_study"]


def _run_key(arm: str, rung: str, seed: int) -> str:
    """Return the stable ledger key for one arm, rung, and seed."""
    return f"{arm}|{rung}|{seed}"


def _split_for_rung(study: Study, rung: Rung):
    """Return the split a rung is allowed to evaluate."""
    return study.splits.for_role(rung.role)


def _ensure_registration(study: Study, ledger: Ledger) -> StudyResult | None:
    """Register the spec, or reject a ledger whose registration does not match."""
    current_hash = study.spec_hash()
    registration = ledger.last("registration")
    if registration is None:
        if ledger.entries:
            return record_verdict(study, ledger, Verdict.INADMISSIBLE, "ledger has events but no registration")
        ledger.append("registration", {"spec_hash": current_hash, "name": study.name})
        return None
    if registration["payload"].get("spec_hash") != current_hash:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "spec hash changed after registration")
    return None


def _open_ledger(ledger_path: Path) -> tuple[Ledger | None, StudyResult | None]:
    """Open the ledger, or return an inadmissible result on an integrity failure."""
    try:
        return Ledger.open(ledger_path), None
    except LedgerIntegrityError as exc:
        return None, StudyResult(Verdict.INADMISSIBLE, f"ledger integrity failure: {exc}", ledger_path)


def _previous_crash(study: Study, ledger: Ledger, existing_runs: dict[str, dict[str, Any]]) -> StudyResult | None:
    """Reject a ledger that already contains a crashed run."""
    for payload in existing_runs.values():
        if payload.get("status") == "crashed":
            reason = f"previous run crashed: {payload.get('reason', '')}"
            return record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)
    return None


def _sealed_split(study: Study, ledger: Ledger, rung: Rung) -> StudyResult | None:
    """Open the sealed confirm split once, or reject a repeat opening."""
    if rung.role != "confirm":
        return None
    opens = ledger.events("sealed_open")
    if len(opens) > 1:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened more than once")
    if not opens:
        ledger.append(
            "sealed_open",
            {"split": "confirm", "fingerprint": study.splits.confirm.fingerprint, "rung": rung.label},
        )
    elif opens[0]["payload"].get("split") != "confirm":
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "sealed split is not the confirm split")
    return None


def _run_payload(
    key: str,
    arm: Arm,
    rung: Rung,
    seed: int,
    context: RunContext,
    status: str,
    *,
    reason: str | None = None,
    metrics: dict[str, float] | None = None,
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one run record payload."""
    payload: dict[str, Any] = {
        "key": key,
        "arm": arm.name,
        "rung": rung.label,
        "seed": seed,
        "split": context.split.name,
        "status": status,
    }
    if reason is not None:
        payload["reason"] = reason
    if metrics is not None:
        payload["metrics"] = metrics
    if info is not None:
        payload["info"] = info
    return payload


def _evaluate_arm(study: Study, arm: Arm, context: RunContext) -> tuple[Any, tuple[str, str] | None]:
    """Evaluate one arm, returning an error status instead of raising."""
    try:
        return study.evaluator(arm.candidate, context), None
    except RunExcludedError as exc:
        return None, ("excluded", exc.reason)
    except Exception as exc:
        return None, ("crashed", f"{type(exc).__name__}: {exc}")


def _result_problem(study: Study, result: Any) -> str | None:
    """Return why an evaluator result is unusable, if it is."""
    if not isinstance(result, EvaluationResult):
        return f"evaluator returned {type(result).__name__}, expected EvaluationResult"
    required = {study.claim.metric, *(guard.name for guard in study.claim.guards)}
    missing = sorted(required.difference(result.metrics))
    if missing:
        return f"evaluator did not return metrics {missing}"
    return None


def _record_run_error(
    study: Study, ledger: Ledger, existing: dict[str, dict[str, Any]], payload: dict[str, Any], reason: str
) -> StudyResult:
    """Append a failed run and record its verdict."""
    ledger.append("run", payload)
    existing[payload["key"]] = payload
    return record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)


def _handle_run_error(
    study: Study,
    ledger: Ledger,
    existing: dict[str, dict[str, Any]],
    key: str,
    arm: Arm,
    rung: Rung,
    seed: int,
    context: RunContext,
    error: tuple[str, str],
) -> StudyResult | None:
    """Record an excluded or crashed evaluator run."""
    status, reason = error
    payload = _run_payload(key, arm, rung, seed, context, status, reason=reason)
    if status == "excluded":
        ledger.append("run", payload)
        existing[key] = payload
        return None
    return _record_run_error(study, ledger, existing, payload, f"run crashed: {reason}")


def _record_counted(
    ledger: Ledger,
    existing: dict[str, dict[str, Any]],
    key: str,
    arm: Arm,
    rung: Rung,
    seed: int,
    context: RunContext,
    result: Any,
) -> None:
    """Append one counted run to the ledger."""
    metrics = {metric: float(value) for metric, value in result.metrics.items()}
    payload = _run_payload(key, arm, rung, seed, context, "counted", metrics=metrics, info=result.info)
    ledger.append("run", payload)
    existing[key] = payload


def _run_one(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    arm: Arm,
    seed: int,
    existing: dict[str, dict[str, Any]],
) -> StudyResult | None:
    """Evaluate one arm, rung, and seed, recording its outcome in the ledger."""
    key = _run_key(arm.name, rung.label, seed)
    seen, outcome = previous_run(study, ledger, existing.get(key))
    if seen:
        return outcome
    context = RunContext(rung=rung, arm=arm, seed=seed, split=_split_for_rung(study, rung), study=study)
    result, error = _evaluate_arm(study, arm, context)
    if error is not None:
        return _handle_run_error(study, ledger, existing, key, arm, rung, seed, context, error)
    problem = _result_problem(study, result)
    if problem is not None:
        payload = _run_payload(key, arm, rung, seed, context, "crashed", reason=problem)
        return _record_run_error(study, ledger, existing, payload, problem)
    _record_counted(ledger, existing, key, arm, rung, seed, context, result)
    return None


def _run_rung(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    rung_index: int,
    arms: tuple[Arm, ...],
    existing_runs: dict[str, dict[str, Any]],
) -> StudyResult | None:
    """Run one rung's preflights, stops, seeds, and gate."""
    for arm in arms:
        preflight = run_preflight(study, ledger, rung, arm)
        if preflight is not None:
            return preflight
    for stop in (budget_stop, power_stop):
        outcome = stop(study, ledger, rung)
        if outcome is not None:
            return outcome
    sealed = _sealed_split(study, ledger, rung)
    if sealed is not None:
        return sealed
    for seed in range(rung.n_clusters):
        for arm in arms:
            outcome = _run_one(study, ledger, rung, arm, seed, existing_runs)
            if outcome is not None:
                return outcome
    return apply_gate(study, ledger, rung, rung_index)


def run_study(study: Study, run_dir: str | Path) -> StudyResult:
    """Run or resume a confirm or search-then-confirm study and return its ledger verdict."""
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    ledger, error = _open_ledger(path / "ledger.jsonl")
    if ledger is None:
        assert error is not None
        return error
    registration = _ensure_registration(study, ledger)
    if registration is not None:
        return registration
    if ledger.last("verdict") is not None:
        return result_from_ledger(ledger)
    existing_runs = ledger.run_records()
    crash = _previous_crash(study, ledger, existing_runs)
    if crash is not None:
        return crash
    treatment, search_result = resolve_treatment(study, ledger, path, optimize_anything)
    if search_result is not None:
        return search_result
    if treatment is None:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "search produced no treatment arm")
    arms = (study.baseline, treatment)
    for rung_index, rung in enumerate(study.ladder.rungs):
        outcome = _run_rung(study, ledger, rung, rung_index, arms, existing_runs)
        if outcome is not None:
            return outcome
    return record_verdict(study, ledger, Verdict.INCONCLUSIVE, "ladder ended without a terminal rung")


def open_confirm_split(study: Study, run_dir: str | Path) -> StudyResult | None:
    """Open the confirm split once; a second call makes the study inadmissible."""
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    ledger, error = _open_ledger(path / "ledger.jsonl")
    if ledger is None:
        assert error is not None
        return error
    registration = _ensure_registration(study, ledger)
    if registration is not None:
        return registration
    if ledger.sealed_open_count() > 0:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened twice")
    ledger.append(
        "sealed_open",
        {"split": "confirm", "fingerprint": study.splits.confirm.fingerprint, "rung": study.ladder.rungs[-1].label},
    )
    return None
