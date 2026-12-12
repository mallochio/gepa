"""Runner for confirm and search-then-confirm studies.

The runner resolves a search treatment before the ladder, then walks the rungs
in order, running preflights, budget and power checks, and seed batches that
extend up to each rung's seed cap. The first screen is the only rung that may
kill for a small effect. The confirm rung opens the sealed split once and makes
the claim. Runs are appended to a hash-chained ledger, and resuming skips
completed runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from gepa.oa.study.campaign import Campaign
from gepa.oa.study.checks import budget_stop, power_stop, previous_run, run_preflight
from gepa.oa.study.extension import extend_target, run_seeds
from gepa.oa.study.gate_ledger import last_gate_payload, terminal_gate
from gepa.oa.study.gates import Verdict
from gepa.oa.study.item_scores import run_problem
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.registration import ensure_registration, exclusive_run, open_ledger
from gepa.oa.study.rung_gate import apply_gate
from gepa.oa.study.search_runner import resolve_treatment
from gepa.oa.study.spec import Arm, EvaluationResult, RunContext, RunExcludedError, Study, as_evaluation_result
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult, record_verdict, result_from_ledger, spec_change
from gepa.optimize_anything import optimize_anything

__all__ = ["StudyResult", "run_on_ledger", "run_study"]


def _run_key(arm: str, rung: str, seed: int) -> str:
    """Return the stable ledger key for one arm, rung, and seed."""
    return f"{arm}|{rung}|{seed}"


def _split_for_rung(study: Study, rung: Rung):
    """Return the split a rung is allowed to evaluate."""
    return study.splits.for_role(rung.role)


def _previous_crash(study: Study, ledger: Ledger, existing_runs: dict[str, dict[str, Any]]) -> StudyResult | None:
    """Reject a ledger that already contains a crashed run."""
    for payload in existing_runs.values():
        if payload.get("status") == "crashed":
            reason = f"previous run crashed: {payload.get('reason', '')}"
            return record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)
    return None


def _sealed_split(
    study: Study, ledger: Ledger, rung: Rung, claim: Callable[[], None] = lambda: None
) -> StudyResult | None:
    """Open the sealed confirm split once, or reject a repeat opening."""
    if rung.role != "confirm":
        return None
    opens = ledger.events("sealed_open")
    if len(opens) > 1:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened more than once")
    if not opens:
        _, changed = spec_change(study, ledger)
        if changed is not None:
            return record_verdict(study, ledger, Verdict.INADMISSIBLE, changed)
        claim()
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
    """Evaluate one arm, accepting a metrics mapping or an EvaluationResult."""
    try:
        result = study.evaluator(arm.candidate, context)
    except RunExcludedError as exc:
        return None, ("excluded", exc.reason)
    except Exception as exc:
        return None, ("crashed", f"{type(exc).__name__}: {exc}")
    return as_evaluation_result(result), None


def _result_problem(study: Study, result: Any, rung: Rung, runs: dict[str, dict[str, Any]]) -> str | None:
    """Return why an evaluator result is unusable, if it is."""
    if not isinstance(result, EvaluationResult):
        return f"evaluator returned {type(result).__name__}, expected EvaluationResult"
    required = {study.claim.metric, *(guard.name for guard in study.claim.guards)}
    missing = sorted(required.difference(result.metrics))
    if missing:
        return f"evaluator did not return metrics {missing}"
    if study.claim.covers == "seeds_and_items":
        return run_problem(result.info, rung.label, runs)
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
    context = RunContext(rung=rung, arm=arm, seed=seed, split=_split_for_rung(study, rung))
    result, error = _evaluate_arm(study, arm, context)
    if error is not None:
        return _handle_run_error(study, ledger, existing, key, arm, rung, seed, context, error)
    problem = _result_problem(study, result, rung, existing)
    if problem is not None:
        payload = _run_payload(key, arm, rung, seed, context, "crashed", reason=problem)
        return _record_run_error(study, ledger, existing, payload, problem)
    _record_counted(ledger, existing, key, arm, rung, seed, context, result)
    return None


def _rung_gated(ledger: Ledger, rung: Rung) -> bool:
    """Return whether a rung is finished, treating an extendable EXTEND as unfinished."""
    payload = last_gate_payload(ledger, rung)
    if payload is None:
        return False
    return not (payload.get("action") == "extend" and rung.cap > rung.seeds)


def _prepare_rung(
    study: Study, ledger: Ledger, rung: Rung, arms: tuple[Arm, ...], campaign: Campaign | None
) -> StudyResult | None:
    """Run preflights, budget and power stops, and the sealed split for one rung."""
    for arm in arms:
        preflight = run_preflight(study, ledger, rung, arm)
        if preflight is not None:
            return preflight
    for stop in (budget_stop, power_stop):
        outcome = stop(study, ledger, rung)
        if outcome is not None:
            return outcome
    if campaign is None or rung.role != "confirm":
        return _sealed_split(study, ledger, rung)
    return campaign.gate(study, ledger, lambda claim: _sealed_split(study, ledger, rung, claim))


def _run_rung(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    rung_index: int,
    arms: tuple[Arm, ...],
    existing_runs: dict[str, dict[str, Any]],
    campaign: Campaign | None,
) -> StudyResult | None:
    """Run one rung's seeds, extension, and gate."""
    if _rung_gated(ledger, rung):
        gate = terminal_gate(ledger, rung)
        return record_verdict(study, ledger, *gate) if gate is not None else None
    ready = _prepare_rung(study, ledger, rung, arms, campaign)
    if ready is not None:
        return ready

    run_one = lambda arm, seed: _run_one(study, ledger, rung, arm, seed, existing_runs)
    target = rung.seeds
    while True:
        outcome = run_seeds(arms, target, run_one, first_seed=study.ladder.first_seed)
        if outcome is not None:
            return outcome
        outcome = apply_gate(study, ledger, rung, rung_index, seeds_run=target)
        if outcome is not None:
            return outcome
        next_target = extend_target(ledger, rung, target)
        if next_target is None:
            return None
        target = next_target


def run_study(study: Study, run_dir: str | Path | None = None, *, campaign: str | Path | None = None) -> StudyResult:
    """Run or resume a study and return its verdict; ``campaign=`` runs it in that campaign's directory for the spec."""
    path, joined = Campaign.locate(study, run_dir, campaign)
    path.mkdir(parents=True, exist_ok=True)
    with exclusive_run(path / "ledger.jsonl"):
        ledger, error = open_ledger(path / "ledger.jsonl")
        if ledger is None:
            assert error is not None
            return error
        return run_on_ledger(study, ledger, path, joined)


def run_on_ledger(study: Study, ledger: Ledger, path: Path, campaign: Campaign | None = None) -> StudyResult:
    """Run or resume a study on an open ledger; ``path`` is where a search treatment keeps its files."""
    if campaign is not None and ledger.last("verdict") is None:
        campaign.verify()
    registration = ensure_registration(study, ledger)
    if registration is not None:
        return registration
    if ledger.last("verdict") is not None:
        return result_from_ledger(ledger)
    refused = campaign.gate(study, ledger) if campaign is not None else None
    if refused is not None:
        return refused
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
        outcome = _run_rung(study, ledger, rung, rung_index, arms, existing_runs, campaign)
        if outcome is not None:
            return outcome
    return record_verdict(study, ledger, Verdict.INCONCLUSIVE, "ladder ended without a terminal rung")
