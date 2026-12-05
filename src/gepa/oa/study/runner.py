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

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger, LedgerIntegrityError
from gepa.oa.study.preflight import CheckResult
from gepa.oa.study.spec import Arm, EvaluationResult, RunContext, RunExcludedError, Study
from gepa.oa.study.stats import EffectEstimate, paired_bootstrap, required_sample_size
from gepa.oa.study.synthetic import Rung


@dataclass(frozen=True)
class StudyResult:
    """The verdict read back from the ledger."""

    verdict: Verdict
    reason: str
    ledger_path: Path


def _result_from_ledger(ledger: Ledger) -> StudyResult:
    record = ledger.last("verdict")
    if record is None:
        raise RuntimeError("ledger has no verdict")
    payload = record["payload"]
    return StudyResult(
        verdict=Verdict(payload["verdict"]),
        reason=str(payload.get("reason", "")),
        ledger_path=ledger.path,
    )


def _record_verdict(study: Study, ledger: Ledger, verdict: Verdict, reason: str) -> StudyResult:
    current_hash = study.spec_hash()
    registration = ledger.last("registration")
    registered_hash = registration["payload"].get("spec_hash") if registration else None
    if registered_hash != current_hash:
        verdict = Verdict.INADMISSIBLE
        reason = "spec hash changed after registration"
    ledger.append(
        "verdict",
        {"verdict": verdict.value, "reason": reason, "spec_hash": current_hash},
    )
    return _result_from_ledger(ledger)


def _ensure_registration(study: Study, ledger: Ledger) -> StudyResult | None:
    current_hash = study.spec_hash()
    registration = ledger.last("registration")
    if registration is None:
        if ledger.entries:
            return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "ledger has events but no registration")
        ledger.append("registration", {"spec_hash": current_hash, "name": study.name})
        return None
    if registration["payload"].get("spec_hash") != current_hash:
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "spec hash changed after registration")
    return None


def _run_key(arm: str, rung: str, seed: int) -> str:
    return f"{arm}|{rung}|{seed}"


def _split_for_rung(study: Study, rung: Rung):
    return study.splits.for_role(rung.role)


def _run_preflight(study: Study, ledger: Ledger, rung: Rung, arm: Arm) -> StudyResult | None:
    existing: dict[str, dict[str, Any]] = {}
    for record in ledger.events("preflight"):
        payload = record.get("payload")
        if isinstance(payload, dict) and isinstance(payload.get("key"), str):
            existing[payload["key"]] = payload
    for check in study.preflight:
        key = f"{rung.label}|{arm.name}|{check.name}"
        previous = existing.get(key)
        if previous is not None:
            if not previous.get("passed"):
                return _record_verdict(
                    study,
                    ledger,
                    Verdict.INADMISSIBLE,
                    f"preflight {check.name} failed: {previous.get('detail', '')}",
                )
            continue
        context = RunContext(rung=rung, arm=arm, seed=0, split=_split_for_rung(study, rung))
        try:
            result = check.run(study, context)
        except Exception as exc:
            result = CheckResult(False, f"{type(exc).__name__}: {exc}")
        ledger.append(
            "preflight",
            {
                "key": key,
                "rung": rung.label,
                "arm": arm.name,
                "check": check.name,
                "passed": result.passed,
                "detail": result.detail,
            },
        )
        if not result.passed:
            return _record_verdict(
                study,
                ledger,
                Verdict.INADMISSIBLE,
                f"preflight {check.name} failed: {result.detail}",
            )
    return None


def _required_confirm_seeds(study: Study) -> int:
    return required_sample_size(
        study.claim.min_effect,
        study.claim.prior_sd,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )


def _power_stop(study: Study, ledger: Ledger, rung: Rung) -> StudyResult | None:
    required = _required_confirm_seeds(study)
    if required <= rung.n_clusters:
        return None
    ledger.append(
        "gate",
        {
            "rung": rung.label,
            "action": "unaffordable",
            "reason": f"power check needs {required} seeds, cap is {rung.n_clusters}",
            "required_seeds": required,
            "max_seeds": rung.n_clusters,
        },
    )
    return _record_verdict(
        study,
        ledger,
        Verdict.UNAFFORDABLE,
        f"power check needs {required} seeds, cap is {rung.n_clusters}",
    )


def _counted_metrics(study: Study, ledger: Ledger, rung: Rung) -> tuple[list[float], list[float]]:
    runs = [
        payload
        for payload in ledger.run_records().values()
        if payload.get("rung") == rung.label and payload.get("status") == "counted"
    ]
    by_arm: dict[tuple[str, int], dict[str, float]] = {}
    for payload in runs:
        arm = payload.get("arm")
        seed = payload.get("seed")
        metrics = payload.get("metrics")
        if isinstance(arm, str) and isinstance(seed, int) and isinstance(metrics, dict):
            by_arm[(arm, seed)] = {str(key): float(value) for key, value in metrics.items()}
    seeds = [
        seed
        for seed in range(rung.n_clusters)
        if (study.baseline.name, seed) in by_arm and (study.treatment.name, seed) in by_arm
    ]
    if len(seeds) < 2:
        raise ValueError(f"rung {rung.label} has only {len(seeds)} complete seed pairs")
    baseline = [by_arm[(study.baseline.name, seed)][study.claim.metric] for seed in seeds]
    treatment = [by_arm[(study.treatment.name, seed)][study.claim.metric] for seed in seeds]
    return baseline, treatment


def _guard_violations(study: Study, ledger: Ledger, rung: Rung) -> tuple[str, ...]:
    runs = [
        payload
        for payload in ledger.run_records().values()
        if payload.get("rung") == rung.label and payload.get("status") == "counted"
    ]
    by_arm: dict[tuple[str, int], dict[str, float]] = {}
    for payload in runs:
        arm = payload.get("arm")
        seed = payload.get("seed")
        metrics = payload.get("metrics")
        if isinstance(arm, str) and isinstance(seed, int) and isinstance(metrics, dict):
            by_arm[(arm, seed)] = {str(key): float(value) for key, value in metrics.items()}
    seeds = [
        seed
        for seed in range(rung.n_clusters)
        if (study.baseline.name, seed) in by_arm and (study.treatment.name, seed) in by_arm
    ]
    violations: list[str] = []
    for guard in study.claim.guards:
        diffs = [
            by_arm[(study.treatment.name, seed)][guard.name] - by_arm[(study.baseline.name, seed)][guard.name]
            for seed in seeds
        ]
        if not diffs:
            violations.append(f"{guard.name}: no complete pairs")
            continue
        mean_drop = sum(diffs) / len(diffs)
        if mean_drop < -guard.max_drop:
            violations.append(f"{guard.name}: {mean_drop:.4g} < -{guard.max_drop:.4g}")
    return tuple(violations)


def _analysis(study: Study, baseline: Sequence[float], treatment: Sequence[float], rung: Rung) -> EffectEstimate:
    if study.claim.direction == "higher":
        left, right = list(baseline), list(treatment)
    else:
        left, right = list(treatment), list(baseline)
    seed = int(study.spec_hash()[:16], 16) + sum(ord(character) for character in rung.label)
    return paired_bootstrap(
        left,
        right,
        n_resamples=study.claim.bootstrap_resamples,
        rng=random.Random(seed),
    )


def _append_gate(
    ledger: Ledger,
    rung: Rung,
    action: str,
    reason: str,
    *,
    analysis: EffectEstimate | None = None,
    guard_violations: tuple[str, ...] = (),
) -> None:
    payload: dict[str, Any] = {
        "rung": rung.label,
        "action": action,
        "reason": reason,
        "guard_violations": list(guard_violations),
    }
    if analysis is not None:
        payload.update(
            {
                "estimate": analysis.estimate,
                "ci_low": analysis.ci_low,
                "ci_high": analysis.ci_high,
                "n_units": analysis.n_units,
            }
        )
    ledger.append("gate", payload)


def _apply_gate(study: Study, ledger: Ledger, rung: Rung, rung_index: int) -> StudyResult | None:
    try:
        baseline, treatment = _counted_metrics(study, ledger, rung)
    except KeyError:
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, f"{study.claim.metric} missing from a run")
    except ValueError as exc:
        _append_gate(ledger, rung, "unaffordable", str(exc))
        return _record_verdict(study, ledger, Verdict.UNAFFORDABLE, str(exc))

    analysis = _analysis(study, baseline, treatment, rung)
    guard_violations = _guard_violations(study, ledger, rung)
    if guard_violations:
        reason = "guard violated: " + "; ".join(guard_violations)
        _append_gate(ledger, rung, "kill", reason, analysis=analysis, guard_violations=guard_violations)
        return _record_verdict(study, ledger, Verdict.KILLED, reason)

    if rung_index == 0:
        if analysis.ci_high < study.claim.min_effect:
            reason = f"first-screen upper bound {analysis.ci_high:.4g} is below min_effect {study.claim.min_effect:.4g}"
            _append_gate(ledger, rung, "kill", reason, analysis=analysis)
            return _record_verdict(study, ledger, Verdict.KILLED, reason)
        if analysis.estimate <= 0:
            reason = "first-screen point estimate is non-positive"
            _append_gate(ledger, rung, "unaffordable", reason, analysis=analysis)
            return _record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
        _append_gate(ledger, rung, "promote", "first-screen bound reached min_effect", analysis=analysis)
        return None

    if rung.role == "confirm":
        if analysis.ci_low > 0:
            _append_gate(ledger, rung, "confirm", "confirm lower bound excludes zero", analysis=analysis)
            return _record_verdict(study, ledger, Verdict.CONFIRMED, "confirm lower bound excludes zero")
        if analysis.ci_high < 0:
            _append_gate(ledger, rung, "refute", "confirm upper bound is below zero", analysis=analysis)
            return _record_verdict(study, ledger, Verdict.REFUTED, "confirm upper bound is below zero")
        _append_gate(ledger, rung, "inconclusive", "confirm interval includes zero", analysis=analysis)
        return _record_verdict(study, ledger, Verdict.INCONCLUSIVE, "confirm interval includes zero")

    if analysis.estimate <= 0:
        reason = f"later rung point estimate {analysis.estimate:.4g} is non-positive"
        _append_gate(ledger, rung, "unaffordable", reason, analysis=analysis)
        return _record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
    _append_gate(ledger, rung, "promote", "guards hold at the later rung", analysis=analysis)
    return None


def _run_one(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    arm: Arm,
    seed: int,
    existing: dict[str, dict[str, Any]],
) -> StudyResult | None:
    key = _run_key(arm.name, rung.label, seed)
    previous = existing.get(key)
    if previous is not None:
        if previous.get("status") == "crashed":
            return _record_verdict(
                study,
                ledger,
                Verdict.INADMISSIBLE,
                f"previous run crashed: {previous.get('reason', '')}",
            )
        return None

    context = RunContext(rung=rung, arm=arm, seed=seed, split=_split_for_rung(study, rung))
    try:
        result = study.evaluator(arm.candidate, context)
    except RunExcludedError as exc:
        payload = {
            "key": key,
            "arm": arm.name,
            "rung": rung.label,
            "seed": seed,
            "split": context.split.name,
            "status": "excluded",
            "reason": exc.reason,
        }
        ledger.append("run", payload)
        existing[key] = payload
        return None
    except Exception as exc:
        payload = {
            "key": key,
            "arm": arm.name,
            "rung": rung.label,
            "seed": seed,
            "split": context.split.name,
            "status": "crashed",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        ledger.append("run", payload)
        existing[key] = payload
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, f"run crashed: {payload['reason']}")

    if not isinstance(result, EvaluationResult):
        reason = f"evaluator returned {type(result).__name__}, expected EvaluationResult"
        payload = {
            "key": key,
            "arm": arm.name,
            "rung": rung.label,
            "seed": seed,
            "split": context.split.name,
            "status": "crashed",
            "reason": reason,
        }
        ledger.append("run", payload)
        existing[key] = payload
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)

    required_metrics = {study.claim.metric, *(guard.name for guard in study.claim.guards)}
    missing = sorted(required_metrics.difference(result.metrics))
    if missing:
        reason = f"evaluator did not return metrics {missing}"
        payload = {
            "key": key,
            "arm": arm.name,
            "rung": rung.label,
            "seed": seed,
            "split": context.split.name,
            "status": "crashed",
            "reason": reason,
        }
        ledger.append("run", payload)
        existing[key] = payload
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)

    payload = {
        "key": key,
        "arm": arm.name,
        "rung": rung.label,
        "seed": seed,
        "split": context.split.name,
        "status": "counted",
        "metrics": {key: float(value) for key, value in result.metrics.items()},
        "info": result.info,
    }
    ledger.append("run", payload)
    existing[key] = payload
    return None


def run_study(study: Study, run_dir: str | Path) -> StudyResult:
    """Run or resume a confirm-mode study and return its ledger verdict."""
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    ledger_path = path / "ledger.jsonl"
    try:
        ledger = Ledger.open(ledger_path)
    except LedgerIntegrityError as exc:
        return StudyResult(Verdict.INADMISSIBLE, f"ledger integrity failure: {exc}", ledger_path)

    registration_result = _ensure_registration(study, ledger)
    if registration_result is not None:
        return registration_result
    existing_verdict = ledger.last("verdict")
    if existing_verdict is not None:
        return _result_from_ledger(ledger)

    existing_runs = ledger.run_records()
    for payload in existing_runs.values():
        if payload.get("status") == "crashed":
            return _record_verdict(
                study,
                ledger,
                Verdict.INADMISSIBLE,
                f"previous run crashed: {payload.get('reason', '')}",
            )

    arms = (study.baseline, study.treatment)
    for rung_index, rung in enumerate(study.ladder.rungs):
        for arm in arms:
            preflight_result = _run_preflight(study, ledger, rung, arm)
            if preflight_result is not None:
                return preflight_result
        power_result = _power_stop(study, ledger, rung)
        if power_result is not None:
            return power_result

        if rung.role == "confirm":
            opens = ledger.events("sealed_open")
            if len(opens) > 1:
                return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened more than once")
            if not opens:
                ledger.append(
                    "sealed_open",
                    {"split": "confirm", "fingerprint": study.splits.confirm.fingerprint, "rung": rung.label},
                )
            elif opens[0]["payload"].get("split") != "confirm":
                return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "sealed split is not the confirm split")

        for seed in range(rung.n_clusters):
            for arm in arms:
                run_result = _run_one(study, ledger, rung, arm, seed, existing_runs)
                if run_result is not None:
                    return run_result

        gate_result = _apply_gate(study, ledger, rung, rung_index)
        if gate_result is not None:
            return gate_result

    return _record_verdict(study, ledger, Verdict.INCONCLUSIVE, "ladder ended without a terminal rung")


def open_confirm_split(study: Study, run_dir: str | Path) -> StudyResult | None:
    """Open the confirm split once; a second call makes the study inadmissible."""
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    ledger_path = path / "ledger.jsonl"
    try:
        ledger = Ledger.open(ledger_path)
    except LedgerIntegrityError as exc:
        return StudyResult(Verdict.INADMISSIBLE, f"ledger integrity failure: {exc}", ledger_path)
    registration_result = _ensure_registration(study, ledger)
    if registration_result is not None:
        return registration_result
    if ledger.sealed_open_count() > 0:
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened twice")
    ledger.append(
        "sealed_open",
        {"split": "confirm", "fingerprint": study.splits.confirm.fingerprint, "rung": study.ladder.rungs[-1].label},
    )
    return None
