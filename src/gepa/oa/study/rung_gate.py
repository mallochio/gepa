"""Rung-level gate application for a study ladder."""

from __future__ import annotations

import random
import statistics
from typing import Any, Sequence

from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.spec import Study
from gepa.oa.study.stats import EffectEstimate, paired_bootstrap
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult, record_verdict


def _counted_payloads(ledger: Ledger, rung: Rung) -> list[dict[str, Any]]:
    """Return counted run records for one rung."""
    return [
        payload
        for payload in ledger.run_records().values()
        if payload.get("rung") == rung.label and payload.get("status") == "counted"
    ]


def _by_arm(payloads: Sequence[dict[str, Any]]) -> dict[tuple[str, int], dict[str, float]]:
    """Index counted metrics by arm name and seed."""
    by_arm: dict[tuple[str, int], dict[str, float]] = {}
    for payload in payloads:
        arm = payload.get("arm")
        seed = payload.get("seed")
        metrics = payload.get("metrics")
        if isinstance(arm, str) and isinstance(seed, int) and isinstance(metrics, dict):
            by_arm[(arm, seed)] = {str(key): float(value) for key, value in metrics.items()}
    return by_arm


def _pair_seeds(study: Study, rung: Rung, by_arm: dict[tuple[str, int], dict[str, float]]) -> list[int]:
    """Return seeds that have counted metrics for both arms."""
    return [
        seed
        for seed in range(rung.n_clusters)
        if (study.baseline.name, seed) in by_arm and (study.treatment.name, seed) in by_arm
    ]


def counted_metrics(study: Study, ledger: Ledger, rung: Rung) -> tuple[list[float], list[float]]:
    """Return the paired metric vectors from counted runs at a rung."""
    by_arm = _by_arm(_counted_payloads(ledger, rung))
    seeds = _pair_seeds(study, rung, by_arm)
    if len(seeds) < 2:
        raise ValueError(f"rung {rung.label} has only {len(seeds)} complete seed pairs")
    baseline = [by_arm[(study.baseline.name, seed)][study.claim.metric] for seed in seeds]
    treatment = [by_arm[(study.treatment.name, seed)][study.claim.metric] for seed in seeds]
    return baseline, treatment


def guard_violations(study: Study, ledger: Ledger, rung: Rung) -> tuple[str, ...]:
    """Return guard failures for the counted seed pairs at a rung."""
    by_arm = _by_arm(_counted_payloads(ledger, rung))
    seeds = _pair_seeds(study, rung, by_arm)
    violations: list[str] = []
    for guard in study.claim.guards:
        diffs = [
            by_arm[(study.treatment.name, seed)][guard.name] - by_arm[(study.baseline.name, seed)][guard.name]
            for seed in seeds
        ]
        if not diffs:
            violations.append(f"{guard.name}: no complete pairs")
            continue
        mean_drop = statistics.fmean(diffs)
        if mean_drop < -guard.max_drop:
            violations.append(f"{guard.name}: {mean_drop:.4g} < -{guard.max_drop:.4g}")
    return tuple(violations)


def analysis(study: Study, baseline: Sequence[float], treatment: Sequence[float], rung: Rung) -> EffectEstimate:
    """Bootstrap the claim's paired effect at one rung."""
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


def append_gate(
    ledger: Ledger,
    rung: Rung,
    action: str,
    reason: str,
    *,
    estimate: EffectEstimate | None = None,
    guard_violations: tuple[str, ...] = (),
) -> None:
    """Append a gate decision to the ledger."""
    payload: dict[str, Any] = {
        "rung": rung.label,
        "action": action,
        "reason": reason,
        "guard_violations": list(guard_violations),
        "cost": rung.cost,
    }
    if estimate is not None:
        payload.update(
            {
                "estimate": estimate.estimate,
                "ci_low": estimate.ci_low,
                "ci_high": estimate.ci_high,
                "n_units": estimate.n_units,
            }
        )
    ledger.append("gate", payload)


def _kill_for_guards(
    study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, violations: tuple[str, ...]
) -> StudyResult:
    """Record a guard-violation kill."""
    reason = "guard violated: " + "; ".join(violations)
    append_gate(ledger, rung, "kill", reason, estimate=estimate, guard_violations=violations)
    return record_verdict(study, ledger, Verdict.KILLED, reason)


def _first_screen_gate(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> StudyResult | None:
    """Apply the first screen's effect-size and point-estimate rules."""
    if estimate.ci_high < study.claim.min_effect:
        reason = f"first-screen upper bound {estimate.ci_high:.4g} is below min_effect {study.claim.min_effect:.4g}"
        append_gate(ledger, rung, "kill", reason, estimate=estimate)
        return record_verdict(study, ledger, Verdict.KILLED, reason)
    if estimate.estimate <= 0:
        reason = "first-screen point estimate is non-positive"
        append_gate(ledger, rung, "unaffordable", reason, estimate=estimate)
        return record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
    append_gate(ledger, rung, "promote", "first-screen bound reached min_effect", estimate=estimate)
    return None


def _confirm_gate(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> StudyResult:
    """Apply the confirm rung's claim test."""
    if estimate.ci_low > 0:
        append_gate(ledger, rung, "confirm", "confirm lower bound excludes zero", estimate=estimate)
        return record_verdict(study, ledger, Verdict.CONFIRMED, "confirm lower bound excludes zero")
    if estimate.ci_high < 0:
        append_gate(ledger, rung, "refute", "confirm upper bound is below zero", estimate=estimate)
        return record_verdict(study, ledger, Verdict.REFUTED, "confirm upper bound is below zero")
    append_gate(ledger, rung, "inconclusive", "confirm interval includes zero", estimate=estimate)
    return record_verdict(study, ledger, Verdict.INCONCLUSIVE, "confirm interval includes zero")


def _later_rung_gate(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> StudyResult | None:
    """Promote a later screen, or stop when its point estimate is non-positive."""
    if estimate.estimate <= 0:
        reason = f"later rung point estimate {estimate.estimate:.4g} is non-positive"
        append_gate(ledger, rung, "unaffordable", reason, estimate=estimate)
        return record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
    append_gate(ledger, rung, "promote", "guards hold at the later rung", estimate=estimate)
    return None


def apply_gate(study: Study, ledger: Ledger, rung: Rung, rung_index: int) -> StudyResult | None:
    """Apply the rung's gate and return a terminal result, if any."""
    try:
        baseline, treatment = counted_metrics(study, ledger, rung)
    except KeyError:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, f"{study.claim.metric} missing from a run")
    except ValueError as exc:
        append_gate(ledger, rung, "unaffordable", str(exc))
        return record_verdict(study, ledger, Verdict.UNAFFORDABLE, str(exc))

    estimate = analysis(study, baseline, treatment, rung)
    violations = guard_violations(study, ledger, rung)
    if violations:
        return _kill_for_guards(study, ledger, rung, estimate, violations)
    if rung_index == 0:
        return _first_screen_gate(study, ledger, rung, estimate)
    if rung.role == "confirm":
        return _confirm_gate(study, ledger, rung, estimate)
    return _later_rung_gate(study, ledger, rung, estimate)
