"""Rung-level gate application for a study ladder."""

from __future__ import annotations

import statistics
from typing import Any, Sequence

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gates import EffectType, GateConfig, Verdict, decide_gate
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.spec import Study
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.t_test import paired_t_test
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
        for seed in range(rung.seeds)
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
        change = statistics.fmean(diffs)
        worse = change if guard.direction == "lower" else -change
        if worse > guard.max_drop:
            violations.append(f"{guard.name}: {worse:.4g} worse than allowed {guard.max_drop:.4g}")
    return tuple(violations)


def analysis(study: Study, baseline: Sequence[float], treatment: Sequence[float]) -> EffectEstimate:
    """Return the claim's paired t interval at one rung."""
    if study.claim.direction == "higher":
        left, right = list(baseline), list(treatment)
    else:
        left, right = list(treatment), list(baseline)
    return paired_t_test(left, right, confidence=1.0 - study.claim.alpha)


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
                "unit_sd": estimate.unit_sd,
            }
        )
    ledger.append("gate", payload)


def _budget_after(study: Study, ledger: Ledger, rung: Rung) -> bool:
    """Return whether the next rung fits the remaining budget."""
    if study.ladder.budget is None:
        return True
    return ledger.spent_budget() + rung.cost <= study.ladder.budget


def _next_rung(study: Study, rung_index: int) -> Rung | None:
    """Return the rung after ``rung_index``, if any."""
    rungs = study.ladder.rungs
    return rungs[rung_index + 1] if rung_index + 1 < len(rungs) else None


def _gate_config(study: Study, rung: Rung) -> GateConfig:
    """Return the gate thresholds for one rung."""
    return GateConfig(
        smallest_effect=study.claim.smallest_effect,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
        sd_safety_margin=study.claim.sd_safety_margin,
        max_seeds=rung.seeds,
        effect_type=EffectType(study.ladder.effect_over_compute),
        reference_scale=study.ladder.rungs[-1].scale,
        growth_exponent=study.ladder.growth_exponent,
    )


def _confirm_result(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> StudyResult:
    """Apply the confirm rung's paired t-test."""
    needed = required_sample_size(
        study.claim.smallest_effect,
        study.claim.expected_seed_sd * study.claim.sd_safety_margin,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )
    if needed > rung.seeds:
        reason = f"confirm power check needs {needed} seeds, cap is {rung.seeds}"
        append_gate(ledger, rung, "unaffordable", reason, estimate=estimate)
        return record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
    if estimate.ci_low > 0:
        append_gate(ledger, rung, "confirm", "confirm lower bound excludes zero", estimate=estimate)
        return record_verdict(study, ledger, Verdict.CONFIRMED, "confirm lower bound excludes zero")
    if estimate.ci_high < 0:
        append_gate(ledger, rung, "refute", "confirm upper bound is below zero", estimate=estimate)
        return record_verdict(study, ledger, Verdict.REFUTED, "confirm upper bound is below zero")
    append_gate(ledger, rung, "inconclusive", "confirm interval includes zero", estimate=estimate)
    return record_verdict(study, ledger, Verdict.INCONCLUSIVE, "confirm interval includes zero")


def _screen_result(
    study: Study, ledger: Ledger, rung: Rung, rung_index: int, estimate: EffectEstimate, violations: tuple[str, ...]
) -> StudyResult | None:
    """Apply the shared gate to a screen or scale rung."""
    next_rung = _next_rung(study, rung_index)
    decision = decide_gate(
        estimate,
        scale=rung.scale,
        config=_gate_config(study, rung),
        design_sd=study.claim.expected_seed_sd,
        has_next_rung=next_rung is not None,
        next_rung_affordable=next_rung is not None and _budget_after(study, ledger, next_rung),
        first_screen=rung_index == 0,
        guard_violations=violations,
    )
    append_gate(ledger, rung, decision.action.value, decision.reason, estimate=estimate, guard_violations=violations)
    if decision.verdict is not None:
        return record_verdict(study, ledger, decision.verdict, decision.reason)
    return None


def _confirm_with_guards(
    study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, violations: tuple[str, ...]
) -> StudyResult:
    """Kill a confirm rung on a guard, otherwise run the paired t-test."""
    if violations:
        reason = "guard violated: " + "; ".join(violations)
        append_gate(ledger, rung, "kill", reason, estimate=estimate, guard_violations=violations)
        return record_verdict(study, ledger, Verdict.KILLED, reason)
    return _confirm_result(study, ledger, rung, estimate)


def apply_gate(study: Study, ledger: Ledger, rung: Rung, rung_index: int) -> StudyResult | None:
    """Apply the rung's gate and return a terminal result, if any."""
    try:
        baseline, treatment = counted_metrics(study, ledger, rung)
    except KeyError:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, f"{study.claim.metric} missing from a run")
    except ValueError as exc:
        append_gate(ledger, rung, "unaffordable", str(exc))
        return record_verdict(study, ledger, Verdict.UNAFFORDABLE, str(exc))
    estimate = analysis(study, baseline, treatment)
    violations = guard_violations(study, ledger, rung)
    if rung.role == "confirm":
        return _confirm_with_guards(study, ledger, rung, estimate, violations)
    return _screen_result(study, ledger, rung, rung_index, estimate, violations)
