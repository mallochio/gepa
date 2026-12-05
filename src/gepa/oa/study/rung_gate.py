"""Rung-level gate application for a study ladder."""

from __future__ import annotations

import statistics
from typing import Any, Sequence

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gates import EffectType, GateConfig, GateDecision, Verdict, decide_gate
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.spec import Study
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.t_test import paired_t_test
from gepa.oa.study.trend import TrendPoint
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
        for seed in range(rung.cap)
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


def charged_for_rung(ledger: Ledger, rung: Rung) -> float:
    """Return the compute already charged to one rung."""
    return sum(
        float(record.get("payload", {}).get("cost", 0.0))
        for record in ledger.events("gate")
        if record.get("payload", {}).get("rung") == rung.label
    )


def append_gate(
    ledger: Ledger,
    rung: Rung,
    action: str,
    reason: str,
    *,
    estimate: EffectEstimate | None = None,
    guard_violations: tuple[str, ...] = (),
    seeds_run: int | None = None,
    required_seeds: int | None = None,
) -> None:
    """Append a gate decision and charge only the seeds not already charged."""
    run_seeds = rung.seeds if seeds_run is None else seeds_run
    total_cost = rung.cost * run_seeds / rung.seeds
    payload: dict[str, Any] = {
        "rung": rung.label,
        "action": action,
        "reason": reason,
        "guard_violations": list(guard_violations),
        "cost": max(0.0, total_cost - charged_for_rung(ledger, rung)),
        "cost_total": total_cost,
        "seeds_run": run_seeds,
        "required_seeds": required_seeds,
    }
    if estimate is not None:
        payload.update(estimate.payload())
    ledger.append("gate", payload)


def _budget_after(study: Study, ledger: Ledger, rung: Rung) -> bool:
    """Return whether the next rung's full seed cap fits the remaining budget."""
    if study.ladder.budget is None:
        return True
    return ledger.spent_budget() + rung.full_cost <= study.ladder.budget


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
        max_seeds=rung.cap,
        effect_type=EffectType(study.ladder.effect_over_compute),
        reference_scale=study.ladder.rungs[-1].scale,
        growth_exponent=study.ladder.growth_exponent,
    )


def _gate_payload(ledger: Ledger, rung: Rung) -> dict[str, Any] | None:
    """Return the latest gate estimate for one rung, if it has one."""
    for record in reversed(ledger.events("gate")):
        payload = record.get("payload", {})
        if payload.get("rung") == rung.label and "estimate" in payload:
            return payload
    return None


def _trend_points(study: Study, ledger: Ledger, rung_index: int) -> tuple[TrendPoint, ...]:
    """Return the earlier non-confirm rung estimates that feed the trend test."""
    points: list[TrendPoint] = []
    for prior in study.ladder.rungs[:rung_index]:
        if prior.role == "confirm":
            continue
        payload = _gate_payload(ledger, prior)
        if payload is None:
            continue
        values = [payload.get(key) for key in ("estimate", "ci_low", "ci_high", "n_units", "unit_sd")]
        numbers = [float(value) for value in values if isinstance(value, (int, float))]
        if len(numbers) != len(values) or numbers[3] < 2 or numbers[4] < 0:
            continue
        points.append(
            TrendPoint(
                prior.scale,
                EffectEstimate(
                    estimate=numbers[0],
                    ci_low=numbers[1],
                    ci_high=numbers[2],
                    n_units=int(numbers[3]),
                    unit_sd=numbers[4],
                ),
            )
        )
    return tuple(points)


def _confirm_result(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, seeds_run: int) -> StudyResult:
    """Apply the confirm rung's paired t-test."""
    needed = required_sample_size(
        study.claim.smallest_effect,
        study.claim.expected_seed_sd * study.claim.sd_safety_margin,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )
    if needed > rung.seeds:
        reason = f"confirm power check needs {needed} seeds, cap is {rung.seeds}"
        append_gate(ledger, rung, "unaffordable", reason, estimate=estimate, seeds_run=seeds_run)
        return record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
    if estimate.ci_low > 0:
        append_gate(
            ledger, rung, "confirm", "confirm lower bound excludes zero", estimate=estimate, seeds_run=seeds_run
        )
        return record_verdict(study, ledger, Verdict.CONFIRMED, "confirm lower bound excludes zero")
    if estimate.ci_high < 0:
        append_gate(ledger, rung, "refute", "confirm upper bound is below zero", estimate=estimate, seeds_run=seeds_run)
        return record_verdict(study, ledger, Verdict.REFUTED, "confirm upper bound is below zero")
    append_gate(ledger, rung, "inconclusive", "confirm interval includes zero", estimate=estimate, seeds_run=seeds_run)
    return record_verdict(study, ledger, Verdict.INCONCLUSIVE, "confirm interval includes zero")


def _apply_decision(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    decision: GateDecision,
    estimate: EffectEstimate,
    violations: tuple[str, ...],
    seeds_run: int,
) -> StudyResult | None:
    """Append a gate decision and return its verdict when it is terminal."""
    append_gate(
        ledger,
        rung,
        decision.action.value,
        decision.reason,
        estimate=estimate,
        guard_violations=violations,
        seeds_run=seeds_run,
        required_seeds=decision.required_seeds,
    )
    if decision.verdict is None:
        return None
    return record_verdict(study, ledger, decision.verdict, decision.reason)


def _screen_result(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    rung_index: int,
    estimate: EffectEstimate,
    violations: tuple[str, ...],
    seeds_run: int,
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
        trend=_trend_points(study, ledger, rung_index),
    )
    return _apply_decision(study, ledger, rung, decision, estimate, violations, seeds_run)


def _confirm_with_guards(
    study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, violations: tuple[str, ...], seeds_run: int
) -> StudyResult:
    """Kill a confirm rung on a guard, otherwise run the paired t-test."""
    if violations:
        reason = "guard violated: " + "; ".join(violations)
        append_gate(ledger, rung, "kill", reason, estimate=estimate, guard_violations=violations, seeds_run=seeds_run)
        return record_verdict(study, ledger, Verdict.KILLED, reason)
    return _confirm_result(study, ledger, rung, estimate, seeds_run)


def apply_gate(
    study: Study, ledger: Ledger, rung: Rung, rung_index: int, *, seeds_run: int | None = None
) -> StudyResult | None:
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
    active_seeds = rung.seeds if seeds_run is None else seeds_run
    if rung.role == "confirm":
        return _confirm_with_guards(study, ledger, rung, estimate, violations, active_seeds)
    return _screen_result(study, ledger, rung, rung_index, estimate, violations, active_seeds)
