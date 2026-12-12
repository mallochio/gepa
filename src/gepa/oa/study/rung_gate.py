"""Rung-level gate application for a study ladder."""

from __future__ import annotations

import statistics
from dataclasses import replace
from typing import Sequence

from gepa.oa.study.confirm_growth import _confirm_result
from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gate_ledger import _append_gate, trend_points
from gepa.oa.study.gates import EffectType, GateConfig, GateDecision, Verdict, decide_gate
from gepa.oa.study.item_interval import SEEDS_AND_ITEMS, rung_item_interval
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.pairs import by_arm, counted_metrics, counted_payloads, pair_seeds
from gepa.oa.study.spec import Study
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.t_test import paired_t_test
from gepa.oa.study.verdict import StudyResult, _record_verdict


def guard_violations(study: Study, ledger: Ledger, rung: Rung) -> tuple[str, ...]:
    """Return guard failures for the counted seed pairs at a rung."""
    indexed = by_arm(counted_payloads(ledger, rung))
    seeds = pair_seeds(study, rung, indexed)
    violations: list[str] = []
    for guard in study.claim.guards:
        diffs = [
            indexed[(study.treatment.name, seed)][guard.name] - indexed[(study.baseline.name, seed)][guard.name]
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


def _first_screen_estimate(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> EffectEstimate:
    """Return the estimate a first screen is gated on.

    When the claim covers seeds and items, the upper bound that can kill the study also counts the choice of
    development items, so an unlucky item sample does not kill a real effect.
    """
    if study.claim.covers != SEEDS_AND_ITEMS:
        return estimate
    interval = rung_item_interval(study, ledger, rung)
    if interval is None:
        return estimate
    return replace(estimate, ci_high=max(estimate.ci_high, interval.ci_high))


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
    _append_gate(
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
    return _record_verdict(study, ledger, decision.verdict, decision.reason)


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
        _first_screen_estimate(study, ledger, rung, estimate) if rung_index == 0 else estimate,
        scale=rung.scale,
        config=_gate_config(study, rung),
        design_sd=study.claim.expected_seed_sd,
        has_next_rung=next_rung is not None,
        next_rung_affordable=next_rung is not None and _budget_after(study, ledger, next_rung),
        first_screen=rung_index == 0,
        guard_violations=violations,
        trend=trend_points(study, ledger, rung_index),
    )
    return _apply_decision(study, ledger, rung, decision, estimate, violations, seeds_run)


def _confirm_with_guards(
    study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, violations: tuple[str, ...], seeds_run: int
) -> StudyResult:
    """Kill a confirm rung on a guard, otherwise run the paired t-test."""
    if violations:
        reason = "guard violated: " + "; ".join(violations)
        _append_gate(ledger, rung, "kill", reason, estimate=estimate, guard_violations=violations, seeds_run=seeds_run)
        return _record_verdict(study, ledger, Verdict.KILLED, reason)
    return _confirm_result(study, ledger, rung, estimate, seeds_run)


def _apply_gate(
    study: Study, ledger: Ledger, rung: Rung, rung_index: int, *, seeds_run: int | None = None
) -> StudyResult | None:
    """Apply the rung's gate and return a terminal result, if any."""
    try:
        baseline, treatment = counted_metrics(study, ledger, rung)
    except KeyError:
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, f"{study.claim.metric} missing from a run")
    except ValueError as exc:
        _append_gate(ledger, rung, "unaffordable", str(exc))
        return _record_verdict(study, ledger, Verdict.UNAFFORDABLE, str(exc))
    estimate = analysis(study, baseline, treatment)
    violations = guard_violations(study, ledger, rung)
    active_seeds = rung.seeds if seeds_run is None else seeds_run
    if rung.role == "confirm":
        return _confirm_with_guards(study, ledger, rung, estimate, violations, active_seeds)
    return _screen_result(study, ledger, rung, rung_index, estimate, violations, active_seeds)
