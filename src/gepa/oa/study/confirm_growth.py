"""Confirming an effect and, for a growing claim, its slope.

A growing claim is CONFIRMED only when the paired t interval excludes zero and
the slope's interval lies entirely above zero. Each test spends alpha/2
one-sided, so their joint false-positive rate is at most alpha/2; requiring
both tests needs no multiple-comparison correction.
"""

from __future__ import annotations

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gate_ledger import append_gate, trend_points
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.spec import Study
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.trend import TrendFit, TrendPoint, fit_trend
from gepa.oa.study.verdict import StudyResult, record_verdict

_TERMINAL_ACTIONS = {
    Verdict.CONFIRMED: "confirm",
    Verdict.REFUTED: "refute",
    Verdict.INCONCLUSIVE: "inconclusive",
    Verdict.KILLED: "kill",
}


def _record_terminal(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    estimate: EffectEstimate,
    verdict: Verdict,
    reason: str,
    seeds_run: int,
) -> StudyResult:
    """Append a terminal confirm decision and record its verdict."""
    append_gate(ledger, rung, _TERMINAL_ACTIONS[verdict], reason, estimate=estimate, seeds_run=seeds_run)
    return record_verdict(study, ledger, verdict, reason)


def _confirm_growth(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> TrendFit | None:
    """Fit the growth slope with the confirm rung included as one more point."""
    prior = trend_points(study, ledger, len(study.ladder.rungs) - 1)
    return fit_trend([*prior, TrendPoint(rung.scale, estimate)], confidence=1.0 - study.claim.alpha)


def _growth_verdict(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate) -> tuple[Verdict, str] | None:
    """Return the growth verdict for a confirm test that excluded zero."""
    if study.ladder.effect_over_compute != "grows":
        return None
    fit = _confirm_growth(study, ledger, rung, estimate)
    if fit is None:
        return Verdict.INCONCLUSIVE, "the effect is real, but its growth could not be measured"
    confidence = f"{(1.0 - study.claim.alpha):.0%}"
    interval = f"slope {fit.slope:.4g}, {confidence} confidence interval [{fit.ci_low:.4g}, {fit.ci_high:.4g}]"
    if fit.ci_low > 0:
        return (
            Verdict.CONFIRMED,
            f"confirm lower bound excludes zero and the growth slope's lower bound does; {interval}",
        )
    if fit.ci_high <= 0:
        return Verdict.KILLED, f"growing-effect trend: {interval} has an upper bound at or below 0"
    return Verdict.INCONCLUSIVE, f"the effect is real, but it was not shown to grow with compute ({interval})"


def confirm_result(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, seeds_run: int) -> StudyResult:
    """Apply the confirm power check, paired t-test, and growth test."""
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
        growth = _growth_verdict(study, ledger, rung, estimate)
        if growth is not None:
            return _record_terminal(study, ledger, rung, estimate, *growth, seeds_run)
        return _record_terminal(
            study, ledger, rung, estimate, Verdict.CONFIRMED, "confirm lower bound excludes zero", seeds_run
        )
    if estimate.ci_high < 0:
        return _record_terminal(
            study, ledger, rung, estimate, Verdict.REFUTED, "confirm upper bound is below zero", seeds_run
        )
    return _record_terminal(
        study, ledger, rung, estimate, Verdict.INCONCLUSIVE, "confirm interval includes zero", seeds_run
    )
