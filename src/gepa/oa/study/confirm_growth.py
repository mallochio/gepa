"""Confirming an effect and, for a growing claim, its slope.

A growing claim is CONFIRMED only when the paired t interval excludes zero and
the slope's interval lies entirely above zero. Each test spends alpha/2
one-sided, so their joint false-positive rate is at most alpha/2; requiring
both tests needs no multiple-comparison correction.

The slope is fitted on the development-split rungs only. The confirm rung is
measured on the held-out split, so using it as a slope point would read any
difference between the two splits as growth.

A CONFIRMED or REFUTED verdict also needs the per-seed differences not to be
skewed against it; see :mod:`gepa.oa.study.skew`.
"""

from __future__ import annotations

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gate_ledger import append_gate, trend_points
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.skew import observed_skew
from gepa.oa.study.spec import Study
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.trend import fit_trend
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


def _growth_verdict(study: Study, ledger: Ledger) -> tuple[Verdict, str] | None:
    """Return the growth verdict for a confirm test that excluded zero, from the development rungs' slope."""
    if study.ladder.effect_over_compute != "grows":
        return None
    points = trend_points(study, ledger, len(study.ladder.rungs) - 1)
    fit = fit_trend(points, confidence=1.0 - study.claim.alpha)
    if fit is None:
        return Verdict.INCONCLUSIVE, "the effect is real, but its growth could not be measured"
    confidence = f"{(1.0 - study.claim.alpha):.0%}"
    interval = f"slope {fit.slope:.4g}, {confidence} confidence interval [{fit.ci_low:.4g}, {fit.ci_high:.4g}]"
    if fit.ci_low > 0:
        return (
            Verdict.CONFIRMED,
            f"confirm lower bound excludes zero and the growth slope's lower bound does; {interval}",
        )
    return Verdict.INCONCLUSIVE, f"the effect is real, but it was not shown to grow with compute ({interval})"


def _test_verdict(study: Study, ledger: Ledger, estimate: EffectEstimate) -> tuple[Verdict, str]:
    """Return the paired t-test verdict, with the growth test for a growing claim."""
    if estimate.ci_low > 0:
        return _growth_verdict(study, ledger) or (Verdict.CONFIRMED, "confirm lower bound excludes zero")
    if estimate.ci_high < 0:
        return Verdict.REFUTED, "confirm upper bound is below zero"
    return Verdict.INCONCLUSIVE, "confirm interval includes zero"


def _skew_block(study: Study, ledger: Ledger, verdict: Verdict) -> str | None:
    """Return why a CONFIRMED or REFUTED verdict is withheld when the differences are skewed against it."""
    if study.claim.skew_check != "block" or verdict not in {Verdict.CONFIRMED, Verdict.REFUTED}:
        return None
    check = observed_skew(study, ledger)
    if check is None:
        return None
    confirming = verdict is Verdict.CONFIRMED
    if not (check.toward_harm if confirming else check.toward_benefit):
        return None
    side, tail = ("above", "worse") if confirming else ("below", "better")
    return (
        f"the confirm interval is {side} zero, but a few seeds did much {tail} than the rest "
        f"({check.numbers()}), and the paired t-test is unreliable for such data. "
        "Read the per-seed differences; a new study needs many more seeds, or set Claim(skew_check='warn') "
        "to keep the t-test verdict and report the skew"
    )


def confirm_result(study: Study, ledger: Ledger, rung: Rung, estimate: EffectEstimate, seeds_run: int) -> StudyResult:
    """Apply the confirm power check, paired t-test, growth test, and skew check."""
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
    verdict, reason = _test_verdict(study, ledger, estimate)
    blocked = _skew_block(study, ledger, verdict)
    if blocked is not None:
        verdict, reason = Verdict.INCONCLUSIVE, blocked
    return _record_terminal(study, ledger, rung, estimate, verdict, reason, seeds_run)
