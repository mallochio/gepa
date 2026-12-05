"""Tests for the growing-effect slope rule, checks, and registration."""

from __future__ import annotations

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    Ladder,
    Rung,
    Split,
    Splits,
    Study,
    TrendPoint,
    check_study,
    fit_trend,
    growth_power,
)
from gepa.oa.study.gates import EffectType, GateAction, GateConfig, GateDecision, Verdict, decide_gate
from gepa.oa.study.stats import EffectEstimate


def _estimate(estimate: float, n: int = 10, sd: float = 0.03) -> EffectEstimate:
    return EffectEstimate(estimate=estimate, ci_low=estimate - 0.03, ci_high=estimate + 0.03, n_units=n, unit_sd=sd)


def _gate(
    current: float,
    prior: float | None,
    *,
    effect_type: EffectType = EffectType.GROWS,
    first_screen: bool = False,
) -> GateDecision:
    trend = () if prior is None else (TrendPoint(1.0, _estimate(prior)),)
    config = GateConfig(
        smallest_effect=0.1,
        max_seeds=100,
        effect_type=effect_type,
        reference_scale=4.0,
        growth_exponent=0.5,
    )
    return decide_gate(
        _estimate(current),
        scale=2.0,
        config=config,
        design_sd=0.05,
        has_next_rung=True,
        next_rung_affordable=True,
        first_screen=first_screen,
        trend=trend,
    )


def _ladder(*, effect_over_compute: str = "grows", caps: tuple[int | None, ...] = (2, 2, 2)) -> Ladder:
    return Ladder(
        rungs=(
            Rung("screen", 1.0, 40, 2, 1.0, "screen", caps[0]),
            Rung("scale", 2.0, 40, 2, 2.0, "scale", caps[1]),
            Rung("confirm", 4.0, 40, 2, 4.0, "confirm", caps[2]),
        ),
        effect_over_compute=effect_over_compute,
        budget=20.0,
    )


def _study(ladder: Ladder) -> Study:
    return Study(
        name="trend",
        hypothesis="The effect grows with compute.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=lambda candidate, context: {"score": 0.0},
        splits=Splits(Split("dev", tuple(range(10))), Split("held-out", tuple(range(10, 20)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
        ladder=ladder,
    )


def test_fit_trend_recovers_a_rising_slope() -> None:
    points = (
        TrendPoint(1.0, _estimate(0.05)),
        TrendPoint(2.0, _estimate(0.0707)),
        TrendPoint(4.0, _estimate(0.1)),
    )

    fit = fit_trend(points)

    assert fit is not None
    assert fit.rungs == 3
    assert fit.slope > 0
    assert fit.ci_low > 0


def test_fit_trend_needs_two_different_scales_and_positive_errors() -> None:
    assert fit_trend((TrendPoint(1.0, _estimate(0.1)),)) is None
    assert fit_trend((TrendPoint(1.0, _estimate(0.1)), TrendPoint(1.0, _estimate(0.2)))) is None
    assert fit_trend((TrendPoint(1.0, _estimate(0.1, sd=0.0)), TrendPoint(2.0, _estimate(0.2, sd=0.0)))) is None


def test_grows_later_screen_kills_a_confident_shrink() -> None:
    decision = _gate(0.01, 0.2)

    assert decision.action is GateAction.KILL
    assert decision.verdict is Verdict.KILLED
    assert "growing-effect trend" in decision.reason


def test_grows_later_screen_promotes_a_rising_trend() -> None:
    decision = _gate(0.1, 0.05)

    assert decision.action is GateAction.PROMOTE


def test_grows_first_screen_ignores_the_trend() -> None:
    decision = _gate(0.05, 0.2, first_screen=True)

    assert decision.action is GateAction.PROMOTE


def test_constant_later_screen_keeps_its_previous_decision() -> None:
    decision = _gate(0.01, 0.2, effect_type=EffectType.CONSTANT)

    assert decision.action is GateAction.PROMOTE
    assert "growing-effect trend" not in decision.reason


def test_grows_ladder_needs_two_preconfirm_scales() -> None:
    with pytest.raises(ValueError, match="at least two rungs at different compute"):
        Ladder(
            rungs=(Rung("screen", 1.0, 20, 2, 1.0, "screen"), Rung("confirm", 4.0, 20, 2, 4.0, "confirm")),
            effect_over_compute="grows",
        )
    with pytest.raises(ValueError, match="different compute scales"):
        Ladder(
            rungs=(
                Rung("screen", 1.0, 20, 2, 1.0, "screen"),
                Rung("scale", 1.0, 20, 2, 2.0, "scale"),
                Rung("confirm", 4.0, 20, 2, 4.0, "confirm"),
            ),
            effect_over_compute="grows",
        )


def test_grows_check_states_what_the_plan_needs() -> None:
    text = str(check_study(_study(_ladder()), pilot=False))

    assert "grows with compute" in text
    assert "at least two rungs at different compute before the confirm rung" in text
    assert "slope" in text and "confidence interval" in text
    assert "upper bound is at or below 0" in text
    assert "growth test" in text and "power about" in text
    assert "CONFIRMED needs the confirm interval above 0" in text
    assert "the slope uses the development rungs only" in text
    assert "add a scale rung at 4, the confirm rung's scale" in text
    assert "growth test  2 development rungs" in text
    assert 'effect_over_compute="constant"' in text


def test_growth_power_reports_the_slope_and_the_seeds_it_needs() -> None:
    effects = [0.05, 0.1 * (2.0 / 4.0) ** 0.5, 0.1]
    power = growth_power(effects, [1.0, 2.0, 4.0], 10, 0.05)

    assert power is not None
    assert power.rungs == 3
    assert power.slope > 0
    assert 0.45 < power.power < 0.55
    assert power.required_seeds == 18


def test_rung_seed_cap_defaults_and_validates() -> None:
    rung = Rung("screen", 1.0, 20, 2, 1.0, "screen")

    assert rung.cap == 2
    assert rung.full_cost == 1.0
    with pytest.raises(ValueError, match="must be at least seeds"):
        Rung("screen", 1.0, 20, 4, 1.0, "screen", 2)
    with pytest.raises(ValueError, match="divisible by the seed cap"):
        Rung("screen", 1.0, 20, 2, 1.0, "screen", 3)


def test_confirm_rung_cannot_extend() -> None:
    with pytest.raises(ValueError, match="confirm rung runs its full seed count"):
        _ladder(caps=(2, 2, 4))


def test_an_unset_seed_cap_does_not_change_the_spec_hash() -> None:
    implicit = _study(_ladder())
    explicit = _study(_ladder(caps=(2, 2, 2)))

    assert implicit.spec_hash() == explicit.spec_hash()


def test_check_worst_case_uses_caps_and_scaled_cost() -> None:
    text = str(check_study(_study(_ladder(caps=(8, 4, 2))), pilot=False))

    assert "2->8 seeds" in text
    assert "worst case   28 evaluations, cost 12" in text
    assert "best case    4 evaluations, cost 1" in text
    assert "extensions" in text
