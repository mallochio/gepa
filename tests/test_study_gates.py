"""Tests for the study rung gates."""

from __future__ import annotations

import pytest

from gepa.oa.study.gates import (
    EffectType,
    GateAction,
    GateConfig,
    Verdict,
    decide_gate,
    expected_effect,
)
from gepa.oa.study.stats import EffectEstimate


def _estimate(estimate: float, ci_low: float, ci_high: float, n_units: int = 80) -> EffectEstimate:
    return EffectEstimate(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        n_units=n_units,
        unit_sd=0.3,
    )


def _decide(
    analysis: EffectEstimate,
    *,
    scale: float = 16.0,
    effect_type: EffectType = EffectType.CONSTANT,
    design_sd: float = 0.3,
    has_next_rung: bool = True,
    next_rung_affordable: bool = True,
    config: GateConfig | None = None,
):
    return decide_gate(
        analysis,
        scale=scale,
        config=config or GateConfig(min_effect=0.1),
        effect_type=effect_type,
        reference_scale=16.0,
        growth_exponent=0.5,
        design_sd=design_sd,
        has_next_rung=has_next_rung,
        next_rung_affordable=next_rung_affordable,
    )


def test_promotes_when_signal_is_clear_and_rung_is_powered() -> None:
    decision = _decide(_estimate(estimate=0.08, ci_low=0.02, ci_high=0.15))

    assert decision.action is GateAction.PROMOTE
    assert decision.verdict is Verdict.CONFIRMED
    assert decision.power == pytest.approx(0.846, abs=0.001)
    assert "excludes zero" in decision.reason


def test_significant_but_underpowered_rung_extends_instead_of_promoting() -> None:
    decision = _decide(_estimate(estimate=0.08, ci_low=0.02, ci_high=0.15, n_units=15))

    assert decision.action is GateAction.EXTEND
    assert decision.verdict is None
    assert decision.power < 0.8
    assert "underpowered" in decision.reason or "design power" in decision.reason


def test_underpowered_signal_on_the_last_rung_is_inconclusive() -> None:
    decision = _decide(
        _estimate(estimate=0.08, ci_low=0.02, ci_high=0.15, n_units=15),
        has_next_rung=False,
    )

    assert decision.action is GateAction.UNAFFORDABLE
    assert decision.verdict is Verdict.INCONCLUSIVE
    assert "ladder exhausted" in decision.reason


def test_kills_when_upper_bound_is_below_futility_threshold() -> None:
    decision = _decide(_estimate(estimate=0.0, ci_low=-0.1, ci_high=0.03))

    assert decision.action is GateAction.KILL
    assert decision.verdict is Verdict.FAILED
    assert decision.futility_threshold == pytest.approx(0.05)
    assert "below futility threshold" in decision.reason


def test_grows_effect_uses_a_scale_adjusted_futility_threshold() -> None:
    # At scale 1 with a reference scale of 16 and exponent 0.5, the expected
    # effect is 0.025 and the threshold is 0.0125. The upper bound 0.02 would
    # be below the constant-effect threshold (0.05) and would kill the claim;
    # the grows-aware gate must extend instead.
    decision = _decide(
        _estimate(estimate=0.0, ci_low=-0.01, ci_high=0.02, n_units=10),
        scale=1.0,
        effect_type=EffectType.GROWS,
        design_sd=0.4,
    )

    assert decision.expected_effect == pytest.approx(0.025)
    assert decision.futility_threshold == pytest.approx(0.0125)
    assert decision.action is GateAction.EXTEND


def test_grows_effect_at_reference_scale_uses_the_full_threshold() -> None:
    decision = _decide(
        _estimate(estimate=0.0, ci_low=-0.01, ci_high=0.04),
        scale=16.0,
        effect_type=EffectType.GROWS,
    )

    assert decision.expected_effect == pytest.approx(0.1)
    assert decision.futility_threshold == pytest.approx(0.05)
    assert decision.action is GateAction.KILL


def test_constant_effect_threshold_does_not_shrink_at_small_scales() -> None:
    decision = _decide(
        _estimate(estimate=0.0, ci_low=-0.01, ci_high=0.04),
        scale=1.0,
        effect_type=EffectType.CONSTANT,
    )

    assert decision.expected_effect == pytest.approx(0.1)
    assert decision.futility_threshold == pytest.approx(0.05)
    assert decision.action is GateAction.KILL


def test_unaffordable_next_rung_stops_with_inconclusive_verdict() -> None:
    decision = _decide(
        _estimate(estimate=0.0, ci_low=-0.1, ci_high=0.1),
        next_rung_affordable=False,
    )

    assert decision.action is GateAction.UNAFFORDABLE
    assert decision.verdict is Verdict.INCONCLUSIVE
    assert "exceeds budget" in decision.reason


def test_expected_effect_follows_the_grows_power_law() -> None:
    assert expected_effect(EffectType.CONSTANT, 0.1, 1.0, 16.0, 0.5) == pytest.approx(0.1)
    assert expected_effect(EffectType.GROWS, 0.1, 4.0, 16.0, 0.5) == pytest.approx(0.05)
    assert expected_effect(EffectType.GROWS, 0.1, 16.0, 16.0, 0.5) == pytest.approx(0.1)


def test_invalid_gate_configs_are_rejected() -> None:
    with pytest.raises(ValueError, match="min_effect must be positive"):
        GateConfig(min_effect=0.0)
    with pytest.raises(ValueError, match="futility_fraction"):
        GateConfig(min_effect=0.1, futility_fraction=1.0)


def test_gate_rejects_non_positive_design_sd() -> None:
    with pytest.raises(ValueError, match="design_sd must be positive"):
        _decide(_estimate(estimate=0.0, ci_low=-0.1, ci_high=0.1), design_sd=0.0)
