"""Tests for the single rung gate implementation."""

from __future__ import annotations

import pytest

from dataclasses import replace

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
    return EffectEstimate(estimate=estimate, ci_low=ci_low, ci_high=ci_high, n_units=n_units, unit_sd=0.3)


def _decide(
    analysis: EffectEstimate,
    *,
    scale: float = 16.0,
    effect_type: EffectType = EffectType.CONSTANT,
    design_sd: float = 0.3,
    has_next_rung: bool = True,
    next_rung_affordable: bool = True,
    first_screen: bool = False,
    config: GateConfig | None = None,
    guard_violations: tuple[str, ...] = (),
):
    active = replace(
        config or GateConfig(smallest_effect=0.1, max_seeds=100),
        effect_type=effect_type,
        reference_scale=16.0,
        growth_exponent=0.5,
    )
    return decide_gate(
        analysis,
        scale=scale,
        config=active,
        design_sd=design_sd,
        has_next_rung=has_next_rung,
        next_rung_affordable=next_rung_affordable,
        first_screen=first_screen,
        guard_violations=guard_violations,
    )


def test_promotes_a_powered_later_screen() -> None:
    decision = _decide(_estimate(estimate=0.08, ci_low=0.02, ci_high=0.15))

    assert decision.action is GateAction.PROMOTE
    assert decision.verdict is None
    assert decision.power == pytest.approx(0.810, abs=0.001)


def test_first_screen_promotes_a_positive_signal_below_design_power() -> None:
    decision = _decide(_estimate(estimate=0.08, ci_low=0.02, ci_high=0.15, n_units=15), first_screen=True)

    assert decision.action is GateAction.PROMOTE
    assert decision.verdict is None
    assert decision.power < 0.8


def test_underpowered_later_screen_extends_instead_of_promoting() -> None:
    decision = _decide(_estimate(estimate=0.08, ci_low=0.02, ci_high=0.15, n_units=15))

    assert decision.action is GateAction.EXTEND
    assert decision.verdict is None
    assert "design power" in decision.reason


def test_underpowered_signal_on_the_last_rung_is_unaffordable() -> None:
    decision = _decide(
        _estimate(estimate=0.08, ci_low=0.02, ci_high=0.15, n_units=15),
        has_next_rung=False,
    )

    assert decision.action is GateAction.UNAFFORDABLE
    assert decision.verdict is Verdict.UNAFFORDABLE
    assert "ladder exhausted" in decision.reason


def test_first_screen_kills_when_upper_bound_is_below_smallest_effect() -> None:
    decision = _decide(_estimate(estimate=0.0, ci_low=-0.1, ci_high=0.03), first_screen=True)

    assert decision.action is GateAction.KILL
    assert decision.verdict is Verdict.KILLED
    assert "below smallest_effect" in decision.reason


@pytest.mark.parametrize("first_screen", [True, False])
def test_a_screen_that_measures_no_gain_is_unpromising_not_unaffordable(first_screen: bool) -> None:
    decision = _decide(_estimate(estimate=-0.01, ci_low=-0.2, ci_high=0.2), first_screen=first_screen)

    assert decision.action is GateAction.UNPROMISING
    assert decision.verdict is Verdict.UNPROMISING
    assert "measured no gain (effect -0.01)" in decision.reason
    assert "not a refutation" in decision.reason


def test_later_screen_does_not_kill_for_a_small_effect() -> None:
    decision = _decide(_estimate(estimate=0.08, ci_low=0.02, ci_high=0.09), first_screen=False)

    assert decision.action is GateAction.PROMOTE


def test_guard_violation_kills_at_any_rung() -> None:
    decision = _decide(
        _estimate(estimate=0.08, ci_low=0.02, ci_high=0.15),
        guard_violations=("macro_f1: 0.03 worse than allowed 0.01",),
    )

    assert decision.action is GateAction.KILL
    assert decision.verdict is Verdict.KILLED
    assert "guard violated" in decision.reason


def test_grows_first_screen_does_not_kill_for_a_small_effect() -> None:
    decision = _decide(
        _estimate(estimate=0.01, ci_low=-0.01, ci_high=0.02, n_units=10),
        scale=1.0,
        effect_type=EffectType.GROWS,
        design_sd=0.4,
        first_screen=True,
        config=GateConfig(smallest_effect=0.1, max_seeds=5000),
    )

    assert decision.expected_effect == pytest.approx(0.025)
    assert decision.action is GateAction.PROMOTE


def test_constant_first_screen_uses_the_full_smallest_effect() -> None:
    decision = _decide(
        _estimate(estimate=0.0, ci_low=-0.01, ci_high=0.04),
        scale=1.0,
        effect_type=EffectType.CONSTANT,
        first_screen=True,
    )

    assert decision.expected_effect == pytest.approx(0.1)
    assert decision.action is GateAction.KILL


def test_unaffordable_next_rung_stops_with_unaffordable_verdict() -> None:
    decision = _decide(
        _estimate(estimate=0.08, ci_low=-0.1, ci_high=0.1, n_units=15),
        next_rung_affordable=False,
    )

    assert decision.action is GateAction.UNAFFORDABLE
    assert decision.verdict is Verdict.UNAFFORDABLE
    assert "exceeds budget" in decision.reason


def test_expected_effect_follows_the_grows_power_law() -> None:
    assert expected_effect(EffectType.CONSTANT, 0.1, 1.0, 16.0, 0.5) == pytest.approx(0.1)
    assert expected_effect(EffectType.GROWS, 0.1, 4.0, 16.0, 0.5) == pytest.approx(0.05)
    assert expected_effect(EffectType.GROWS, 0.1, 16.0, 16.0, 0.5) == pytest.approx(0.1)


def test_invalid_gate_configs_are_rejected() -> None:
    with pytest.raises(ValueError, match="smallest_effect must be positive"):
        GateConfig(smallest_effect=0.0)
    with pytest.raises(ValueError, match="futility_fraction"):
        GateConfig(smallest_effect=0.1, futility_fraction=1.0)


def test_gate_rejects_non_positive_design_sd() -> None:
    with pytest.raises(ValueError, match="design_sd must be positive"):
        _decide(_estimate(estimate=0.0, ci_low=-0.1, ci_high=0.1), design_sd=0.0)
