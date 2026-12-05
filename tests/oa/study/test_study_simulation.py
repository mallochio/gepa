"""Tests for the full screen/scale/confirm simulation harness."""

from __future__ import annotations

import random
from dataclasses import asdict

import pytest

from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import (
    DEFAULT_MIN_EFFECT,
    GROWS_SURVIVAL_TARGET,
    SCREEN_KILL_TARGET,
    ScreenConfirmStudy,
    ScreenKillScope,
    SimulationConfig,
    SimulationVerdict,
    analytic_rates,
    default_ladder,
    effect_for_sd_ratio,
    format_table,
    run_grid,
)
from gepa.oa.study.synthetic import Rung, SyntheticEvaluator


def test_default_ladder_is_six_six_six() -> None:
    ladder = default_ladder()

    assert [rung.role for rung in ladder] == ["screen", "scale", "confirm"]
    assert all(rung.n_clusters == 6 for rung in ladder)
    assert [rung.cost for rung in ladder] == [6.0, 48.0, 48.0]
    assert sum(rung.cost for rung in ladder) == 102.0


def test_effect_for_sd_ratio_matches_the_declared_per_seed_sd() -> None:
    for ratio in (0.25, 0.80, 2.00):
        for effect_type in (EffectType.CONSTANT, EffectType.GROWS):
            effect = effect_for_sd_ratio(ratio, effect_type)
            evaluator = SyntheticEvaluator(effect)

            for rung in default_ladder():
                assert evaluator.design_sd(rung) == pytest.approx(ratio * DEFAULT_MIN_EFFECT)


def test_high_effect_low_noise_confirms_on_the_confirm_rung() -> None:
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT)
    study = ScreenConfirmStudy(effect=effect, rungs=default_ladder(), config=SimulationConfig())

    outcome = study.run(random.Random(0), bootstrap_resamples=100)

    assert outcome.verdict is SimulationVerdict.CONFIRMED
    assert outcome.stage == "confirm"
    assert outcome.survived_first_rung
    assert not outcome.power_stopped


def test_grows_survives_the_first_rung_even_at_high_noise() -> None:
    effect = effect_for_sd_ratio(2.0, EffectType.GROWS)
    study = ScreenConfirmStudy(effect=effect, rungs=default_ladder(), config=SimulationConfig())

    outcome = study.run(random.Random(0), bootstrap_resamples=100)

    assert outcome.survived_first_rung
    assert outcome.verdict is SimulationVerdict.UNAFFORDABLE


def test_power_check_stops_a_high_noise_study_before_the_confirm() -> None:
    effect = effect_for_sd_ratio(1.0, EffectType.CONSTANT, magnitude=0.2)
    study = ScreenConfirmStudy(effect=effect, rungs=default_ladder(), config=SimulationConfig())

    outcome = study.run(random.Random(0), bootstrap_resamples=100)

    assert outcome.verdict is SimulationVerdict.UNAFFORDABLE
    assert outcome.stage == "power"
    assert outcome.power_stopped


def test_power_check_allows_080_and_stops_085() -> None:
    config = SimulationConfig()
    ladder = default_ladder()

    at_boundary = ScreenConfirmStudy(
        effect=effect_for_sd_ratio(0.80, EffectType.CONSTANT, magnitude=0.2),
        rungs=ladder,
        config=config,
    ).run(random.Random(0), bootstrap_resamples=100)
    above_boundary = ScreenConfirmStudy(
        effect=effect_for_sd_ratio(0.85, EffectType.CONSTANT, magnitude=0.2),
        rungs=ladder,
        config=config,
    ).run(random.Random(0), bootstrap_resamples=100)

    assert not at_boundary.power_stopped
    assert above_boundary.power_stopped


def test_analytic_rates_are_bounded_and_grows_survival_is_structural() -> None:
    effect = effect_for_sd_ratio(0.80, EffectType.CONSTANT)
    rates = analytic_rates(effect, default_ladder(), SimulationConfig())

    for value in asdict(rates).values():
        assert 0.0 <= value <= 1.0
    assert rates.grows_survival == 1.0
    assert rates.false_confirmed < rates.power


def test_all_screens_scope_increases_the_analytic_screen_kill_rate() -> None:
    effect = effect_for_sd_ratio(0.80, EffectType.CONSTANT)
    ladder = default_ladder()
    first = analytic_rates(effect, ladder, SimulationConfig())
    all_screens = analytic_rates(effect, ladder, SimulationConfig(screen_kill_scope=ScreenKillScope.ALL))

    assert all_screens.screen_kill > first.screen_kill


def test_grid_is_reproducible_and_reports_every_rate() -> None:
    first = run_grid(reps=5, bootstrap_resamples=10, seed=4, sd_ratios=(0.50, 0.80, 1.00))
    second = run_grid(reps=5, bootstrap_resamples=10, seed=4, sd_ratios=(0.50, 0.80, 1.00))

    assert [row.as_dict() for row in first] == [row.as_dict() for row in second]
    assert len(first) == 3
    for row in first:
        for rate in (row.false_confirmed, row.power, row.screen_kill, row.grows_survival, row.unaffordable):
            assert rate.mc_low <= rate.estimate <= rate.mc_high
            assert rate.trials == 5
    assert first[-1].power.result == "N/A"
    assert first[-1].unaffordable.result == "N/A"


def test_table_names_the_targets_and_the_power_check_boundary() -> None:
    rows = run_grid(reps=5, bootstrap_resamples=10, seed=3, sd_ratios=(0.25, 1.00))

    table = format_table(rows)

    assert "false CONFIRMED" in table
    assert "screen KILL" in table
    assert "survives rung 1" in table
    assert "UNAFFORDABLE" in table
    assert f"<= {SCREEN_KILL_TARGET:.0%}" in table
    assert f">= {GROWS_SURVIVAL_TARGET:.0%}" in table
    assert "N/A" in table


def test_rung_role_is_validated() -> None:
    with pytest.raises(ValueError, match="role"):
        Rung(label="bad", scale=1.0, n_items=10, n_clusters=2, cost=1.0, role="gate")
