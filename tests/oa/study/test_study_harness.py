"""Tests for the Monte Carlo study harness."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from gepa.oa.study.gates import EffectType, GateConfig
from gepa.oa.study.harness import (
    GROWS_SURVIVAL_TARGET,
    SCREENING_KILL_TARGET,
    RateResult,
    StudySet,
    analytic_rates,
    default_rate_specs,
    default_study_set,
    format_setup,
    format_table,
    run_all,
    wilson_interval,
)
from gepa.oa.study.synthetic import Rung, SyntheticEffect
from gepa.oa.study.synthetic_study import SimulatedStudy


def test_wilson_interval_matches_known_values() -> None:
    lower, upper = wilson_interval(0, 10)
    assert lower == pytest.approx(0.0)
    assert upper == pytest.approx(0.2775, abs=0.0001)

    lower, upper = wilson_interval(10, 10)
    assert lower == pytest.approx(0.7225, abs=0.0001)
    assert upper == pytest.approx(1.0)

    lower, upper = wilson_interval(5, 10)
    assert lower == pytest.approx(0.2366, abs=0.0001)
    assert upper == pytest.approx(0.7634, abs=0.0001)


def test_rate_result_direction_controls_pass_fail() -> None:
    at_most = RateResult(
        name="false positive",
        estimate=0.03,
        mc_low=0.01,
        mc_high=0.04,
        target=0.05,
        direction="at_most",
        analytic=0.02,
        successes=3,
        trials=100,
    )
    assert at_most.passed
    assert at_most.mc_passed

    at_least = RateResult(
        name="power",
        estimate=0.85,
        mc_low=0.81,
        mc_high=0.89,
        target=0.8,
        direction="at_least",
        analytic=0.84,
        successes=85,
        trials=100,
    )
    assert at_least.passed
    assert at_least.mc_passed

    missed = RateResult(
        name="missed power",
        estimate=0.75,
        mc_low=0.70,
        mc_high=0.80,
        target=0.8,
        direction="at_least",
        analytic=0.78,
        successes=75,
        trials=100,
    )
    assert not missed.passed
    assert not missed.mc_passed


def test_analytic_rates_are_a_probability_distribution() -> None:
    studies = default_study_set()

    for study in (studies.null, studies.constant_at_smallest_effect, studies.grows_at_smallest_effect):
        rates = analytic_rates(study)
        assert rates["confirmed"] + rates["killed"] + rates["inconclusive"] == pytest.approx(1.0)
        assert 0.0 <= rates["survived_first_rung"] <= 1.0


def test_analytic_grows_survival_is_high_at_the_first_rung() -> None:
    rates = analytic_rates(default_study_set().grows_at_smallest_effect)

    assert rates["survived_first_rung"] >= GROWS_SURVIVAL_TARGET
    assert rates["confirmed"] >= 0.8


def test_analytic_constant_effect_meets_the_power_target() -> None:
    rates = analytic_rates(default_study_set().constant_at_smallest_effect)

    assert rates["confirmed"] >= 0.8
    assert rates["killed"] <= SCREENING_KILL_TARGET


def _tiny_study_set() -> StudySet:
    rung = Rung(label="only", scale=1.0, examples=40, seeds=8, cost=1.0)
    config = GateConfig(smallest_effect=0.5)
    common = {
        "reference_scale": 1.0,
        "item_sd": 1.0,
        "seed_sd": 0.0,
    }
    return StudySet(
        null=SimulatedStudy(
            effect=SyntheticEffect(effect_type=EffectType.CONSTANT, magnitude=0.0, **common),
            rungs=(rung,),
            config=config,
        ),
        constant_at_smallest_effect=SimulatedStudy(
            effect=SyntheticEffect(effect_type=EffectType.CONSTANT, magnitude=0.5, **common),
            rungs=(rung,),
            config=config,
        ),
        grows_at_smallest_effect=SimulatedStudy(
            effect=SyntheticEffect(effect_type=EffectType.GROWS, magnitude=0.5, **common),
            rungs=(rung,),
            config=config,
        ),
    )


def test_run_all_is_reproducible_and_returns_every_rate() -> None:
    studies = _tiny_study_set()
    first = run_all(reps=20, bootstrap_resamples=20, seed=11, studies=studies)
    second = run_all(reps=20, bootstrap_resamples=20, seed=11, studies=studies)

    assert len(first) == 4
    assert [asdict(result) for result in first] == [asdict(result) for result in second]
    for result in first:
        assert 0.0 <= result.estimate <= 1.0
        assert result.mc_low <= result.estimate <= result.mc_high
        assert result.trials == 20


def test_rate_specs_cover_the_requested_targets() -> None:
    studies = default_study_set()
    specs = default_rate_specs(studies)

    assert [spec.direction for spec in specs] == ["at_most", "at_least", "at_most", "at_least"]
    assert [spec.target for spec in specs] == [
        studies.null.config.alpha,
        studies.constant_at_smallest_effect.config.target_power,
        SCREENING_KILL_TARGET,
        GROWS_SURVIVAL_TARGET,
    ]


def test_formatting_includes_every_rate_and_target() -> None:
    studies = default_study_set()
    results = run_all(reps=10, bootstrap_resamples=10, seed=3, studies=studies)

    table = format_table(results)
    setup = format_setup(reps=10, bootstrap_resamples=10, seed=3, studies=studies)

    for result in results:
        assert result.name in table
    assert "95% MC interval" in table
    assert "screen(scale=1, n=75, clusters=15)" in setup
    assert "alpha=0.05" in setup
