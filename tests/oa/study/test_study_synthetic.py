"""Tests for the item-level synthetic evaluator."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from gepa.oa.study.gates import EffectType
from gepa.oa.study.synthetic import (
    Rung,
    SyntheticEffect,
    SyntheticEvaluator,
    analyze_sample,
)


def _effect(**overrides) -> SyntheticEffect:
    values = {
        "effect_type": EffectType.CONSTANT,
        "magnitude": 0.1,
        "reference_scale": 16.0,
        "growth_exponent": 0.5,
        "item_sd": 0.5,
        "seed_sd": 0.2,
    }
    values.update(overrides)
    return SyntheticEffect(**values)


def test_constant_effect_is_flat_across_scales() -> None:
    effect = _effect(magnitude=0.3)

    assert effect.effect_at(1.0) == pytest.approx(0.3)
    assert effect.effect_at(16.0) == pytest.approx(0.3)


def test_grows_effect_reaches_nominal_magnitude_at_reference_scale() -> None:
    effect = _effect(effect_type=EffectType.GROWS, magnitude=0.3)

    assert effect.effect_at(16.0) == pytest.approx(0.3)
    assert effect.effect_at(1.0) == pytest.approx(0.075)


def test_cluster_mean_sd_accounts_for_cluster_size() -> None:
    """The cluster-mean SD is sqrt(seed_sd^2 + item_sd^2 / cluster_size)."""
    effect = _effect(item_sd=0.5, seed_sd=0.2)

    assert effect.cluster_mean_sd(scale=1.0, cluster_size=5) == pytest.approx(0.3)
    assert effect.cluster_mean_sd(scale=1.0, cluster_size=1) == pytest.approx(math.sqrt(0.29))


def test_noise_scale_slope_changes_noise_with_scale() -> None:
    effect = _effect(item_sd=0.5, noise_scale_slope=0.5)

    assert effect.noise_at(1.0) == pytest.approx(0.5)
    assert effect.noise_at(4.0) == pytest.approx(1.0)


def test_sampler_is_reproducible_and_clusters_are_balanced() -> None:
    rung = Rung(label="r", scale=4.0, examples=20, seeds=4, cost=1.0)
    evaluator = SyntheticEvaluator(_effect())

    first = evaluator.sample(rung, random.Random(0))
    second = evaluator.sample(rung, random.Random(0))
    different = evaluator.sample(rung, random.Random(1))

    assert first == second
    assert first != different
    assert [first.cluster_ids.count(cluster) for cluster in range(4)] == [5, 5, 5, 5]


def test_analyze_sample_uses_clusters_or_pairs_by_design() -> None:
    clustered = SyntheticEvaluator(_effect()).sample(
        Rung(label="clustered", scale=1.0, examples=20, seeds=4, cost=1.0),
        random.Random(3),
    )
    paired = SyntheticEvaluator(_effect()).sample(
        Rung(label="paired", scale=1.0, examples=20, seeds=20, cost=1.0),
        random.Random(3),
    )

    clustered_estimate = analyze_sample(clustered, n_resamples=50, rng=random.Random(4))
    paired_estimate = analyze_sample(paired, n_resamples=50, rng=random.Random(4))

    assert clustered_estimate.n_units == 4
    assert paired_estimate.n_units == 20


def test_sampler_recovers_known_effect_while_baseline_trends_with_scale() -> None:
    """Baseline scores shift by 2 * ln(16) = 5.545 while paired deltas stay at the effect."""
    effect = _effect(
        magnitude=0.1,
        item_sd=1.0,
        seed_sd=0.0,
        baseline_scale_slope=2.0,
    )
    evaluator = SyntheticEvaluator(effect)
    small = evaluator.sample(
        Rung(label="small", scale=1.0, examples=4000, seeds=400, cost=1.0),
        random.Random(5),
    )
    large = evaluator.sample(
        Rung(label="large", scale=16.0, examples=4000, seeds=400, cost=1.0),
        random.Random(6),
    )

    small_delta = statistics.fmean(small.deltas)
    large_delta = statistics.fmean(large.deltas)
    small_baseline = statistics.fmean(small.baseline)
    large_baseline = statistics.fmean(large.baseline)

    assert small_delta == pytest.approx(0.1, abs=0.05)
    assert large_delta == pytest.approx(0.1, abs=0.05)
    assert large_baseline - small_baseline > 5.0
