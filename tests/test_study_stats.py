"""Tests for the stdlib study statistics."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from gepa.oa.study.stats import (
    cluster_bootstrap,
    paired_bootstrap,
    power_of_test,
    required_sample_size,
)


def test_paired_bootstrap_keeps_pairs_together() -> None:
    """Every pair has the same difference, so a paired bootstrap has zero spread.

    A bootstrap that resampled the two arms independently would be wide
    because the baseline values span a large range.
    """
    baseline = [float(value) for value in range(50)]
    treatment = [value + 0.25 for value in baseline]
    estimate = paired_bootstrap(baseline, treatment, n_resamples=200, rng=random.Random(0))

    assert estimate.estimate == pytest.approx(0.25)
    assert estimate.ci_low == pytest.approx(0.25)
    assert estimate.ci_high == pytest.approx(0.25)
    assert estimate.n_units == 50
    assert estimate.unit_sd == pytest.approx(0.0)


def test_cluster_bootstrap_is_wider_than_paired_when_clusters_dominate() -> None:
    """Treating 100 correlated observations as independent shrinks the interval.

    The interval shrinks by roughly sqrt(10); the cluster interval must
    reflect that it has 10 units.
    """
    cluster_means = [float(value) for value in range(10)]
    baseline: list[float] = []
    treatment: list[float] = []
    cluster_ids: list[int] = []
    for cluster_id, mean in enumerate(cluster_means):
        for _ in range(10):
            baseline.append(0.0)
            treatment.append(mean)
            cluster_ids.append(cluster_id)

    paired = paired_bootstrap(baseline, treatment, n_resamples=400, rng=random.Random(1))
    clustered = cluster_bootstrap(
        baseline,
        treatment,
        cluster_ids,
        n_resamples=400,
        rng=random.Random(1),
    )

    assert paired.estimate == pytest.approx(4.5)
    assert clustered.estimate == pytest.approx(4.5)
    assert clustered.n_units == 10
    assert clustered.unit_sd == pytest.approx(statistics.stdev(cluster_means))
    paired_width = paired.ci_high - paired.ci_low
    clustered_width = clustered.ci_high - clustered.ci_low
    assert clustered_width > 2.5 * paired_width


def test_cluster_bootstrap_weights_unequal_clusters_by_size() -> None:
    """Pool unequal clusters by size: means 1 (size 2) and 3 (size 1) give 5/3."""
    baseline = [0.0, 0.0, 0.0]
    treatment = [1.0, 1.0, 3.0]
    cluster_ids = [0, 0, 1]

    estimate = cluster_bootstrap(baseline, treatment, cluster_ids, n_resamples=200, rng=random.Random(2))

    assert estimate.estimate == pytest.approx(5.0 / 3.0)
    assert estimate.n_units == 2


def test_power_at_zero_effect_is_alpha() -> None:
    assert power_of_test(0.0, 1.0, 100, alpha=0.05) == pytest.approx(0.05, abs=1e-12)


def test_power_matches_independent_normal_calculation() -> None:
    effect, sd, n, alpha = 1.0, 1.0, 8, 0.05
    z_stat = effect * math.sqrt(n) / sd
    critical = statistics.NormalDist().inv_cdf(1.0 - alpha / 2.0)
    expected = statistics.NormalDist().cdf(z_stat - critical) + statistics.NormalDist().cdf(-z_stat - critical)

    assert power_of_test(effect, sd, n, alpha) == pytest.approx(expected, abs=1e-12)
    assert 0.80 < expected < 0.82


def test_power_increases_with_n_and_effect_and_decreases_with_noise() -> None:
    base = power_of_test(0.5, 1.0, 40)
    assert power_of_test(0.5, 1.0, 80) > base
    assert power_of_test(0.8, 1.0, 40) > base
    assert power_of_test(0.5, 2.0, 40) < base


def test_required_sample_size_reaches_target_exactly() -> None:
    n = required_sample_size(0.5, 1.0, alpha=0.05, target_power=0.8)

    assert n == 32
    assert power_of_test(0.5, 1.0, n) >= 0.8
    assert power_of_test(0.5, 1.0, n - 1) < 0.8


def test_required_sample_size_rejects_non_positive_effect() -> None:
    with pytest.raises(ValueError, match="effect must be positive"):
        required_sample_size(0.0, 1.0)
