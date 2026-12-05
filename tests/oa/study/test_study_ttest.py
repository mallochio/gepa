"""Tests for the paired t confirm test."""

from __future__ import annotations

import random

import pytest

from gepa.oa.study.t_test import mean_t_test, one_sided_null_rate, paired_t_test
from gepa.oa.study.tdist import t_quantile


def test_t_quantiles_match_published_values() -> None:
    assert t_quantile(0.975, 5) == pytest.approx(2.5706, abs=1e-3)
    assert t_quantile(0.975, 1) == pytest.approx(12.7062, abs=1e-3)
    assert t_quantile(0.995, 5) == pytest.approx(4.0321, abs=1e-3)


def test_paired_t_interval_matches_a_hand_calculation() -> None:
    estimate = paired_t_test([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.0, 0.1, 0.3, 0.2])

    assert estimate.n_units == 6
    assert estimate.estimate == pytest.approx(0.15)
    assert estimate.unit_sd == pytest.approx(0.10488, abs=1e-4)
    assert estimate.ci_low == pytest.approx(0.0399, abs=1e-3)


def test_one_sample_null_rate_is_at_most_alpha() -> None:
    generator = random.Random(11)
    trials = 20_000
    false_positives = 0
    for _ in range(trials):
        values = [generator.gauss(0.0, 1.0) for _ in range(6)]
        if mean_t_test(values).ci_low > 0:
            false_positives += 1
    rate = false_positives / trials
    assert rate <= one_sided_null_rate(0.05) + 0.004
    assert rate >= 0.018
