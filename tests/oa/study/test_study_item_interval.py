"""The interval that also counts the choice of evaluation items."""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Ladder,
    Rung,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    run_study,
)
from gepa.oa.study.item_interval import seed_item_interval
from gepa.oa.study.t_test import mean_t_test
from gepa.oa.study.tdist import t_quantile

_ITEM_GAIN = (1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0)


def test_interval_matches_the_two_way_variance_formula_on_a_small_table() -> None:
    """Seed means 2 and 4, item means 2, 3, 4, and no residual: variance = 2/2 + 1/3 - 0."""
    interval = seed_item_interval([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])

    assert interval is not None
    half_width = t_quantile(0.975, 1) * math.sqrt(2.0 / 2.0 + 1.0 / 3.0)
    assert (interval.seeds, interval.items) == (2, 3)
    assert interval.estimate == pytest.approx(3.0)
    assert interval.ci_high - interval.estimate == pytest.approx(half_width)
    assert interval.estimate - interval.ci_low == pytest.approx(half_width)


def test_items_that_disagree_widen_the_interval_past_the_seed_only_one() -> None:
    rows = [[1.0, 0.0, 1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0, 1.0, 1.0]]
    interval = seed_item_interval(rows)
    seed_only = mean_t_test([statistics.fmean(row) for row in rows])

    assert interval is not None
    assert interval.estimate == pytest.approx(seed_only.estimate)
    assert interval.ci_high - interval.ci_low > 1.5 * (seed_only.ci_high - seed_only.ci_low)


def test_a_ragged_or_single_row_table_has_no_interval() -> None:
    assert seed_item_interval([[1.0, 2.0], [1.0]]) is None
    assert seed_item_interval([[1.0, 2.0, 3.0]]) is None
    assert seed_item_interval([]) is None


def test_interval_covers_the_population_effect_when_items_are_sampled() -> None:
    """With 6 seeds on 24 sampled items, the seed-only interval covers the truth about half the time."""
    rng = random.Random(5)
    covered = seed_covered = 0
    for _ in range(300):
        item_effects = [rng.gauss(0.3, 0.3) for _ in range(24)]
        rows = [[effect + shift + rng.gauss(0.0, 0.05) for effect in item_effects] for shift in (rng.gauss(0.0, 0.03) for _ in range(6))]
        interval = seed_item_interval(rows)
        seed_only = mean_t_test([statistics.fmean(row) for row in rows])
        assert interval is not None
        covered += interval.ci_low <= 0.3 <= interval.ci_high
        seed_covered += seed_only.ci_low <= 0.3 <= seed_only.ci_high

    assert covered / 300 >= 0.93
    assert seed_covered / 300 <= 0.75


def _evaluate(candidate: str, context: RunContext) -> EvaluationResult:
    """Score eight items; the treatment gains on six of them, seed 0 misses one more, and seed 1 gains one more."""
    gains = [0.0] * len(_ITEM_GAIN) if candidate == "baseline" else list(_ITEM_GAIN)
    if candidate != "baseline" and context.seed == 0:
        gains[0] = 0.0
    if candidate != "baseline" and context.seed == 1:
        gains[3] = 1.0
    return EvaluationResult(metrics={"score": statistics.fmean(gains)}, info={"item_scores": gains})


def test_summary_states_the_coverage_and_adds_the_item_interval_when_scores_are_recorded(tmp_path: Path) -> None:
    study = Study(
        name="items",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=_evaluate,
        splits=Splits(Split("dev", tuple(range(8))), Split("held-out", tuple(range(8, 16)))),
        claim=Claim(smallest_effect=0.3, expected_seed_sd=0.06),
        ladder=Ladder(rungs=(Rung("screen", 1.0, 8, 4, 1.0, "screen"), Rung("confirm", 2.0, 8, 4, 2.0, "confirm"))),
    )
    result = run_study(study, tmp_path)
    summary = result.summary

    assert result.verdict is Verdict.CONFIRMED
    assert "seed-to-seed variation on the evaluation items that were run" in summary
    assert "confirm, also counting the choice of its 8 items: effect +0.7500" in summary
    assert "the verdict uses the seed-only interval above" in summary


def test_summary_without_item_scores_says_only_what_the_seed_interval_covers(tmp_path: Path) -> None:
    study = Study(
        name="no-items",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=lambda candidate, context: {"score": 0.0 if candidate == "baseline" else 0.5 + 0.01 * context.seed},
        splits=Splits(Split("dev", (1,)), Split("held-out", (2,))),
        claim=Claim(smallest_effect=0.3, expected_seed_sd=0.03),
    )
    summary = run_study(study, tmp_path).summary

    assert "They do not cover how the result would change with a different sample of items." in summary
    assert "also counting the choice" not in summary
