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
from gepa.oa.study.item_simulation import ItemConfig, format_table, run_row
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
    assert interval.ci_high - interval.ci_low > 1.1 * (seed_only.ci_high - seed_only.ci_low)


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
    return EvaluationResult(metrics={"score": statistics.fmean(gains)}, info={"item_scores": dict(enumerate(gains))})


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


def _study(evaluator: object, claim: Claim, *, name: str = "items") -> Study:
    """Return a screen-and-confirm study with four seeds on eight items per split."""
    return Study(
        name=name,
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator,
        splits=Splits(Split("dev", tuple(range(8))), Split("held-out", tuple(range(8, 16)))),
        claim=claim,
        ladder=Ladder(rungs=(Rung("screen", 1.0, 8, 4, 1.0, "screen"), Rung("confirm", 2.0, 8, 4, 2.0, "confirm"))),
    )


def _mixed(candidate: str, context: RunContext) -> EvaluationResult:
    """Score eight items; the treatment fixes three wrong answers, breaks two right ones, and barely varies by seed."""
    baseline = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    treated = [1.0 - 0.04 * context.seed, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    scores = baseline if candidate == "baseline" else treated
    return EvaluationResult(metrics={"score": statistics.fmean(scores)}, info={"item_scores": dict(enumerate(scores))})


def test_a_claim_that_covers_items_is_confirmed_by_the_seed_and_item_interval(tmp_path: Path) -> None:
    claim = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    result = run_study(_study(_evaluate, claim), tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    assert "confirm lower bound excludes zero, counting seeds and the choice of 8 items" in result.reason
    assert "this interval decided the verdict" in result.summary
    assert "covers both a fresh set of seeds and a fresh sample of items like these" in result.summary
    assert "the verdict uses the seed-only interval" not in result.summary


def test_an_effect_that_is_clear_only_on_the_items_that_were_run_is_inconclusive(tmp_path: Path) -> None:
    """Per-seed gains are 0.110 to 0.125, so the seed-only interval excludes zero; five of eight items disagree."""
    covering = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    seeds_only = Claim(smallest_effect=0.1, expected_seed_sd=0.02)
    result = run_study(_study(_mixed, covering), tmp_path / "items")
    seed_result = run_study(_study(_mixed, seeds_only, name="seeds"), tmp_path / "seeds")

    assert seed_result.verdict is Verdict.CONFIRMED
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "the effect is clear on the items that were run" in result.reason
    assert "more held-out items would narrow it" in result.reason


def test_a_first_screen_does_not_kill_on_an_item_sample_that_could_hide_the_effect(tmp_path: Path) -> None:
    """The seed-only upper bound, about 0.13, is below smallest_effect 0.3; counting the items it is not."""
    seeds_only = run_study(_study(_mixed, Claim(smallest_effect=0.3, expected_seed_sd=0.06)), tmp_path / "seeds")
    covering = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    counted = run_study(_study(_mixed, covering, name="counted"), tmp_path / "items")

    assert seeds_only.verdict is Verdict.KILLED
    assert counted.verdict is not Verdict.KILLED


def test_a_claim_that_covers_items_needs_item_scores_and_says_how_to_record_them(tmp_path: Path) -> None:
    claim = Claim(smallest_effect=0.3, expected_seed_sd=0.03, covers="seeds_and_items")
    study = _study(lambda candidate, context: {"score": 0.0 if candidate == "baseline" else 0.5}, claim)
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert "info={'item_scores': {item_id: score, ...}}" in result.reason
    assert "Claim(covers='seeds')" in result.reason
    assert "recorded no per-item scores" in str(study.check())


def test_the_default_coverage_leaves_the_spec_hash_of_existing_studies_alone() -> None:
    assert "covers" not in _study(_evaluate, Claim(smallest_effect=0.3)).spec_payload()["claim"]
    covering = Claim(smallest_effect=0.3, covers="seeds_and_items", expected_item_sd=0.4)
    payload = _study(_evaluate, covering).spec_payload()["claim"]
    assert (payload["covers"], payload["expected_item_sd"]) == ("seeds_and_items", 0.4)
    with pytest.raises(ValueError, match="covers must be 'seeds' or 'seeds_and_items'"):
        Claim(covers="items")
    with pytest.raises(ValueError, match="expected_item_sd must be positive"):
        Claim(expected_item_sd=0.0)


def test_through_the_runner_the_item_rule_holds_false_confirmed_where_the_seed_rule_does_not() -> None:
    """Items are sampled afresh for every study, and the treatment does nothing on the held-out population."""
    row = run_row("binary", ItemConfig(seeds=6, items=24), reps=150, rng_seed=3)

    assert row.reached.estimate > 0.9
    assert row.item_coverage.estimate >= 0.88
    assert row.seed_coverage.estimate <= 0.6
    assert row.false_confirmed_items.estimate <= 0.06
    assert row.false_confirmed_seeds.estimate >= 0.1


def test_the_simulation_reports_no_power_when_the_baseline_leaves_no_room_to_gain() -> None:
    """A baseline that is right 90% of the time cannot also gain 0.1 in the binary model."""
    row = run_row("binary", ItemConfig(seeds=4, items=8, baseline_accuracy=0.9), reps=5, rng_seed=1)

    assert row.power_items is None and row.power_seeds is None
    assert row.false_refuted_items.trials == 5
    assert format_table([row]).splitlines()[-1].endswith("n/a")


def test_the_interval_is_never_narrower_than_the_seed_only_interval() -> None:
    """Three seeds that differ a lot and 24 items that differ a little: more degrees of freedom must not narrow it."""
    rng = random.Random(2)
    for _ in range(200):
        items = [rng.gauss(0.0, 0.9) for _ in range(24)]
        rows = [[shift + item + rng.gauss(0.0, 0.1) for item in items] for shift in (rng.gauss(0.0, 1.0) for _ in range(3))]
        interval = seed_item_interval(rows)
        seed_only = mean_t_test([statistics.fmean(row) for row in rows])
        assert interval is not None
        assert interval.ci_low <= seed_only.ci_low + 1e-12
        assert interval.ci_high >= seed_only.ci_high - 1e-12


def _traded_off(perturb: float = 0.0, offset: float = 0.0) -> list[list[float]]:
    """Return the reviewer's held-out improvements: each seed helps alternate items, so seed and item means agree."""
    rows = []
    for seed in range(6):
        start = 0.3125 + seed / 32
        gains = [0.015625 + (0.25 if (seed + item) % 2 else -0.25) for item in range(24)]
        gains[0] += perturb if seed == 0 else 0.0
        rows.append([(start + gain + offset) - (start + offset) for gain in gains])
    return rows


def test_seeds_that_trade_off_items_give_a_wide_interval_whatever_the_rounding() -> None:
    """The two-way estimate is zero here, so rounding alone once decided between -0.044 to +0.076 and a point."""
    intervals = [seed_item_interval(_traded_off()), seed_item_interval(_traded_off(offset=0.1))]
    intervals.append(seed_item_interval(_traded_off(perturb=0.001)))

    for interval in intervals:
        assert interval is not None
        assert interval.ci_low < -0.03 and interval.ci_high > 0.06


def test_no_effect_with_seed_by_item_interaction_and_no_seed_spread_rarely_confirms() -> None:
    """Under no effect, each one-sided false verdict rate stays below alpha / 2 = 2.5%."""
    for seeds in (6, 12):
        rng = random.Random(seeds)
        confirmed = 0
        for _ in range(4000):
            items = [rng.gauss(0.0, 0.05) for _ in range(24)]
            rows = [[item + rng.gauss(0.0, 0.25) for item in items] for _ in range(seeds)]
            interval = seed_item_interval(rows)
            assert interval is not None
            confirmed += interval.ci_low > 0
        assert confirmed / 4000 <= 0.025
