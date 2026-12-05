"""The skew check that guards a CONFIRMED or REFUTED verdict."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import pytest

from gepa.oa.study import Arm, Claim, Ladder, Rung, RunContext, Split, Splits, Study, Verdict, paired_t_test, run_study
from gepa.oa.study.monte_carlo import SimulatedSeeds, run_many, seeded_rungs, simulated_study, verdict_rate
from gepa.oa.study.skew import pooled_skew

_JITTER = (0.002, -0.002, 0.001, -0.001, 0.003, -0.003, 0.0015, -0.0015, 0.0005, -0.0005)
_RESULTS = Path(__file__).parents[3] / "examples"


def _one_bad_seed(candidate: str, context: RunContext) -> dict[str, float]:
    """Nine seeds gain about 0.1; the last seed of every rung gains nothing."""
    if candidate == "baseline":
        return {"score": 0.0}
    index = context.seed % 10
    return {"score": (0.0 if index == 9 else 0.1) + _JITTER[index]}


def _study(skew_check: str) -> Study:
    rungs = tuple(Rung(label, scale, 10, 10, scale, label) for label, scale in (("screen", 1.0), ("confirm", 2.0)))
    return Study(
        name="one-bad-seed",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=_one_bad_seed,
        splits=Splits(Split("dev", (1,)), Split("held-out", (2,))),
        claim=Claim(smallest_effect=0.1, expected_seed_sd=0.03, skew_check=skew_check),
        ladder=Ladder(rungs=rungs),
    )


def test_pooled_skew_matches_the_closed_form_for_one_outlier() -> None:
    """One low value among eight has skew -(n-2)/sqrt(n-1) = -6/sqrt(7)."""
    check = pooled_skew([[1.0] * 7 + [-7.0]])

    assert check is not None
    assert check.skew == pytest.approx(-6.0 / math.sqrt(7.0))
    assert check.skew < -check.limit < 0
    assert check.toward_harm and not check.toward_benefit


def test_pooled_skew_removes_each_rungs_own_effect_and_scale() -> None:
    symmetric = [-2.0, -1.0, 0.0, 1.0, 2.0]
    check = pooled_skew([[5.0 + value for value in symmetric], [100.0 * value for value in symmetric]])

    assert check is not None and check.pairs == 10
    assert check.skew == pytest.approx(0.0, abs=1e-12)
    assert check.median_skew == pytest.approx(0.0, abs=1e-12)
    assert not check.toward_harm and not check.toward_benefit


def test_one_failed_seed_among_identical_seeds_is_caught_by_the_median_measure() -> None:
    """Scaling by the SD caps a lone failure at -(n-1)/sqrt(n); the median measure is not capped."""
    check = pooled_skew([[0.1] * 5 + [-0.9], [0.1] * 6, [0.1] * 6])

    assert check is not None and check.pairs == 18
    assert check.median_skew <= -check.median_limit
    assert check.toward_harm


@pytest.mark.parametrize("sizes, spreads", [((6, 6, 6), (1.0, 2.0, 0.5)), ((10, 10), (1.0, 1.0))])
def test_normal_differences_are_flagged_toward_harm_about_one_time_in_forty(
    sizes: tuple[int, ...], spreads: tuple[float, ...]
) -> None:
    rng = random.Random(21)
    flagged = 0
    for _ in range(4000):
        check = pooled_skew([[rng.gauss(0.2, spread) for _ in range(size)] for size, spread in zip(sizes, spreads)])
        assert check is not None
        flagged += check.toward_harm

    assert 0.012 <= flagged / 4000 <= 0.04


def test_skew_is_not_checked_without_eight_pairs_that_vary() -> None:
    assert pooled_skew([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]) is None
    assert pooled_skew([[0.1] * 12]) is None
    assert pooled_skew([[0.1] * 6, [0.2] * 6]) is None


def test_a_confirm_carried_by_the_mean_over_a_failing_seed_is_withheld(tmp_path: Path) -> None:
    result = run_study(_study("block"), tmp_path)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert "a few seeds did much worse than the rest" in result.reason
    assert "Claim(skew_check='warn')" in result.reason
    assert "Skew: WARNING" in result.summary


def test_warn_keeps_the_t_test_verdict_and_says_so_in_the_summary(tmp_path: Path) -> None:
    result = run_study(_study("warn"), tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    assert "Skew: WARNING, a few seeds did much worse than the rest" in result.summary
    assert "read the per-seed differences" in result.summary


def test_the_default_skew_check_leaves_the_spec_hash_of_existing_studies_alone() -> None:
    assert "skew_check" not in _study("block").spec_payload()["claim"]
    assert _study("warn").spec_payload()["claim"]["skew_check"] == "warn"
    with pytest.raises(ValueError, match="skew_check must be 'block' or 'warn'"):
        Claim(skew_check="off")


@pytest.mark.parametrize("skew_check, ceiling", [("block", 0.05), ("warn", 1.0)])
def test_blocking_cuts_false_confirmed_under_skew_at_ten_seeds(skew_check: str, ceiling: float) -> None:
    """With the effect on the development split only, skewed noise confirms about 15% of null studies unblocked."""
    rungs = seeded_rungs(10)
    effects = {rung.label: 0.0 if rung.role == "confirm" else 0.1 for rung in rungs}
    claim = Claim(smallest_effect=0.1, expected_seed_sd=0.05, skew_check=skew_check)
    evaluator = SimulatedSeeds(effects, 0.05, noise="skewed", rng_seed=4)
    false_confirmed = verdict_rate(
        run_many(simulated_study(claim, Ladder(rungs=rungs), evaluator), 400), Verdict.CONFIRMED
    )

    assert false_confirmed.estimate <= ceiling
    if skew_check == "warn":
        assert false_confirmed.estimate >= 0.09


def _recorded_improvements(
    ledger: str, baseline: str, treatment: str, metric: str, sign: float
) -> dict[str, list[float]]:
    """Return each rung's per-seed improvements from a committed ledger."""
    scores: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for line in (_RESULTS / ledger).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        payload = record["payload"]
        if record["event"] == "run" and payload["status"] == "counted":
            scores[(payload["rung"], payload["seed"])][payload["arm"]] = payload["metrics"][metric]
    rungs: dict[str, list[float]] = defaultdict(list)
    for (rung, _), arms in sorted(scores.items()):
        rungs[rung].append(sign * (arms[treatment] - arms[baseline]))
    return rungs


def test_the_recorded_sst2_confirmed_verdict_passes_the_skew_check() -> None:
    rungs = _recorded_improvements(
        "dspy_study/sentiment/results/final-ledger.jsonl", "uncompiled", "fewshot", "score", 1.0
    )
    check = pooled_skew(list(rungs.values()))
    confirm = rungs["confirm"]

    assert check is not None and check.pairs == 18
    assert not check.toward_harm
    assert paired_t_test([0.0] * len(confirm), confirm).ci_low > 0


def test_the_recorded_calibration_killed_verdict_still_follows_from_its_first_screen() -> None:
    rungs = _recorded_improvements("study/calibration/results/final-ledger.jsonl", "ce", "ce_brier", "ece", -1.0)
    screen = rungs["screen-300"]
    estimate = paired_t_test([0.0] * len(screen), screen)

    assert list(rungs) == ["screen-300"]
    assert statistics.fmean(screen) > 0
    assert estimate.ci_high < 0.015
