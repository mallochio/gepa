"""Item scores are matched by item id, and the summary reports how the baseline did on the items."""

from __future__ import annotations

import random
import statistics
from pathlib import Path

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


def _shuffled(candidate: str, context: RunContext) -> EvaluationResult:
    """Score the items of ``_mixed`` under ids, listing them in a different order for every arm and seed."""
    scores = _mixed(candidate, context).info["item_scores"]
    order = list(scores)
    random.Random(f"{candidate}-{context.seed}-{context.rung.label}").shuffle(order)
    info = {"item_scores": {f"q{item}": scores[item] for item in order}}
    return EvaluationResult(metrics={"score": statistics.fmean(scores.values())}, info=info)


def test_items_are_matched_by_id_so_a_shuffled_order_gives_the_same_interval(tmp_path: Path) -> None:
    """Matched by position, per-seed order would mix items and shrink the interval toward the seed-only one."""
    claim = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    in_order = run_study(_study(_mixed, claim), tmp_path / "in-order")
    shuffled = run_study(_study(_shuffled, claim, name="shuffled"), tmp_path / "shuffled")
    interval = "effect +0.1175 (95% CI -0.5969 to +0.8319)"

    assert interval in in_order.summary and interval in shuffled.summary
    assert shuffled.verdict is in_order.verdict is Verdict.INCONCLUSIVE
    assert shuffled.reason == in_order.reason


def test_item_scores_without_ids_are_refused_with_the_way_to_add_them(tmp_path: Path) -> None:
    def as_list(candidate: str, context: RunContext) -> EvaluationResult:
        """Return the scores of ``_mixed`` as a plain list."""
        result = _mixed(candidate, context)
        return EvaluationResult(metrics=result.metrics, info={"item_scores": list(result.info["item_scores"].values())})

    covering = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    refused = run_study(_study(as_list, covering), tmp_path / "items")
    reported = run_study(
        _study(as_list, Claim(smallest_effect=0.1, expected_seed_sd=0.02), name="seeds"), tmp_path / "s"
    )

    assert refused.verdict is Verdict.INADMISSIBLE
    assert "recorded item scores as a list, without item ids" in refused.reason
    assert "info={'item_scores': {item_id: score, ...}}" in refused.reason
    assert "without item ids" in str(_study(as_list, covering).check())
    assert reported.verdict is Verdict.CONFIRMED
    assert (
        "no interval that counts the choice of items; the evaluator recorded item scores as a list" in reported.summary
    )


def test_a_run_whose_item_ids_differ_from_the_other_runs_is_refused_and_named(tmp_path: Path) -> None:
    def drifting(candidate: str, context: RunContext) -> EvaluationResult:
        """Rename one item in the treatment's run at seed 2."""
        result = _mixed(candidate, context)
        scores = dict(result.info["item_scores"])
        if candidate != "baseline" and context.seed == 2:
            scores["other"] = scores.pop(7)
        return EvaluationResult(metrics=result.metrics, info={"item_scores": scores})

    claim = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    result = run_study(_study(drifting, claim), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert "item ids do not match run baseline|screen|0" in result.reason
    assert "1 of that run's items are missing here, for example '7'" in result.reason
    assert "1 items here are not in that run, for example 'other'" in result.reason
    assert "Every seed and both arms must score the same items under the same ids" in result.reason


def _right_or_wrong(baseline_right: int) -> object:
    """Return an evaluator with 0-or-1 scores whose baseline is right on the first ``baseline_right`` of 8 items."""

    def evaluate(candidate: str, context: RunContext) -> EvaluationResult:
        """Score the baseline, or a treatment that fixes the last two items and misses item 0 at odd seeds."""
        scores = [1.0 if item < baseline_right else 0.0 for item in range(8)]
        if candidate != "baseline":
            scores[6] = scores[7] = 1.0
            scores[0] = scores[0] if context.seed % 2 == 0 else 0.0
        return EvaluationResult(
            metrics={"score": statistics.fmean(scores)}, info={"item_scores": dict(enumerate(scores))}
        )

    return evaluate


def test_summary_prints_the_baseline_share_and_warns_when_it_is_far_from_half(tmp_path: Path) -> None:
    claim = Claim(smallest_effect=0.2, expected_seed_sd=0.07, covers="seeds_and_items")
    low = run_study(_study(_right_or_wrong(1), claim), tmp_path / "low")
    middle = run_study(_study(_right_or_wrong(4), claim, name="middle"), tmp_path / "middle")

    assert "the baseline got 12% of these items right" in low.summary
    warning = next(line for line in low.summary.splitlines() if line.startswith("Item warning: "))
    assert warning.startswith(
        "Item warning: Read a bound near zero as unsettled and keep this study's claim as registered"
    )
    assert "a baseline this far below 50%, CONFIRMED is the verdict to doubt" in warning
    assert "confirms it too often" in warning and "REFUTED stayed at or under 2.5%" in warning
    assert "covers" not in warning
    assert "the baseline got 50% of these items right" in middle.summary
    assert "Item warning" not in middle.summary


def test_a_graded_metric_prints_the_baseline_mean_and_never_warns(tmp_path: Path) -> None:
    claim = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    summary = run_study(_study(_mixed, claim), tmp_path).summary

    assert "the baseline's mean score on these items is 0.3750" in summary
    assert "Item warning" not in summary


def test_check_reports_the_pilot_baseline_and_warns_when_it_is_far_from_half() -> None:
    claim = Claim(smallest_effect=0.2, expected_seed_sd=0.07, covers="seeds_and_items")
    low = str(_study(_right_or_wrong(1), claim).check())
    high = str(_study(_right_or_wrong(7), claim).check())
    middle = str(_study(_right_or_wrong(4), claim).check())

    assert (
        "with right-or-wrong scores and a baseline far from 50% right, this test confirms too often below 50% and "
        "refutes too often above it" in low
    )
    assert "pilot items  the baseline got 12% of the 8 development items right" in low
    assert '    warning: Before registering, choose a larger fresh held-out set; use Claim(covers="seeds")' in low
    assert "a baseline this far below 50%, CONFIRMED is the verdict to doubt" in low
    assert "confirms it too often" in low and "REFUTED stayed at or under 2.5%" in low
    assert "a baseline this far above 50%, REFUTED is the verdict to doubt" in high
    assert "refutes it too often" in high and "CONFIRMED stayed at or under 2.5%" in high
    assert "pilot items  the baseline got 50% of the 8 development items right" in middle
    assert "    warning:" not in middle


def _nan_item(candidate: str, context: RunContext) -> EvaluationResult:
    result = _mixed(candidate, context)
    scores = {**result.info["item_scores"], 0: float("nan")}
    return EvaluationResult(metrics=result.metrics, info={"item_scores": scores})


def test_a_non_finite_item_score_refuses_the_run_because_the_interval_reads_it(tmp_path: Path) -> None:
    claim = Claim(smallest_effect=0.3, expected_seed_sd=0.06, covers="seeds_and_items")
    result = run_study(_study(_nan_item, claim), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert "arm baseline at rung screen, seed 0: item 0 score is nan;" in result.reason
