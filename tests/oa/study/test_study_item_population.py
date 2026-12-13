"""The simulated item populations behind the right-or-wrong error-rate tables."""

from __future__ import annotations

import statistics

from gepa.oa.study import Arm, RunContext, Rung, Split
from gepa.oa.study.item_population import ItemTruth, SimulatedItems


def _held_out_table(truth: ItemTruth, items: int, seeds: int) -> tuple[list[float], list[float]]:
    """Return each held-out item's baseline score and its treated score averaged over seeds."""
    evaluator = SimulatedItems(truth, rng_seed=5)
    split = Split("held-out", tuple(range(items)))
    rung = Rung("confirm", 1.0, items, 2, 1.0, "confirm")

    def scores(arm: str, seed: int) -> list[float]:
        info = evaluator(None, RunContext(rung, Arm(arm, arm), seed, split)).info
        return [info["item_scores"][index] for index in range(items)]

    treated = [scores("treatment", seed) for seed in range(seeds)]
    return scores("baseline", 0), [statistics.fmean(column) for column in zip(*treated)]


def test_the_whole_item_population_changes_whole_answers_and_keeps_the_declared_effect() -> None:
    """At a 10% baseline with no effect, spread thins the gains into a small chance on many items; whole does not."""
    rows = {}
    for changes in ("spread", "whole"):
        truth = ItemTruth("binary", 0.0, 0.3, baseline_accuracy=0.1, binary_changes=changes)
        baseline, treated = _held_out_table(truth, items=4000, seeds=20)
        wrong = [after for before, after in zip(baseline, treated) if before == 0.0]
        fixed_on_most_seeds = sum(after >= 0.5 for after in wrong) / len(wrong)
        rows[changes] = statistics.fmean(treated) - statistics.fmean(baseline), fixed_on_most_seeds

    assert abs(rows["spread"][0]) < 0.02 and abs(rows["whole"][0]) < 0.02
    assert rows["spread"][1] < 0.005
    assert 0.03 < rows["whole"][1] < 0.06


def test_the_two_binary_populations_draw_the_same_items_at_a_fifty_percent_baseline() -> None:
    spread = _held_out_table(ItemTruth("binary", 0.0, 0.3, baseline_accuracy=0.5), items=50, seeds=3)
    whole = _held_out_table(ItemTruth("binary", 0.0, 0.3, baseline_accuracy=0.5, binary_changes="whole"), 50, 3)

    assert spread == whole
