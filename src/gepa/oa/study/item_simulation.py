"""Monte Carlo rates for a claim that covers seeds and items, measured through the real runner.

Every simulated study draws a fresh sample of evaluation items from a population
and runs fresh seeds on them, so the truth is the population's mean improvement,
not the mean on the items that happened to be drawn.

Two item models share that truth:

* ``continuous`` — each item has its own true improvement, each seed shifts
  every item, and each score adds independent noise.
* ``binary`` — each answer is right or wrong. The treatment changes the answer
  on a share of the items: where the baseline was wrong it helps, where the
  baseline was right it hurts. With a baseline that is right half the time the
  population effect is zero although 40% of the answers change.

The table reports, for the seed-only interval and for the seed-and-item
interval, how often the interval contains the population effect, how often a
treatment that does nothing on the held-out population ends CONFIRMED, and how
often one that helps by ``smallest_effect`` on both splits does. The treatment
that does nothing on the held-out population helps by three times
``smallest_effect`` on the development split, so nearly every such study
reaches the confirm rung.

Run with::

    uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 6 --items 24
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from gepa.oa.study.gates import Verdict
from gepa.oa.study.item_interval import rung_item_interval
from gepa.oa.study.monte_carlo import BASELINE, TREATMENT, Rate, rate, run_ledger
from gepa.oa.study.spec import Arm, Claim, EvaluationResult, Ladder, RunContext, Split, Splits, Study
from gepa.oa.study.synthetic import Rung

MODELS = ("continuous", "binary")
_CHANGE_SHARE = 0.4
_CHANGE_RATE = 0.9
_STRAY_RATE = 0.05


@dataclass(frozen=True)
class ItemTruth:
    """The population the items are drawn from and how much seeds and single scores vary."""

    model: str = "continuous"
    held_out_effect: float = 0.0
    dev_effect: float = 0.3
    item_sd: float = 0.3
    seed_sd: float = 0.02
    residual_sd: float = 0.1

    def __post_init__(self) -> None:
        """Reject an unknown item model."""
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")

    def effect(self, split: str) -> float:
        """Return the population effect on one split."""
        return self.held_out_effect if split == "held-out" else self.dev_effect


class SimulatedItems:
    """An evaluator that scores every item of a rung, drawing a fresh item sample for each study."""

    def __init__(self, truth: ItemTruth, *, rng_seed: int = 0) -> None:
        """Bind the truth and seed the generator that supplies items, seeds, and noise."""
        self.truth = truth
        self.rng_seed = rng_seed
        self._rng = random.Random(rng_seed)
        self._items: dict[str, list[tuple[float, float]]] = {}

    def spec_fingerprint(self) -> dict[str, object]:
        """Return the truth that the study spec hashes."""
        return {"truth": asdict(self.truth), "rng_seed": self.rng_seed}

    def new_study(self) -> None:
        """Forget the item sample so the next study draws its own."""
        self._items = {}

    def _draw_item(self, effect: float) -> tuple[float, float]:
        """Draw one item's baseline score and its expected treatment score."""
        rng = self._rng
        if self.truth.model == "continuous":
            return 0.0, rng.gauss(effect, self.truth.item_sd)
        per_item = _CHANGE_SHARE * _CHANGE_RATE + (1.0 - _CHANGE_SHARE) * _STRAY_RATE
        baseline = 1.0 if rng.random() < (1.0 - effect / per_item) / 2.0 else 0.0
        flips = _CHANGE_RATE if rng.random() < _CHANGE_SHARE else _STRAY_RATE
        return baseline, baseline + (1.0 - 2.0 * baseline) * flips

    def _sample(self, split: str, count: int) -> list[tuple[float, float]]:
        """Return the study's items for one split, drawing them on first use."""
        items = self._items.setdefault(split, [])
        while len(items) < count:
            items.append(self._draw_item(self.truth.effect(split)))
        return items[:count]

    def _treated(self, expected: float, seed_shift: float) -> float:
        """Draw one treated item score around its expected value."""
        if self.truth.model == "continuous":
            return expected + seed_shift + self._rng.gauss(0.0, self.truth.residual_sd)
        return 1.0 if self._rng.random() < expected else 0.0

    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        """Score every item of the rung for one arm and seed."""
        del candidate
        items = self._sample(context.split.name, context.rung.examples)
        if context.arm.name == BASELINE:
            scores = [baseline for baseline, _ in items]
        else:
            shift = self._rng.gauss(0.0, self.truth.seed_sd)
            scores = [self._treated(expected, shift) for _, expected in items]
        return EvaluationResult(metrics={"score": statistics.fmean(scores)}, info={"item_scores": scores})


@dataclass(frozen=True)
class ItemConfig:
    """The claim and ladder shared by every simulated study."""

    seeds: int = 6
    items: int = 24
    smallest_effect: float = 0.1
    expected_seed_sd: float = 0.04
    alpha: float = 0.05
    item_sd: float = 0.3
    seed_sd: float = 0.02
    residual_sd: float = 0.1

    def truth(self, model: str, held_out_effect: float, dev_effect: float) -> ItemTruth:
        """Return an item population with this configuration's noise."""
        return ItemTruth(model, held_out_effect, dev_effect, self.item_sd, self.seed_sd, self.residual_sd)

    def study(self, truth: ItemTruth, covers: str, rng_seed: int) -> Study:
        """Return a real two-rung Study around a simulated item population."""
        claim = Claim(
            smallest_effect=self.smallest_effect,
            alpha=self.alpha,
            expected_seed_sd=self.expected_seed_sd,
            covers=covers,
            expected_item_sd=truth.item_sd if truth.model == "continuous" else None,
            skew_check="warn",
        )
        rungs = (
            Rung("screen", 1.0, self.items, self.seeds, 1.0, "screen"),
            Rung("confirm", 2.0, self.items, self.seeds, 2.0, "confirm"),
        )
        splits = Splits(Split("dev", tuple(range(self.items))), Split("held-out", tuple(range(-self.items, 0))))
        evaluator = SimulatedItems(truth, rng_seed=rng_seed)
        return Study(
            name="simulated-items",
            hypothesis="The treatment improves the score.",
            baseline=Arm(BASELINE, BASELINE),
            treatment=Arm(TREATMENT, TREATMENT),
            evaluator=evaluator,
            splits=splits,
            claim=claim,
            ladder=Ladder(rungs=rungs),
        )


@dataclass(frozen=True)
class ItemRun:
    """One simulated study: its verdict and whether each confirm interval contained the population effect."""

    verdict: Verdict
    reached_confirm: bool
    seed_interval_covers: bool
    item_interval_covers: bool


def run_once(study: Study, truth: ItemTruth) -> ItemRun:
    """Run one study through the real runner and read both confirm intervals back from its ledger."""
    result, ledger = run_ledger(study)
    confirm = study.ladder.rungs[-1]
    gates = [record["payload"] for record in ledger.events("gate") if record["payload"].get("rung") == confirm.label]
    interval = rung_item_interval(study, ledger, confirm)
    if not gates or "ci_low" not in gates[-1] or interval is None:
        return ItemRun(result.verdict, False, False, False)
    target = truth.held_out_effect
    seed_covers = float(gates[-1]["ci_low"]) <= target <= float(gates[-1]["ci_high"])
    return ItemRun(result.verdict, True, seed_covers, interval.ci_low <= target <= interval.ci_high)


@dataclass(frozen=True)
class ItemRow:
    """The rates for one item model, each from the real runner."""

    model: str
    seeds: int
    items: int
    reached: Rate
    seed_coverage: Rate
    item_coverage: Rate
    false_confirmed_seeds: Rate
    false_confirmed_items: Rate
    power_seeds: Rate
    power_items: Rate


def _confirmed(
    config: ItemConfig, truth: ItemTruth, covers: str, reps: int, rng_seed: int
) -> tuple[Rate, list[ItemRun]]:
    """Return how often one truth ends CONFIRMED under one rule, with the runs behind the rate."""
    study = config.study(truth, covers, rng_seed)
    runs = [run_once(study, truth) for _ in range(reps)]
    return rate(sum(run.verdict is Verdict.CONFIRMED for run in runs), reps), runs


def run_row(model: str, config: ItemConfig, *, reps: int, rng_seed: int = 0) -> ItemRow:
    """Simulate one item model under both rules, for no held-out effect and for a true effect."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    null = config.truth(model, 0.0, 3.0 * config.smallest_effect)
    real = config.truth(model, config.smallest_effect, config.smallest_effect)
    false_seeds, _ = _confirmed(config, null, "seeds", reps, rng_seed)
    false_items, runs = _confirmed(config, null, "seeds_and_items", reps, rng_seed)
    power_seeds, _ = _confirmed(config, real, "seeds", reps, rng_seed + 1)
    power_items, _ = _confirmed(config, real, "seeds_and_items", reps, rng_seed + 1)
    reached = [run for run in runs if run.reached_confirm]
    return ItemRow(
        model=model,
        seeds=config.seeds,
        items=config.items,
        reached=rate(len(reached), reps),
        seed_coverage=rate(sum(run.seed_interval_covers for run in reached), max(1, len(reached))),
        item_coverage=rate(sum(run.item_interval_covers for run in reached), max(1, len(reached))),
        false_confirmed_seeds=false_seeds,
        false_confirmed_items=false_items,
        power_seeds=power_seeds,
        power_items=power_items,
    )


def format_table(rows: Sequence[ItemRow]) -> str:
    """Render the coverage, false CONFIRMED, and power of both rules with Monte Carlo intervals."""
    columns = ("covers: seed-only", "covers: seed+item", "false CONF: seeds", "false CONF: items")
    header = f"{'model':>10} {'seeds':>5} {'items':>5} " + " ".join(
        f"{column:>20}" for column in (*columns, "power: seeds", "power: items")
    )
    lines = [
        "An interval should contain the population effect 95% of the time; false CONFIRMED should be at most 2.5%.",
        "Coverage and false CONFIRMED use a treatment that does nothing on the held-out population.",
        header,
        "-" * len(header),
    ]
    for row in rows:
        rates = (row.seed_coverage, row.item_coverage, row.false_confirmed_seeds, row.false_confirmed_items)
        cells = " ".join(f"{value!s:>20}" for value in (*rates, row.power_seeds, row.power_items))
        lines.append(f"{row.model:>10} {row.seeds:>5} {row.items:>5} {cells}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per truth and rule")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--seeds", type=int, default=6, help="seeds at every rung")
    parser.add_argument("--items", type=int, default=24, help="evaluation items in each split; a multiple of --seeds")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--json", action="store_true", help="emit machine-readable rows")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the item simulation."""
    args = _parser().parse_args(argv)
    config = ItemConfig(seeds=args.seeds, items=args.items)
    rows = [
        run_row(model, config, reps=args.reps, rng_seed=args.seed + 10_000 * index)
        for index, model in enumerate(args.models)
    ]
    if args.json:
        print(json.dumps([asdict(row) for row in rows], indent=2))
        return 0
    print(f"reps={args.reps} seed={args.seed} seeds={args.seeds} items={args.items}")
    print()
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
