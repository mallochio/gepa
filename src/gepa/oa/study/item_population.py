"""A simulated population of evaluation items, for measuring rates through the real runner.

Two item models are available:

* ``continuous`` — each item has its own true improvement, each seed shifts
  every item, and each score adds independent noise.
* ``binary`` — each answer is right or wrong. The treatment changes the answer
  on a share of the items: where the baseline was wrong it helps, where the
  baseline was right it hurts. By default gains and losses are equally likely
  and the baseline's accuracy carries the effect, so a treatment that does
  nothing has a baseline that is right half the time although 40% of the
  answers change.

``baseline_accuracy`` sets how often the baseline is right on the held-out
items of the binary model. Gains or losses are then made rarer to give the
declared effect, in one of two ways that ``binary_changes`` chooses:

* ``spread`` (the default) lowers the chance that each changing item flips on a
  seed. The rarer side is spread thin: with a baseline that is right 10% of the
  time and a treatment that does nothing, 40% of the wrong answers are fixed on
  about one seed in ten, while 40% of the right answers break on nine seeds in ten.
* ``whole`` lowers the share of items that change. Every changing item flips on
  about nine seeds in ten, so gains and losses are both whole items.

At a 50% baseline with no effect the two coincide, draw for draw.

Every run records ``info["item_scores"]`` keyed by the item's index in its split.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import asdict, dataclass

from gepa.oa.study.monte_carlo import BASELINE
from gepa.oa.study.spec import EvaluationResult, RunContext

MODELS = ("continuous", "binary")
BINARY_CHANGES = ("spread", "whole")
HELD_OUT = "held-out"
_CHANGE_SHARE = 0.4
_CHANGE_RATE = 0.9
_STRAY_RATE = 0.05
_MEAN_CHANGE = _CHANGE_SHARE * _CHANGE_RATE + (1.0 - _CHANGE_SHARE) * _STRAY_RATE


@dataclass(frozen=True)
class ItemTruth:
    """The population the items are drawn from and how much seeds and single scores vary."""

    model: str = "continuous"
    held_out_effect: float = 0.0
    dev_effect: float = 0.3
    item_sd: float = 0.3
    seed_sd: float = 0.02
    residual_sd: float = 0.1
    baseline_accuracy: float | None = None
    binary_changes: str = "spread"

    def __post_init__(self) -> None:
        """Reject an unknown item model or way of changing answers, or a baseline accuracy outside (0, 1)."""
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.binary_changes not in BINARY_CHANGES:
            raise ValueError(f"binary_changes must be one of {BINARY_CHANGES}, got {self.binary_changes!r}")
        if self.baseline_accuracy is not None and not 0.0 < self.baseline_accuracy < 1.0:
            raise ValueError(f"baseline_accuracy must be between 0 and 1, got {self.baseline_accuracy}")

    def effect(self, split: str) -> float:
        """Return the population effect on one split."""
        return self.held_out_effect if split == HELD_OUT else self.dev_effect


def binary_rates(effect: float, accuracy: float | None) -> tuple[float, float, float]:
    """Return the baseline's accuracy and the scales on the chance of a gain and of a loss that give one effect.

    Without a set accuracy, gains and losses are equally likely and the baseline's accuracy carries the effect.
    With one, the loss chance is scaled when that is enough, and otherwise the gain chance.
    """
    if accuracy is None:
        return (1.0 - effect / _MEAN_CHANGE) / 2.0, 1.0, 1.0
    most = 1.0 / _CHANGE_RATE
    loss = ((1.0 - accuracy) * _MEAN_CHANGE - effect) / (accuracy * _MEAN_CHANGE)
    if 0.0 <= loss <= most:
        return accuracy, 1.0, loss
    gain = (accuracy * _MEAN_CHANGE + effect) / ((1.0 - accuracy) * _MEAN_CHANGE)
    if 0.0 <= gain <= most:
        return accuracy, gain, 1.0
    raise ValueError(
        f"a baseline that is right {accuracy:.0%} of the time cannot change by {effect:+g} in the binary model; "
        "choose a baseline accuracy nearer 50% or a smaller effect"
    )


def binary_fits(effect: float, accuracy: float | None) -> bool:
    """Return whether the binary model can change by one effect at one baseline accuracy."""
    try:
        binary_rates(effect, accuracy)
    except ValueError:
        return False
    return True


class SimulatedItems:
    """An evaluator that scores every item of a rung, drawing a fresh item sample for each study."""

    def __init__(self, truth: ItemTruth, *, rng_seed: int = 0) -> None:
        """Bind the truth and seed the generator that supplies items, seeds, and noise."""
        self.truth = truth
        self.rng_seed = rng_seed
        self._rng = random.Random(rng_seed)
        self._items: dict[str, list[tuple[float, float]]] = {}
        self._held_out_rates = binary_rates(truth.held_out_effect, truth.baseline_accuracy)

    def spec_fingerprint(self) -> dict[str, object]:
        """Return the truth that the study spec hashes."""
        return {"truth": asdict(self.truth), "rng_seed": self.rng_seed}

    def new_study(self) -> None:
        """Forget the item sample so the next study draws its own."""
        self._items = {}

    def _draw_item(self, split: str) -> tuple[float, float]:
        """Draw one item's baseline score and its expected treatment score."""
        rng = self._rng
        effect = self.truth.effect(split)
        if self.truth.model == "continuous":
            return 0.0, rng.gauss(effect, self.truth.item_sd)
        accuracy, gain, loss = self._held_out_rates if split == HELD_OUT else binary_rates(effect, None)
        right = rng.random() < accuracy
        if self.truth.binary_changes == "whole":
            scale = loss if right else gain
            share = _CHANGE_SHARE * scale
            stray = (1.0 - _CHANGE_SHARE) * _STRAY_RATE * scale / (1.0 - share)
            change = _CHANGE_RATE if rng.random() < share else stray
            return (1.0, 1.0 - change) if right else (0.0, change)
        change = _CHANGE_RATE if rng.random() < _CHANGE_SHARE else _STRAY_RATE
        return (1.0, 1.0 - loss * change) if right else (0.0, gain * change)

    def _sample(self, split: str, count: int) -> list[tuple[float, float]]:
        """Return the study's items for one split, drawing them on first use."""
        items = self._items.setdefault(split, [])
        while len(items) < count:
            items.append(self._draw_item(split))
        return items[:count]

    def _treated(self, expected: float, seed_shift: float) -> float:
        """Draw one treated item score around its expected value."""
        if self.truth.model == "continuous":
            return expected + seed_shift + self._rng.gauss(0.0, self.truth.residual_sd)
        return 1.0 if self._rng.random() < expected else 0.0

    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        """Score every item of the rung for one arm and seed, keyed by the item's index in its split."""
        del candidate
        items = self._sample(context.split.name, context.rung.examples)
        if context.arm.name == BASELINE:
            scores = [baseline for baseline, _ in items]
        else:
            shift = self._rng.gauss(0.0, self.truth.seed_sd)
            scores = [self._treated(expected, shift) for _, expected in items]
        info = {"item_scores": dict(enumerate(scores))}
        return EvaluationResult(metrics={"score": statistics.fmean(scores)}, info=info)
