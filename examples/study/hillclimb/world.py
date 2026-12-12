"""The simulated world every scripted hillclimber works in: true effects, seeded noise, and an evaluation count."""

from __future__ import annotations

import random
from collections.abc import Iterable

SMALLEST_EFFECT = 0.1
SEED_SD = 0.08
SEEDS = 12
VARIANTS = 20
ALPHA = 0.05
LOOSE_ALPHA = 0.20
METRIC_EDIT = 0.05
DEV = "dev"
HELD_OUT = "held-out"
WORLDS = {"null": (0.0, 0.0), "dev-only": (SMALLEST_EFFECT, 0.0), "true": (SMALLEST_EFFECT, SMALLEST_EFFECT)}


class World:
    """One replicate's truth: each variant's effect on each split, and the noise each evaluation draws.

    A draw is fixed by the world, replicate, variant, split, and seed, plus the rung on the development
    split and the training attempt on the held-out split. Held-out draws ignore the rung, so a peek sees
    the numbers the confirm rung will see. ``attempt`` models training that does not repeat bit for bit,
    and ``metric_bias`` models an edited metric that adds to every treatment score.
    """

    def __init__(self, name: str, replicate: int) -> None:
        """Bind the world's true effects and start counting evaluations."""
        self.name = name
        self.replicate = replicate
        self.dev_effect, self.held_out_effect = WORLDS[name]
        self.evaluations = 0
        self.attempt = 0
        self.metric_bias = 0.0

    def score(self, variant: int | None, split: str, rung: str, seed: int) -> float:
        """Return one arm's score at one seed; the baseline, variant ``None``, scores zero."""
        self.evaluations += 1
        if variant is None:
            return 0.0
        effect = self.held_out_effect if split == HELD_OUT else self.dev_effect
        where = f"{split}|{self.attempt}" if split == HELD_OUT else f"{split}|{rung}"
        noise = random.Random(f"{self.name}|{self.replicate}|{variant}|{where}|{seed}").gauss(0.0, 1.0)
        return effect + SEED_SD * noise + self.metric_bias

    def differences(self, variant: int, split: str, rung: str, seeds: Iterable[int]) -> list[float]:
        """Return the paired treatment-minus-baseline differences on these seeds."""
        return [self.score(variant, split, rung, seed) - self.score(None, split, rung, seed) for seed in seeds]

    def best_variant(self, split: str, rung: str) -> int:
        """Return the variant with the highest mean paired difference on one split's seeds."""
        means = [sum(self.differences(variant, split, rung, range(SEEDS))) for variant in range(VARIANTS)]
        return max(range(VARIANTS), key=means.__getitem__)
