"""Item-level synthetic evaluator for tests and examples.

The model is intentionally simple and fully auditable:

* Each evaluation item has a baseline score made of a shared difficulty, a
  scale trend, and item noise.
* A treatment arm is paired on the same item: ``treatment = baseline + delta``.
* ``delta`` is the true effect plus a seed-level shock shared by every item in
  that seed cluster, plus item noise. The seed shock is what makes a cluster
  bootstrap necessary; ignoring it understates uncertainty.
* ``constant`` effects are the same at every rung. ``grows`` effects follow a
  power law in the rung's compute scale and reach the nominal magnitude at the
  reference (usually final) rung.

The published error rates do not come from this model. They come from
:mod:`gepa.oa.study.monte_carlo`, which runs simulated seeds through the real
runner.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from gepa.oa.study.gates import (
    EffectType,
)
from gepa.oa.study.stats import EffectEstimate, cluster_bootstrap, paired_bootstrap


@dataclass(frozen=True)
class Rung:
    """One step of a compute ladder.

    Attributes:
        label: Human-readable name, e.g. ``"screen"``.
        scale: Compute scale of the rung. For ``grows`` effects this is the
            quantity the effect grows with.
        examples: Number of paired evaluation items.
        seeds: Number of seed clusters in the first batch. Items are assigned
            round-robin, so every cluster has the same size; ``examples`` must
            be divisible by the seed cap. Set equal to ``examples`` for an
            unclustered, paired-only design.
        cost: Abstract compute cost of the first seed batch, used only for the
            affordability gate. A rung that runs up to its seed cap costs
            ``cost * seed_cap / seeds``.
        role: ``"screen"`` is the first effect-size filter, ``"scale"`` checks
            that the effect remains positive at a larger scale without
            re-testing the same null, and ``"confirm"`` makes the claim.
        seed_cap: Largest number of seeds the rung may run after the gate asks
            for more power. Defaults to ``seeds``, which keeps the rung fixed.
    """

    label: str
    scale: float
    examples: int
    seeds: int
    cost: float
    role: str = "screen"
    seed_cap: int | None = None

    def __post_init__(self) -> None:
        """Reject invalid labels, roles, sizes, scales, costs, and seed caps."""
        if not self.label:
            raise ValueError("rung label must not be empty")
        if self.role not in {"screen", "scale", "confirm"}:
            raise ValueError(f"role must be screen, scale, or confirm, got {self.role!r}")
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if self.examples < 2:
            raise ValueError(f"examples must be at least 2, got {self.examples}")
        if self.seeds < 2:
            raise ValueError(f"seeds must be at least 2, got {self.seeds}")
        if self.seeds > self.examples:
            raise ValueError(f"seeds ({self.seeds}) cannot exceed examples ({self.examples})")
        cap = self.seeds if self.seed_cap is None else self.seed_cap
        if cap < self.seeds:
            raise ValueError(f"seed_cap ({cap}) must be at least seeds ({self.seeds}); raise the cap or lower seeds")
        if cap > self.examples:
            raise ValueError(
                f"seed_cap ({cap}) cannot exceed examples ({self.examples}); add examples or lower the cap"
            )
        if self.examples % cap != 0:
            raise ValueError(self._indivisible_message(cap))
        if self.cost < 0:
            raise ValueError(f"cost must be non-negative, got {self.cost}")

    @property
    def cap(self) -> int:
        """Return the seed cap, defaulting to the first batch's seed count."""
        return self.seeds if self.seed_cap is None else self.seed_cap

    @property
    def full_cost(self) -> float:
        """Return the cost of running the rung up to its seed cap."""
        return self.cost * self.cap / self.seeds

    def _indivisible_message(self, cap: int) -> str:
        """Return how to fix items that do not divide by the seed count, or by an explicit seed cap."""
        if self.seed_cap is not None:
            return (
                f"examples ({self.examples}) must be divisible by the seed cap ({cap}); add examples or lower seed_cap"
            )
        nearest = min(
            (count for count in range(2, self.examples + 1) if self.examples % count == 0),
            key=lambda count: (abs(count - self.seeds), count),
        )
        padded = -(-self.examples // self.seeds) * self.seeds
        return (
            f"items ({self.examples}) must be divisible by seeds ({self.seeds}); change seeds to {nearest}, "
            f"which divides {self.examples}, or items to {padded}, a multiple of {self.seeds}"
        )


@dataclass(frozen=True)
class SyntheticEffect:
    """Ground truth for a synthetic study.

    Attributes:
        effect_type: ``constant`` or ``grows``.
        magnitude: True effect at ``reference_scale``.
        reference_scale: Scale at which ``magnitude`` is defined.
        growth_exponent: Power-law exponent for ``grows`` effects.
        item_sd: Standard deviation of the paired difference noise per item.
        seed_sd: Standard deviation of the cluster-level shock.
        baseline_mean: Baseline score at scale 1.
        baseline_sd: Standard deviation of item-level baseline noise.
        item_difficulty_sd: Standard deviation of shared item difficulty.
        baseline_scale_slope: Baseline shift per natural log of scale. This
            models a scale trend in absolute scores; paired deltas are
            unaffected because both arms share the baseline.
        noise_scale_slope: Exponent scaling ``item_sd`` with scale. ``0`` keeps
            noise constant; positive values model noisier larger rungs.
    """

    effect_type: EffectType
    magnitude: float
    reference_scale: float
    growth_exponent: float = 0.5
    item_sd: float = 0.5
    seed_sd: float = 0.2
    baseline_mean: float = 0.5
    baseline_sd: float = 1.0
    item_difficulty_sd: float = 1.0
    baseline_scale_slope: float = 0.0
    noise_scale_slope: float = 0.0

    def __post_init__(self) -> None:
        """Reject invalid effect magnitudes and noise scales."""
        if self.magnitude < 0:
            raise ValueError(f"magnitude must be non-negative, got {self.magnitude}")
        if self.reference_scale <= 0:
            raise ValueError(f"reference_scale must be positive, got {self.reference_scale}")
        if self.effect_type is EffectType.GROWS and self.growth_exponent <= 0:
            raise ValueError(f"grows effects need a positive growth_exponent, got {self.growth_exponent}")
        if self.item_sd <= 0:
            raise ValueError(f"item_sd must be positive, got {self.item_sd}")
        if self.seed_sd < 0:
            raise ValueError(f"seed_sd must be non-negative, got {self.seed_sd}")
        if self.baseline_sd <= 0:
            raise ValueError(f"baseline_sd must be positive, got {self.baseline_sd}")
        if self.item_difficulty_sd < 0:
            raise ValueError(f"item_difficulty_sd must be non-negative, got {self.item_difficulty_sd}")

    def effect_at(self, scale: float) -> float:
        """Return the true effect at a compute scale."""
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if self.effect_type is EffectType.CONSTANT:
            return self.magnitude
        return self.magnitude * (scale / self.reference_scale) ** self.growth_exponent

    def noise_at(self, scale: float) -> float:
        """Return the item-noise standard deviation at a compute scale."""
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        return self.item_sd * scale**self.noise_scale_slope

    def cluster_mean_sd(self, scale: float, cluster_size: int) -> float:
        """Standard deviation of a cluster mean under this model."""
        if cluster_size <= 0:
            raise ValueError(f"cluster_size must be positive, got {cluster_size}")
        return math.sqrt(self.seed_sd**2 + self.noise_at(scale) ** 2 / cluster_size)


@dataclass(frozen=True)
class PairedSample:
    """One rung's paired evaluation."""

    rung: Rung
    baseline: tuple[float, ...]
    treatment: tuple[float, ...]
    cluster_ids: tuple[int, ...]

    @property
    def deltas(self) -> list[float]:
        """Return treatment-minus-baseline differences per item."""
        return [treatment - baseline for baseline, treatment in zip(self.baseline, self.treatment, strict=True)]


class SyntheticEvaluator:
    """Draw paired baseline/treatment scores from a known effect model."""

    def __init__(self, effect: SyntheticEffect) -> None:
        """Bind the known effect model used to draw samples."""
        self.effect = effect

    def design_sd(self, rung: Rung) -> float:
        """Frozen per-unit SD the gate should use for its power check."""
        cluster_size = rung.examples // rung.cap
        return self.effect.cluster_mean_sd(rung.scale, cluster_size)

    def sample(self, rung: Rung, rng: random.Random) -> PairedSample:
        """Draw one paired sample with seed-cluster shocks and scale trends."""
        seed_shocks = [rng.gauss(0.0, self.effect.seed_sd) for _ in range(rung.cap)]
        effect = self.effect.effect_at(rung.scale)
        noise_sd = self.effect.noise_at(rung.scale)
        baseline_shift = self.effect.baseline_scale_slope * math.log(rung.scale)

        baseline: list[float] = []
        treatment: list[float] = []
        cluster_ids: list[int] = []
        for item in range(rung.examples):
            cluster_id = item % rung.cap
            difficulty = rng.gauss(0.0, self.effect.item_difficulty_sd)
            base = self.effect.baseline_mean + baseline_shift + difficulty + rng.gauss(0.0, self.effect.baseline_sd)
            delta = effect + seed_shocks[cluster_id] + rng.gauss(0.0, noise_sd)
            baseline.append(base)
            treatment.append(base + delta)
            cluster_ids.append(cluster_id)

        return PairedSample(
            rung=rung,
            baseline=tuple(baseline),
            treatment=tuple(treatment),
            cluster_ids=tuple(cluster_ids),
        )


def analyze_sample(
    sample: PairedSample,
    *,
    n_resamples: int = 1000,
    rng: random.Random | None = None,
) -> EffectEstimate:
    """Bootstrap a sample with the resampling unit its design requires.

    A clustered design resamples clusters. A paired-only design (one item per
    cluster) resamples pairs; with singleton clusters the two are equivalent,
    but the paired path is faster and states the design plainly.
    """
    if sample.rung.seeds < sample.rung.examples:
        return cluster_bootstrap(
            sample.baseline,
            sample.treatment,
            sample.cluster_ids,
            n_resamples=n_resamples,
            rng=rng,
        )
    return paired_bootstrap(
        sample.baseline,
        sample.treatment,
        n_resamples=n_resamples,
        rng=rng,
    )
