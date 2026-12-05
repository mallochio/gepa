"""Synthetic evaluator and one-study simulation for gate calibration.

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

A study walks the rungs until a gate gives it a terminal verdict. The
synthetic harness gives the gate the model's true cluster-level design SD,
which models a study that froze a good noise estimate in preflight. A
miscalibrated preflight is a separate experiment; this harness isolates the
gate logic and the bootstrap.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

from gepa.oa.study.gates import (
    EffectType,
    GateAction,
    GateConfig,
    GateDecision,
    Verdict,
    decide_gate,
)
from gepa.oa.study.stats import EffectEstimate, cluster_bootstrap, paired_bootstrap


@dataclass(frozen=True)
class Rung:
    """One step of a compute ladder.

    Attributes:
        label: Human-readable name, e.g. ``"screen"``.
        scale: Compute scale of the rung. For ``grows`` effects this is the
            quantity the effect grows with.
        n_items: Number of paired evaluation items.
        n_clusters: Number of seed clusters. Items are assigned round-robin, so
            every cluster has the same size; ``n_items`` must be divisible by
            ``n_clusters``. Set equal to ``n_items`` for an unclustered,
            paired-only design.
        cost: Abstract compute cost, used only for the affordability gate.
        role: ``"screen"`` is the first effect-size filter, ``"scale"`` checks
            that the effect remains positive at a larger scale without
            re-testing the same null, and ``"confirm"`` makes the claim.
    """

    label: str
    scale: float
    n_items: int
    n_clusters: int
    cost: float
    role: str = "screen"

    def __post_init__(self) -> None:
        """Reject invalid labels, roles, sizes, scales, and costs."""
        if not self.label:
            raise ValueError("rung label must not be empty")
        if self.role not in {"screen", "scale", "confirm"}:
            raise ValueError(f"role must be screen, scale, or confirm, got {self.role!r}")
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if self.n_items < 2:
            raise ValueError(f"n_items must be at least 2, got {self.n_items}")
        if self.n_clusters < 2:
            raise ValueError(f"n_clusters must be at least 2, got {self.n_clusters}")
        if self.n_clusters > self.n_items:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot exceed n_items ({self.n_items})")
        if self.n_items % self.n_clusters != 0:
            raise ValueError(f"n_items ({self.n_items}) must be divisible by n_clusters ({self.n_clusters})")
        if self.cost < 0:
            raise ValueError(f"cost must be non-negative, got {self.cost}")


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
        cluster_size = rung.n_items // rung.n_clusters
        return self.effect.cluster_mean_sd(rung.scale, cluster_size)

    def sample(self, rung: Rung, rng: random.Random) -> PairedSample:
        """Draw one paired sample with seed-cluster shocks and scale trends."""
        seed_shocks = [rng.gauss(0.0, self.effect.seed_sd) for _ in range(rung.n_clusters)]
        effect = self.effect.effect_at(rung.scale)
        noise_sd = self.effect.noise_at(rung.scale)
        baseline_shift = self.effect.baseline_scale_slope * math.log(rung.scale)

        baseline: list[float] = []
        treatment: list[float] = []
        cluster_ids: list[int] = []
        for item in range(rung.n_items):
            cluster_id = item % rung.n_clusters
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
    if sample.rung.n_clusters < sample.rung.n_items:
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


@dataclass(frozen=True)
class StudyOutcome:
    """Terminal result of one simulated study."""

    verdict: Verdict
    action: GateAction
    rung_index: int
    rung_label: str
    estimate: float
    ci_low: float
    ci_high: float
    n_units: int
    expected_effect: float
    futility_threshold: float
    power: float
    survived_first_rung: bool

    def as_dict(self) -> dict[str, object]:
        """Return the outcome as a JSON-serializable mapping."""
        return {
            "verdict": self.verdict.value,
            "action": self.action.value,
            "rung_index": self.rung_index,
            "rung_label": self.rung_label,
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_units": self.n_units,
            "expected_effect": self.expected_effect,
            "futility_threshold": self.futility_threshold,
            "power": self.power,
            "survived_first_rung": self.survived_first_rung,
        }


@dataclass(frozen=True)
class SimulatedStudy:
    """A synthetic effect, a compute ladder, and the claim's gate config."""

    effect: SyntheticEffect
    rungs: tuple[Rung, ...]
    config: GateConfig
    budget: float | None = None

    def __post_init__(self) -> None:
        """Reject an empty, unordered, or negative-budget ladder."""
        if not self.rungs:
            raise ValueError("a study needs at least one rung")
        scales = [rung.scale for rung in self.rungs]
        if any(later <= earlier for earlier, later in itertools.pairwise(scales)):
            raise ValueError(f"rung scales must be strictly increasing, got {scales}")
        if self.budget is not None and self.budget < 0:
            raise ValueError(f"budget must be non-negative, got {self.budget}")

    def run(self, rng: random.Random, *, bootstrap_resamples: int = 1000) -> StudyOutcome:
        """Walk the ladder until a terminal gate decision."""
        evaluator = SyntheticEvaluator(self.effect)
        spent = 0.0
        survived_first_rung = True

        for index, rung in enumerate(self.rungs):
            sample = evaluator.sample(rung, rng)
            analysis = analyze_sample(sample, n_resamples=bootstrap_resamples, rng=rng)
            spent += rung.cost

            has_next_rung = index + 1 < len(self.rungs)
            if has_next_rung and self.budget is not None:
                next_cost = self.rungs[index + 1].cost
                next_rung_affordable = spent + next_cost <= self.budget + 1e-12
            else:
                next_rung_affordable = has_next_rung

            decision: GateDecision = decide_gate(
                analysis,
                scale=rung.scale,
                config=self.config,
                effect_type=self.effect.effect_type,
                reference_scale=self.effect.reference_scale,
                growth_exponent=self.effect.growth_exponent,
                design_sd=evaluator.design_sd(rung),
                has_next_rung=has_next_rung,
                next_rung_affordable=next_rung_affordable,
            )

            if index == 0 and decision.action is GateAction.KILL:
                survived_first_rung = False

            if decision.action is not GateAction.EXTEND:
                assert decision.verdict is not None
                return StudyOutcome(
                    verdict=decision.verdict,
                    action=decision.action,
                    rung_index=index,
                    rung_label=rung.label,
                    estimate=analysis.estimate,
                    ci_low=analysis.ci_low,
                    ci_high=analysis.ci_high,
                    n_units=analysis.n_units,
                    expected_effect=decision.expected_effect,
                    futility_threshold=decision.futility_threshold,
                    power=decision.power,
                    survived_first_rung=survived_first_rung,
                )

        raise RuntimeError("study ladder ended without a terminal gate decision")
