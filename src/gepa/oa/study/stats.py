"""Standard-library statistics for gated studies.

The study harness deliberately avoids NumPy/SciPy: a study spec must be
executable anywhere the core GEPA package is installed. Everything here is a
small, auditable implementation of the pieces a gated study needs:

* :func:`paired_bootstrap` — percentile CI for the mean of paired differences.
* :func:`cluster_bootstrap` — percentile CI that resamples whole clusters
  (e.g. seeds) instead of treating correlated observations as independent.
* :func:`power_of_test` — two-sided z-test power for a planned effect.
* :func:`required_sample_size` — smallest integer sample size reaching a power
  target.

All intervals are two-sided at ``confidence`` (default 95%). A study that
promotes on ``ci_low > 0`` therefore spends a 2.5% one-sided type-I rate.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

_NORMAL = statistics.NormalDist()


@dataclass(frozen=True)
class EffectEstimate:
    """A point estimate and percentile bootstrap interval.

    Attributes:
        estimate: Mean paired difference (treatment minus baseline).
        ci_low: Lower percentile of the bootstrap distribution.
        ci_high: Upper percentile of the bootstrap distribution.
        n_units: Number of independent resampling units — observations for a
            paired bootstrap, clusters for a cluster bootstrap.
        unit_sd: Sample standard deviation of the resampling units. For a
            cluster bootstrap this is the spread of cluster means, which is
            the right scale for a cluster-level power calculation.
    """

    estimate: float
    ci_low: float
    ci_high: float
    n_units: int
    unit_sd: float


def _delta(baseline: Sequence[float], treatment: Sequence[float]) -> list[float]:
    """Return paired treatment-minus-baseline differences."""
    if len(baseline) != len(treatment):
        raise ValueError(f"baseline and treatment must have equal length, got {len(baseline)} and {len(treatment)}")
    if not baseline:
        raise ValueError("baseline and treatment must not be empty")
    return [t - b for b, t in zip(baseline, treatment, strict=True)]


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, matching the usual NumPy default."""
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _interval(bootstrap_means: list[float], confidence: float) -> tuple[float, float]:
    """Return the two-sided percentile interval for bootstrap means."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    ordered = sorted(bootstrap_means)
    tail = (1.0 - confidence) / 2.0
    return _percentile(ordered, tail), _percentile(ordered, 1.0 - tail)


def _check_resamples(n_resamples: int) -> None:
    """Reject a bootstrap with fewer than two resamples."""
    if n_resamples < 2:
        raise ValueError(f"n_resamples must be at least 2, got {n_resamples}")


def _rng(rng: random.Random | None) -> random.Random:
    """Return the given generator, or a fresh unseeded one."""
    return random.Random() if rng is None else rng


def paired_bootstrap(
    baseline: Sequence[float],
    treatment: Sequence[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    rng: random.Random | None = None,
) -> EffectEstimate:
    """Percentile bootstrap for the mean paired difference.

    Resampling is over **pairs**. A baseline and treatment value that belong to
    the same evaluation item always travel together, which is what makes a
    paired design legitimate when item difficulty is large and irrelevant.

    Args:
        baseline: Per-item baseline scores.
        treatment: Per-item treatment scores, in the same order.
        n_resamples: Number of bootstrap resamples. 1000 is a reasonable
            default; 300-500 is enough for gate calibration simulations.
        confidence: Two-sided interval confidence.
        rng: Optional seeded :class:`random.Random` for reproducibility.

    Returns:
        An :class:`EffectEstimate` whose ``n_units`` is the number of pairs.
    """
    _check_resamples(n_resamples)
    deltas = _delta(baseline, treatment)
    n = len(deltas)
    estimate = math.fsum(deltas) / n
    generator = _rng(rng)
    bootstrap_means = [sum(generator.choices(deltas, k=n)) / n for _ in range(n_resamples)]
    ci_low, ci_high = _interval(bootstrap_means, confidence)
    unit_sd = statistics.stdev(deltas) if n > 1 else 0.0
    return EffectEstimate(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        n_units=n,
        unit_sd=unit_sd,
    )


def cluster_bootstrap(
    baseline: Sequence[float],
    treatment: Sequence[float],
    cluster_ids: Sequence[Hashable],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    rng: random.Random | None = None,
) -> EffectEstimate:
    """Percentile bootstrap that resamples clusters with replacement.

    Use this when observations share a cluster-level shock — for example,
    several evaluation items replayed under the same random seed. The point
    estimate is the pooled mean difference; each bootstrap replicate draws
    whole clusters and takes the size-weighted mean of their means, so the
    interval reflects between-cluster variability.

    Args:
        baseline: Per-observation baseline scores.
        treatment: Per-observation treatment scores, in the same order.
        cluster_ids: Cluster label for each observation.
        n_resamples: Number of bootstrap resamples.
        confidence: Two-sided interval confidence.
        rng: Optional seeded :class:`random.Random` for reproducibility.

    Returns:
        An :class:`EffectEstimate` whose ``n_units`` is the number of clusters
        and whose ``unit_sd`` is the sample standard deviation of cluster
        means (unweighted).
    """
    _check_resamples(n_resamples)
    deltas = _delta(baseline, treatment)
    if len(cluster_ids) != len(deltas):
        raise ValueError(f"cluster_ids must match the number of observations, got {len(cluster_ids)} and {len(deltas)}")

    grouped: dict[Hashable, list[float]] = {}
    for delta, cluster_id in zip(deltas, cluster_ids, strict=True):
        grouped.setdefault(cluster_id, []).append(delta)
    if len(grouped) < 2:
        raise ValueError("cluster bootstrap needs at least two clusters")

    cluster_means = [math.fsum(values) / len(values) for values in grouped.values()]
    cluster_sizes = [len(values) for values in grouped.values()]
    n_clusters = len(cluster_means)
    total_size = sum(cluster_sizes)
    estimate = math.fsum(mean * size for mean, size in zip(cluster_means, cluster_sizes, strict=True)) / total_size

    generator = _rng(rng)
    equal_sizes = len(set(cluster_sizes)) == 1
    bootstrap_means: list[float] = []
    if equal_sizes:
        for _ in range(n_resamples):
            picked = generator.choices(cluster_means, k=n_clusters)
            bootstrap_means.append(sum(picked) / n_clusters)
    else:
        for _ in range(n_resamples):
            picks = [generator.randrange(n_clusters) for _ in range(n_clusters)]
            numerator = sum(cluster_means[i] * cluster_sizes[i] for i in picks)
            denominator = sum(cluster_sizes[i] for i in picks)
            bootstrap_means.append(numerator / denominator)

    ci_low, ci_high = _interval(bootstrap_means, confidence)
    unit_sd = statistics.stdev(cluster_means) if n_clusters > 1 else 0.0
    return EffectEstimate(
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        n_units=n_clusters,
        unit_sd=unit_sd,
    )


def power_of_test(effect: float, sd: float, n: int, alpha: float = 0.05) -> float:
    """Power of a two-sided one-sample z-test.

    This treats ``sd`` as a *frozen design* standard deviation rather than a
    value re-estimated at every rung. Re-estimating it makes the power gate a
    random post-hoc quantity and costs real power; a study should freeze its
    noise assumption in preflight.

    Args:
        effect: True (or planned) mean effect.
        sd: Standard deviation of one independent unit.
        n: Number of independent units.
        alpha: Two-sided significance level.

    Returns:
        Probability of rejecting the null hypothesis.
    """
    if sd <= 0:
        raise ValueError(f"sd must be positive, got {sd}")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    z_stat = abs(effect) * math.sqrt(n) / sd
    critical = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    return _NORMAL.cdf(z_stat - critical) + _NORMAL.cdf(-z_stat - critical)


def required_sample_size(
    effect: float,
    sd: float,
    *,
    alpha: float = 0.05,
    target_power: float = 0.8,
    max_n: int = 10_000_000,
) -> int:
    """Smallest independent-unit sample size reaching ``target_power``.

    The closed-form normal approximation is only a starting point: because the
    two-sided power function is not exactly the one-sided approximation used to
    derive it, this function steps upward until :func:`power_of_test` actually
    reaches the target. That keeps planning and gate calculations consistent.
    """
    if effect <= 0:
        raise ValueError(f"effect must be positive, got {effect}")
    if sd <= 0:
        raise ValueError(f"sd must be positive, got {sd}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not alpha < target_power < 1.0:
        raise ValueError(f"target_power must be in (alpha, 1), got {target_power}")

    critical = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    target_z = _NORMAL.inv_cdf(target_power)
    n = max(2, math.ceil(((critical + target_z) * sd / effect) ** 2))
    while n <= max_n and power_of_test(effect, sd, n, alpha) < target_power:
        n += 1
    if n > max_n:
        raise ValueError(f"required sample size exceeds max_n={max_n}")
    return n
