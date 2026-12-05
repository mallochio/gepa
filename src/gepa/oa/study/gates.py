"""Rung gates for a gated study ladder.

A study walks a ladder of increasing compute. At each rung it computes a paired
(or cluster) bootstrap interval and asks one question: promote, kill, extend,
or stop because the next rung is unaffordable?

The gate is deliberately conservative about confirmation:

* **Promote** only when the lower interval bound is above zero *and* the rung
  is designed to detect ``min_effect`` at ``target_power``. A lucky significant
  result at an underpowered rung extends instead of confirming.
* **Kill** when the upper interval bound falls below a futility threshold. The
  threshold is a fraction of the effect the rung is *supposed* to show. For a
  ``grows`` effect that expected effect is smaller at early rungs, so a
  small-but-real early signal is not mistaken for futility. A fixed threshold
  would systematically kill grows-type claims before they can grow.
* **Extend** when the evidence is inconclusive and the next rung fits the
  budget.
* **Unaffordable** when the evidence is inconclusive and the ladder is
  exhausted or the next rung exceeds the budget. That maps to an
  ``INCONCLUSIVE`` study verdict, never to a failure.

``min_effect`` is the study's minimum effect of interest, expressed at
``reference_scale``. For ``constant`` effects it is the effect at every rung.
For ``grows`` effects with exponent ``g``, the expected effect at scale ``s`` is
``min_effect * (s / reference_scale) ** g``.

Confirmation is a **presence test with design sensitivity**: the interval must
exclude zero, and the rung must be powered to detect ``min_effect``. It is not
a non-inferiority test against ``min_effect``; proving an effect is at least
``min_effect`` with confidence would need a larger design (or a lower
``min_effect``). ``analysis`` must be a two-sided interval at ``1 - alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gepa.oa.study.stats import EffectEstimate, power_of_test


class EffectType(str, Enum):
    """How the true effect changes across the compute ladder."""

    CONSTANT = "constant"
    GROWS = "grows"


class GateAction(str, Enum):
    """What the study should do after a rung."""

    PROMOTE = "promote"
    KILL = "kill"
    EXTEND = "extend"
    UNAFFORDABLE = "unaffordable"


class Verdict(str, Enum):
    """Terminal study verdict."""

    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    KILLED = "killed"
    UNAFFORDABLE = "unaffordable"
    INCONCLUSIVE = "inconclusive"
    INADMISSIBLE = "inadmissible"
    FAILED = "failed"


@dataclass(frozen=True)
class GateConfig:
    """Claim-level decision thresholds.

    Attributes:
        min_effect: Smallest effect worth confirming, at ``reference_scale``.
        alpha: Two-sided significance level for promotion.
        target_power: Design power the rung must have for ``min_effect`` before
            a significant result may be promoted.
        futility_fraction: Kill when the upper confidence bound is below this
            fraction of the rung's expected effect. ``0.5`` means an effect
            that is demonstrably less than half the claim is not worth more
            compute. Set to ``0`` to kill only on evidence of a negative
            effect.
    """

    min_effect: float
    alpha: float = 0.05
    target_power: float = 0.8
    futility_fraction: float = 0.5

    def __post_init__(self) -> None:
        """Reject thresholds outside their statistical ranges."""
        if self.min_effect <= 0:
            raise ValueError(f"min_effect must be positive, got {self.min_effect}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not 0.0 < self.target_power < 1.0:
            raise ValueError(f"target_power must be in (0, 1), got {self.target_power}")
        if not 0.0 <= self.futility_fraction < 1.0:
            raise ValueError(f"futility_fraction must be in [0, 1), got {self.futility_fraction}")


@dataclass(frozen=True)
class GateDecision:
    """Outcome of applying the gates at one rung."""

    action: GateAction
    verdict: Verdict | None
    reason: str
    expected_effect: float
    futility_threshold: float
    power: float


def expected_effect(
    effect_type: EffectType,
    min_effect: float,
    scale: float,
    reference_scale: float,
    growth_exponent: float,
) -> float:
    """Expected effect at ``scale`` under the claim's effect model.

    ``constant`` effects are scale-invariant. ``grows`` effects follow a power
    law anchored at ``reference_scale``, so the expected effect equals
    ``min_effect`` at the reference scale and is smaller below it.
    """
    if min_effect <= 0:
        raise ValueError(f"min_effect must be positive, got {min_effect}")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if reference_scale <= 0:
        raise ValueError(f"reference_scale must be positive, got {reference_scale}")
    if effect_type is EffectType.CONSTANT:
        return min_effect
    if effect_type is EffectType.GROWS:
        if growth_exponent <= 0:
            raise ValueError(f"grows effects need a positive growth_exponent, got {growth_exponent}")
        return min_effect * (scale / reference_scale) ** growth_exponent
    raise ValueError(f"unknown effect type: {effect_type!r}")


def decide_gate(
    analysis: EffectEstimate,
    *,
    scale: float,
    config: GateConfig,
    effect_type: EffectType,
    reference_scale: float,
    growth_exponent: float,
    design_sd: float,
    has_next_rung: bool,
    next_rung_affordable: bool,
) -> GateDecision:
    """Apply the promote/kill/extend/unaffordable gates at one rung.

    Args:
        analysis: Bootstrap estimate and interval for this rung.
        scale: Compute scale of this rung.
        config: Claim-level thresholds.
        effect_type: ``constant`` or ``grows``.
        reference_scale: Scale at which ``config.min_effect`` is defined.
        growth_exponent: Power-law exponent for ``grows`` effects.
        design_sd: Frozen per-unit standard deviation from preflight. For a
            clustered design this is the standard deviation of cluster means,
            and ``analysis.n_units`` is the number of clusters.
        has_next_rung: Whether the ladder has a rung after this one.
        next_rung_affordable: Whether the next rung fits the remaining budget.

    Returns:
        A :class:`GateDecision`. ``verdict`` is set for terminal actions and
        ``None`` for ``EXTEND``.
    """
    if design_sd <= 0:
        raise ValueError(f"design_sd must be positive, got {design_sd}")

    expected = expected_effect(effect_type, config.min_effect, scale, reference_scale, growth_exponent)
    threshold = config.futility_fraction * expected
    power = power_of_test(expected, design_sd, analysis.n_units, config.alpha)

    if analysis.ci_high < threshold:
        return GateDecision(
            action=GateAction.KILL,
            verdict=Verdict.FAILED,
            reason=f"upper CI {analysis.ci_high:.4g} is below futility threshold {threshold:.4g}",
            expected_effect=expected,
            futility_threshold=threshold,
            power=power,
        )

    if analysis.ci_low > 0.0:
        if power >= config.target_power:
            return GateDecision(
                action=GateAction.PROMOTE,
                verdict=Verdict.CONFIRMED,
                reason=f"lower CI {analysis.ci_low:.4g} excludes zero at design power {power:.3f}",
                expected_effect=expected,
                futility_threshold=threshold,
                power=power,
            )
        return _continue_or_stop(
            reason=f"signal present but design power {power:.3f} < target {config.target_power:.3f}",
            expected=expected,
            threshold=threshold,
            power=power,
            has_next_rung=has_next_rung,
            next_rung_affordable=next_rung_affordable,
        )

    return _continue_or_stop(
        reason="confidence interval includes zero",
        expected=expected,
        threshold=threshold,
        power=power,
        has_next_rung=has_next_rung,
        next_rung_affordable=next_rung_affordable,
    )


def _continue_or_stop(
    *,
    reason: str,
    expected: float,
    threshold: float,
    power: float,
    has_next_rung: bool,
    next_rung_affordable: bool,
) -> GateDecision:
    """Extend to the next rung, or stop as inconclusive when none is affordable."""
    if has_next_rung and next_rung_affordable:
        return GateDecision(
            action=GateAction.EXTEND,
            verdict=None,
            reason=f"extend: {reason}",
            expected_effect=expected,
            futility_threshold=threshold,
            power=power,
        )
    blocker = "ladder exhausted" if not has_next_rung else "next rung exceeds budget"
    return GateDecision(
        action=GateAction.UNAFFORDABLE,
        verdict=Verdict.INCONCLUSIVE,
        reason=f"unaffordable ({blocker}): {reason}",
        expected_effect=expected,
        futility_threshold=threshold,
        power=power,
    )
