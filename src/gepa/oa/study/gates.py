"""One gate implementation for screening, scaling, and futility decisions.

A study walks a ladder of increasing compute. At each rung it computes a paired
interval and asks one question: promote, kill, extend, or stop because the next
rung is unaffordable. The gate is deliberately conservative about confirmation:
only the first screen may kill for a small effect, later screens promote on a
positive point estimate, and the confirm rung uses a paired t-test.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gepa.oa.study.stats import EffectEstimate, power_of_test, required_sample_size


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
    """Claim-level decision thresholds."""

    smallest_effect: float
    alpha: float = 0.05
    target_power: float = 0.8
    futility_fraction: float = 0.5
    sd_safety_margin: float = 1.05
    max_seeds: int | None = None
    effect_type: EffectType = EffectType.CONSTANT
    reference_scale: float = 1.0
    growth_exponent: float = 0.5

    def __post_init__(self) -> None:
        """Reject thresholds outside their ranges."""
        if self.smallest_effect <= 0:
            raise ValueError(f"smallest_effect must be positive, got {self.smallest_effect}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not 0.0 < self.target_power < 1.0:
            raise ValueError(f"target_power must be in (0, 1), got {self.target_power}")
        if not 0.0 <= self.futility_fraction < 1.0:
            raise ValueError(f"futility_fraction must be in [0, 1), got {self.futility_fraction}")
        if self.sd_safety_margin < 1.0:
            raise ValueError(f"sd_safety_margin must be at least 1, got {self.sd_safety_margin}")
        if self.max_seeds is not None and self.max_seeds < 2:
            raise ValueError(f"max_seeds must be at least 2, got {self.max_seeds}")


@dataclass(frozen=True)
class GateDecision:
    """Outcome of applying the gates at one rung."""

    action: GateAction
    verdict: Verdict | None
    reason: str
    expected_effect: float
    futility_threshold: float
    power: float
    required_seeds: int


def expected_effect(
    effect_type: EffectType,
    smallest_effect: float,
    scale: float,
    reference_scale: float,
    growth_exponent: float,
) -> float:
    """Return the expected effect at ``scale`` under the claim's effect model."""
    if smallest_effect <= 0:
        raise ValueError(f"smallest_effect must be positive, got {smallest_effect}")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if reference_scale <= 0:
        raise ValueError(f"reference_scale must be positive, got {reference_scale}")
    if effect_type is EffectType.CONSTANT:
        return smallest_effect
    if effect_type is EffectType.GROWS:
        if growth_exponent <= 0:
            raise ValueError(f"grows effects need a positive growth_exponent, got {growth_exponent}")
        return smallest_effect * (scale / reference_scale) ** growth_exponent
    raise ValueError(f"unknown effect type: {effect_type!r}")


def _measured_sd(analysis: EffectEstimate, design_sd: float, inflation: float) -> float:
    """Return the planning SD, inflated for sampling noise."""
    del analysis
    return design_sd * inflation


def _stop_or_continue(
    *,
    reason: str,
    expected: float,
    threshold: float,
    power: float,
    required: int,
    has_next_rung: bool,
    next_rung_affordable: bool,
) -> GateDecision:
    """Return an extend decision, or unaffordable when no next rung fits."""
    if has_next_rung and next_rung_affordable:
        return GateDecision(GateAction.EXTEND, None, f"extend: {reason}", expected, threshold, power, required)
    blocker = "ladder exhausted" if not has_next_rung else "next rung exceeds budget"
    return GateDecision(
        GateAction.UNAFFORDABLE,
        Verdict.UNAFFORDABLE,
        f"unaffordable ({blocker}): {reason}",
        expected,
        threshold,
        power,
        required,
    )


def _power_gate(
    expected: float, threshold: float, sd: float, analysis: EffectEstimate, config: GateConfig
) -> tuple[GateDecision | None, float, int]:
    """Return an unaffordable decision if the seed cap cannot reach power."""
    power = power_of_test(expected, sd, analysis.n_units, config.alpha)
    required = required_sample_size(expected, sd, alpha=config.alpha, target_power=config.target_power)
    max_seeds = config.max_seeds if config.max_seeds is not None else analysis.n_units
    if required > max_seeds:
        decision = GateDecision(
            GateAction.UNAFFORDABLE,
            Verdict.UNAFFORDABLE,
            f"power check needs {required} seeds, cap is {max_seeds}",
            expected,
            threshold,
            power,
            required,
        )
        return decision, power, required
    return None, power, required


def _first_screen(
    analysis: EffectEstimate,
    expected: float,
    threshold: float,
    power: float,
    required: int,
    effect_type: EffectType,
) -> GateDecision:
    """Apply the first screen's lenient promote and effect-size kill rules."""
    if effect_type is EffectType.CONSTANT and analysis.ci_high < expected:
        reason = f"first-screen upper bound {analysis.ci_high:.4g} is below smallest_effect {expected:.4g}"
        return GateDecision(GateAction.KILL, Verdict.KILLED, reason, expected, threshold, power, required)
    if analysis.estimate <= 0:
        return GateDecision(
            GateAction.UNAFFORDABLE,
            Verdict.UNAFFORDABLE,
            "first-screen point estimate is non-positive",
            expected,
            threshold,
            power,
            required,
        )
    return GateDecision(
        GateAction.PROMOTE, None, "first-screen bound reached smallest_effect", expected, threshold, power, required
    )


def _later_screen(
    analysis: EffectEstimate,
    expected: float,
    threshold: float,
    power: float,
    required: int,
    config: GateConfig,
    has_next_rung: bool,
    next_rung_affordable: bool,
) -> GateDecision:
    """Apply a later screen's positive-estimate and power rules."""
    if analysis.estimate <= 0:
        reason = f"later rung point estimate {analysis.estimate:.4g} is non-positive"
        return GateDecision(GateAction.UNAFFORDABLE, Verdict.UNAFFORDABLE, reason, expected, threshold, power, required)
    if power < config.target_power:
        return _stop_or_continue(
            reason=f"design power {power:.3f} < target {config.target_power:.3f}",
            expected=expected,
            threshold=threshold,
            power=power,
            required=required,
            has_next_rung=has_next_rung,
            next_rung_affordable=next_rung_affordable,
        )
    return GateDecision(GateAction.PROMOTE, None, "guards hold at the later rung", expected, threshold, power, required)


def _apply_screen(
    analysis: EffectEstimate,
    expected: float,
    threshold: float,
    power: float,
    required: int,
    config: GateConfig,
    first_screen: bool,
    has_next_rung: bool,
    next_rung_affordable: bool,
) -> GateDecision:
    """Route a rung to the first-screen or later-screen rules."""
    if first_screen:
        return _first_screen(analysis, expected, threshold, power, required, config.effect_type)
    return _later_screen(
        analysis,
        expected,
        threshold,
        power,
        required,
        config,
        has_next_rung,
        next_rung_affordable,
    )


def decide_gate(
    analysis: EffectEstimate,
    *,
    scale: float,
    config: GateConfig,
    design_sd: float,
    has_next_rung: bool,
    next_rung_affordable: bool,
    first_screen: bool = True,
    guard_violations: tuple[str, ...] = (),
) -> GateDecision:
    """Apply the promote, kill, extend, and unaffordable rules at one rung."""
    if design_sd <= 0:
        raise ValueError(f"design_sd must be positive, got {design_sd}")
    expected = expected_effect(
        config.effect_type, config.smallest_effect, scale, config.reference_scale, config.growth_exponent
    )
    threshold = config.futility_fraction * expected
    sd = _measured_sd(analysis, design_sd, config.sd_safety_margin)
    decision, power, required = _power_gate(expected, threshold, sd, analysis, config)
    if decision is not None:
        return decision
    if guard_violations:
        reason = "guard violated: " + "; ".join(guard_violations)
        return GateDecision(GateAction.KILL, Verdict.KILLED, reason, expected, threshold, power, required)
    return _apply_screen(
        analysis, expected, threshold, power, required, config, first_screen, has_next_rung, next_rung_affordable
    )
