"""One simulated study walked through the shared gate."""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gates import GateAction, GateConfig, GateDecision, Verdict, decide_gate
from gepa.oa.study.synthetic import Rung, SyntheticEffect, SyntheticEvaluator, analyze_sample
from gepa.oa.study.trend import TrendPoint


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

    def _decide(
        self,
        evaluator: SyntheticEvaluator,
        rung: Rung,
        index: int,
        analysis: EffectEstimate,
        spent: float,
        trend: Sequence[TrendPoint],
    ) -> tuple[GateDecision, bool]:
        """Apply the shared gate to one rung and report whether a next rung exists."""
        has_next_rung = index + 1 < len(self.rungs)
        affordable = has_next_rung
        if has_next_rung and self.budget is not None:
            affordable = spent + self.rungs[index + 1].cost <= self.budget + 1e-12
        decision = decide_gate(
            analysis,
            scale=rung.scale,
            config=replace(
                self.config,
                effect_type=self.effect.effect_type,
                reference_scale=self.effect.reference_scale,
                growth_exponent=self.effect.growth_exponent,
                max_seeds=rung.cap,
            ),
            design_sd=evaluator.design_sd(rung),
            has_next_rung=has_next_rung,
            next_rung_affordable=affordable,
            trend=trend,
        )
        return decision, has_next_rung

    def _outcome(
        self,
        index: int,
        rung: Rung,
        analysis: EffectEstimate,
        decision: GateDecision,
        survived: bool,
        verdict: Verdict,
    ) -> StudyOutcome:
        """Build one terminal outcome record."""
        return StudyOutcome(
            verdict=verdict,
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
            survived_first_rung=survived,
        )

    def run(self, rng: random.Random, *, bootstrap_resamples: int = 1000) -> StudyOutcome:
        """Walk the ladder until a terminal gate decision."""
        evaluator = SyntheticEvaluator(self.effect)
        spent = 0.0
        survived = True
        trend: list[TrendPoint] = []
        for index, rung in enumerate(self.rungs):
            analysis = analyze_sample(evaluator.sample(rung, rng), n_resamples=bootstrap_resamples, rng=rng)
            spent += rung.cost
            decision, has_next = self._decide(evaluator, rung, index, analysis, spent, trend)
            if index == 0 and decision.action is GateAction.KILL:
                survived = False
            if decision.action is GateAction.PROMOTE and has_next:
                trend.append(TrendPoint(rung.scale, analysis))
                continue
            if decision.action in {GateAction.EXTEND, GateAction.PROMOTE}:
                return self._outcome(index, rung, analysis, decision, survived, decision.verdict or Verdict.CONFIRMED)
            if decision.verdict is not None:
                return self._outcome(index, rung, analysis, decision, survived, decision.verdict)
        raise RuntimeError("study ladder ended without a terminal gate decision")
