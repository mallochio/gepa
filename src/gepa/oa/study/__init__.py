"""Experimental study specs: gates, statistics, and simulation.

This package is the first, stdlib-only step toward executable research studies:
a claim with a known effect model, a frozen evaluation design, a compute ladder
whose rungs are gated by paired bootstrap intervals and a power check, and a
terminal pass/fail/inconclusive verdict.

The public pieces are:

* :mod:`gepa.oa.study.stats` — paired and cluster bootstrap, power, sample size.
* :mod:`gepa.oa.study.gates` — promote, kill, extend, and unaffordable gates for
  constant and grows effects.
* :mod:`gepa.oa.study.synthetic` — a synthetic evaluator with seed noise and
  scale trends, plus a one-study simulator.
* :mod:`gepa.oa.study.harness` — the Monte Carlo calibration harness and CLI.

Nothing here depends on an LLM, NumPy, or an optional extra.
"""

from gepa.oa.study.gates import (
    EffectType,
    GateAction,
    GateConfig,
    GateDecision,
    Verdict,
    decide_gate,
    expected_effect,
)
from gepa.oa.study.stats import (
    EffectEstimate,
    cluster_bootstrap,
    paired_bootstrap,
    power_of_test,
    required_sample_size,
)
from gepa.oa.study.synthetic import (
    PairedSample,
    Rung,
    SimulatedStudy,
    StudyOutcome,
    SyntheticEffect,
    SyntheticEvaluator,
    analyze_sample,
)

__all__ = [
    "EffectEstimate",
    "EffectType",
    "GateAction",
    "GateConfig",
    "GateDecision",
    "PairedSample",
    "Rung",
    "SimulatedStudy",
    "StudyOutcome",
    "SyntheticEffect",
    "SyntheticEvaluator",
    "Verdict",
    "analyze_sample",
    "cluster_bootstrap",
    "decide_gate",
    "expected_effect",
    "paired_bootstrap",
    "power_of_test",
    "required_sample_size",
]
