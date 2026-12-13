"""Experimental study specs: gates, statistics, and simulation.

.. warning::

   This module is experimental. Its API may change without a deprecation
   period, and its verdicts are decisions under the assumptions stated in the
   study, not proof of a scientific claim.

This package is the first, stdlib-only step toward executable research studies:
a claim with a known effect model, a frozen evaluation design, a compute ladder
whose rungs are gated by paired t intervals and a power check, and a terminal
confirmed, refuted, killed, unaffordable, unpromising, inadmissible, or
inconclusive verdict.

The main public pieces are:

* :mod:`gepa.oa.study.brief` — a lead's frozen brief and the variants researchers try inside it.
* :mod:`gepa.oa.study.referee` — an outside referee that keeps the held-out items until the confirm rung.
* :mod:`gepa.oa.study.spec` — frozen study specs, arms, splits, and hashing.
* :mod:`gepa.oa.study.ladders` — named screen, scale, and confirm rungs for a ladder.
* :mod:`gepa.oa.study.search` — a search treatment that hands a winner to the ladder.
* :mod:`gepa.oa.study.runner` — preflight, rung, gate, resume, search, and verdict flow.
* :mod:`gepa.oa.study.study_check` — the dry-run report behind ``Study.check()``.
* :mod:`gepa.oa.study.gates` — promote, kill, extend, unaffordable, and unpromising decisions.
* :mod:`gepa.oa.study.ledger` — the hash-chained execution ledger.
* :mod:`gepa.oa.study.stats` — bootstrap, power, and sample-size helpers.
* :mod:`gepa.oa.study.t_test` — the paired t-test used at confirmation.
* :mod:`gepa.oa.study.trend` — the growing-effect slope test.
* :mod:`gepa.oa.study.skew` — the skew check behind a CONFIRMED or REFUTED verdict.
* :mod:`gepa.oa.study.item_interval` — an interval that also counts the choice of evaluation items.
* :mod:`gepa.oa.study.monte_carlo` — simulated seeds run through the real runner.
* :mod:`gepa.oa.study.simulation` and :mod:`gepa.oa.study.trend_simulation` — the published rate tables.
* :mod:`gepa.oa.study.synthetic` — an item-level synthetic evaluator.

Nothing here depends on an LLM, NumPy, or an optional extra.
"""

from gepa.oa.study.brief import Brief, Variant
from gepa.oa.study.deciding import GauntletInternalError
from gepa.oa.study.gates import (
    EffectType,
    GateAction,
    GateConfig,
    GateDecision,
    Verdict,
    decide_gate,
    expected_effect,
)
from gepa.oa.study.ladders import confirm, ladder, scale, screen
from gepa.oa.study.ledger import Ledger, LedgerIntegrityError
from gepa.oa.study.preflight import CheckResult, PreflightCheck, check, split_disjointness_check
from gepa.oa.study.referee import Referee, RefereeError, serve_referee
from gepa.oa.study.registration import register_study
from gepa.oa.study.runner import StudyResult, run_study
from gepa.oa.study.sealed import open_confirm_split
from gepa.oa.study.search import Search
from gepa.oa.study.simulated import SyntheticArmEvaluator
from gepa.oa.study.spec import (
    Arm,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    RunContext,
    RunExcludedError,
    Split,
    Splits,
    Study,
)
from gepa.oa.study.stats import (
    EffectEstimate,
    cluster_bootstrap,
    paired_bootstrap,
    power_of_test,
    required_sample_size,
)
from gepa.oa.study.study_check import StudyCheck, check_study
from gepa.oa.study.synthetic import PairedSample, Rung, SyntheticEffect, SyntheticEvaluator, analyze_sample
from gepa.oa.study.t_test import paired_t_test
from gepa.oa.study.trend import GrowthPower, TrendFit, TrendPoint, fit_trend, growth_power
from gepa.oa.study.verdict import BriefHoldError, SpecChangedError

__all__ = [
    "Arm",
    "Brief",
    "BriefHoldError",
    "Referee",
    "RefereeError",
    "Variant",
    "serve_referee",
    "CheckResult",
    "Claim",
    "EvaluationResult",
    "GauntletInternalError",
    "Guard",
    "Ladder",
    "Ledger",
    "LedgerIntegrityError",
    "PreflightCheck",
    "RunContext",
    "RunExcludedError",
    "Search",
    "SpecChangedError",
    "Split",
    "Splits",
    "Study",
    "StudyResult",
    "StudyCheck",
    "check",
    "check_study",
    "SyntheticArmEvaluator",
    "EffectEstimate",
    "EffectType",
    "GateAction",
    "GateConfig",
    "GateDecision",
    "PairedSample",
    "Rung",
    "SyntheticEffect",
    "SyntheticEvaluator",
    "GrowthPower",
    "TrendFit",
    "TrendPoint",
    "Verdict",
    "analyze_sample",
    "cluster_bootstrap",
    "decide_gate",
    "expected_effect",
    "fit_trend",
    "growth_power",
    "paired_bootstrap",
    "paired_t_test",
    "power_of_test",
    "required_sample_size",
    "open_confirm_split",
    "register_study",
    "run_study",
    "confirm",
    "ladder",
    "scale",
    "screen",
    "split_disjointness_check",
]
