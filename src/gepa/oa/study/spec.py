"""Frozen specification for a study.

The spec is deliberately small: a baseline and one treatment arm, a frozen
evaluator, development and held-out splits, preflight checks, a gated ladder,
and a claim. The treatment is either fixed or produced by a search. ``spec_hash``
covers every field plus the evaluator and preflight source, so the ledger can
detect a changed spec at resume or verdict time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from gepa.oa.study.entities import (
    Arm,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    RunContext,
    RunExcludedError,
    Split,
    Splits,
    as_evaluation_result,
    default_rungs,
)
from gepa.oa.study.fingerprint import callable_fingerprint, canonical_json, stable_value
from gepa.oa.study.harness import harness_checks
from gepa.oa.study.preflight import PreflightCheck, split_disjointness_check
from gepa.oa.study.preflight._types import _PlainCheck
from gepa.oa.study.preflight.inputs import base_function
from gepa.oa.study.search import Search
from gepa.oa.study.sheet import render_sheet
from gepa.oa.study.study_check import check_study
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.validation import validate_study

if TYPE_CHECKING:
    from gepa.oa.study.brief import Variant
    from gepa.oa.study.study_check import StudyCheck

__all__ = [
    "Arm",
    "Claim",
    "EvaluationResult",
    "Guard",
    "Ladder",
    "RunContext",
    "RunExcludedError",
    "Split",
    "Splits",
    "as_evaluation_result",
    "Study",
    "default_rungs",
]


class _Composed(tuple):
    """The preflight a Study built from ``checks`` and ``harness``, rebuilt rather than kept by ``replace``."""


def _compose(study: Study) -> tuple[PreflightCheck, ...]:
    """Return the core checks, one hash check per harness file, and the study's own checks, in that order."""
    if study.preflight and not isinstance(study.preflight, _Composed):
        raise ValueError("pass checks= and harness=, or preflight=, not both; checks= already adds the core checks")
    own = tuple(study.checks or ())
    roots = [study.evaluator, *(base_function(getattr(check.check, "_check", check.check)) for check in own)]
    return _Composed((split_disjointness_check(study.splits), *harness_checks(roots, study.harness), *own))


def _preflight_payload(checks: tuple[PreflightCheck, ...]) -> list[dict[str, Any]]:
    """Return the name and fingerprint of every preflight check."""
    return [{"name": check.name, "check": callable_fingerprint(check.check)} for check in checks]


def _rung_payload(rung: Rung) -> dict[str, Any]:
    """Return the hashable fields of one ladder rung."""
    payload: dict[str, Any] = {
        "label": rung.label,
        "scale": rung.scale,
        "examples": rung.examples,
        "seeds": rung.seeds,
        "cost": rung.cost,
        "role": rung.role,
    }
    if rung.cap != rung.seeds:
        payload["seed_cap"] = rung.cap
    return payload


def _ladder_payload(ladder: Ladder) -> dict[str, Any]:
    """Return the scale hypothesis, budget, and rungs of a ladder."""
    return {
        "effect_over_compute": ladder.effect_over_compute,
        "growth_exponent": ladder.growth_exponent,
        "first_seed": ladder.first_seed,
        "budget": ladder.budget,
        "rungs": [_rung_payload(rung) for rung in ladder.rungs],
    }


def _claim_payload(claim: Claim) -> dict[str, Any]:
    """Return the claim fields, including its guards; newer fields only when they are not at their defaults."""
    payload: dict[str, Any] = {
        "metric": claim.metric,
        "direction": claim.direction,
        "smallest_effect": claim.smallest_effect,
        "alpha": claim.alpha,
        "target_power": claim.target_power,
        "expected_seed_sd": claim.expected_seed_sd,
        "sd_safety_margin": claim.sd_safety_margin,
        "guards": [stable_value(guard) for guard in claim.guards],
        "test": claim.test,
        "bootstrap_resamples": claim.bootstrap_resamples,
    }
    if claim.skew_check != "block":
        payload["skew_check"] = claim.skew_check
    if claim.covers != "seeds":
        payload["covers"] = claim.covers
    if claim.expected_item_sd is not None:
        payload["expected_item_sd"] = claim.expected_item_sd
    return payload


@dataclass(frozen=True)
class Study:
    """A frozen confirm or search-then-confirm study spec."""

    name: str
    hypothesis: str
    baseline: Arm
    treatment: Arm | Search
    evaluator: Callable[[Any, RunContext], EvaluationResult | dict[str, float]]
    splits: Splits
    claim: Claim = field(default_factory=Claim)
    ladder: Ladder = field(default_factory=Ladder)
    preflight: tuple[PreflightCheck, ...] = ()
    why: str = ""
    population: str = ""
    checks: Sequence[PreflightCheck] | None = None
    harness: Sequence[str | Path] | Mapping[str | Path, str] = ()
    variant: Variant | None = None

    def __post_init__(self) -> None:
        """Reject an unnamed study, a duplicate arm, or an impossible plan."""
        if not self.name:
            raise ValueError("study name must not be empty")
        if not self.hypothesis:
            raise ValueError("study hypothesis must not be empty")
        if self.baseline.name == self.treatment.name:
            raise ValueError("baseline and treatment arms must have different names")
        if self.checks is not None or self.harness:
            object.__setattr__(self, "preflight", _compose(self))
        elif not self.preflight:
            object.__setattr__(self, "preflight", (split_disjointness_check(self.splits),))
        if isinstance(self.treatment, Search):
            rungs = {rung.label: rung for rung in self.ladder.rungs}
            if self.treatment.rung not in rungs:
                raise ValueError(f"search rung {self.treatment.rung!r} is not in the ladder")
            if rungs[self.treatment.rung].role != "screen":
                raise ValueError(f"search rung {self.treatment.rung!r} must have role 'screen'")
        validate_study(self)
        for check in self.preflight:
            if isinstance(check.check, _PlainCheck):
                check.check.spec_fingerprint()
        if self.variant is not None:
            self.variant.validate(self)

    def check(self, *, pilot: bool = True) -> StudyCheck:
        """Return a dry-run report, optionally evaluating two pilot pairs per arm."""
        return check_study(self, pilot=pilot)

    def sheet(self) -> str:
        """Return the study as a Markdown spec sheet to read, share, or hand to an agent; it runs nothing."""
        return render_sheet(self)

    def spec_payload(self) -> dict[str, Any]:
        """Return the complete, hashable payload of the frozen spec; ``why``, ``population`` and ``variant`` only when set."""
        stated: dict[str, Any] = {
            key: value for key, value in (("why", self.why), ("population", self.population)) if value
        }
        if self.variant is not None:
            stated["variant"] = self.variant.payload()
        return {
            **stated,
            "name": self.name,
            "hypothesis": self.hypothesis,
            "baseline": self.baseline.payload(),
            "treatment": self.treatment.payload(),
            "evaluator": callable_fingerprint(self.evaluator),
            "splits": {"search": self.splits.search.fingerprint, "confirm": self.splits.confirm.fingerprint},
            "preflight": _preflight_payload(self.preflight),
            "ladder": _ladder_payload(self.ladder),
            "claim": _claim_payload(self.claim),
        }

    def spec_hash(self) -> str:
        """Return the SHA-256 hash of the spec payload; any error while taking it means the spec cannot be hashed."""
        try:
            return hashlib.sha256(canonical_json(self.spec_payload()).encode()).hexdigest()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"a fingerprint raised {type(exc).__name__}: {exc}") from exc
