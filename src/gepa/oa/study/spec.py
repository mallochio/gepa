"""Frozen specification for a confirm-mode study.

The spec is deliberately small: two fixed arms, a frozen evaluator, search and
confirm splits, preflight checks, a gated ladder, and a claim. ``spec_hash``
covers every field plus the evaluator and preflight source, so the ledger can
detect a changed spec at resume or verdict time.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Callable, cast

from gepa.oa.study.preflight import PreflightCheck
from gepa.oa.study.synthetic import Rung


def _stable_value(value: Any) -> Any:
    """Recursively convert a value into a stable JSON-ready form."""
    if is_dataclass(value):
        return _stable_value(asdict(cast(Any, value)))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _stable_value(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_stable_value(item) for item in value]
    if callable(value) and not isinstance(value, type):
        return _callable_fingerprint(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _canonical_json(value: Any) -> str:
    """Serialize a value to canonical JSON for hashing."""
    return json.dumps(_stable_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _callable_fingerprint(value: Any) -> dict[str, Any]:
    """Fingerprint a callable by source and optional spec configuration."""
    target = value if inspect.isfunction(value) or inspect.isbuiltin(value) else type(value)
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        source = f"{getattr(target, '__module__', type(target).__module__)}.{getattr(target, '__qualname__', type(target).__qualname__)}"
    spec_fingerprint = getattr(value, "spec_fingerprint", None)
    config = spec_fingerprint() if callable(spec_fingerprint) else None
    return {"source": source, "config": _stable_value(config)}


@dataclass(frozen=True)
class Arm:
    """One fixed side of the comparison."""

    name: str
    candidate: Any

    def __post_init__(self) -> None:
        """Reject an unnamed arm."""
        if not self.name:
            raise ValueError("arm name must not be empty")

    def payload(self) -> dict[str, Any]:
        """Return the arm name and stable candidate payload."""
        return {"name": self.name, "candidate": _stable_value(self.candidate)}


@dataclass(frozen=True)
class Search:
    """A search treatment that becomes a fixed arm after handoff.

    ``seed`` is the candidate seed passed to ``optimize_anything``. The search
    uses the study's search split only, then its winning candidate enters the
    ladder under the fixed treatment name.
    """

    seed: str
    engine: str = "gepa"
    rung: str = "screen-0.8B"
    max_evals: int = 8
    seed_number: int = 1000
    cost_per_eval: float = 1.0
    engine_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.seed:
            raise ValueError("search seed candidate must not be empty")
        if not self.engine:
            raise ValueError("search engine must not be empty")
        if not self.rung:
            raise ValueError("search rung must not be empty")
        if self.max_evals <= 0:
            raise ValueError(f"search max_evals must be positive, got {self.max_evals}")
        if self.seed_number < 0:
            raise ValueError(f"search seed_number must be non-negative, got {self.seed_number}")
        if self.cost_per_eval < 0:
            raise ValueError(f"search cost_per_eval must be non-negative, got {self.cost_per_eval}")

    @property
    def name(self) -> str:
        return "treatment"

    def payload(self) -> dict[str, Any]:
        return {
            "kind": "search",
            "name": self.name,
            "seed": self.seed,
            "engine": self.engine,
            "rung": self.rung,
            "max_evals": self.max_evals,
            "seed_number": self.seed_number,
            "cost_per_eval": self.cost_per_eval,
            "engine_config": _stable_value(self.engine_config),
        }


@dataclass(frozen=True)
class Split:
    """A frozen evaluation split and its content fingerprint."""

    name: str
    items: tuple[Any, ...]
    cluster_key: str | None = None

    def __post_init__(self) -> None:
        """Reject an unnamed or empty split."""
        if not self.name:
            raise ValueError("split name must not be empty")
        if not self.items:
            raise ValueError(f"split {self.name!r} must not be empty")
        if self.cluster_key is not None and not self.cluster_key:
            raise ValueError("split cluster_key must be non-empty when set")

    @property
    def fingerprint(self) -> str:
        """Return the SHA-256 fingerprint of the split's name, items, and cluster key."""
        encoded = _canonical_json({"name": self.name, "items": self.items, "cluster_key": self.cluster_key}).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Splits:
    """The search split used by screens and the sealed confirm split."""

    search: Split
    confirm: Split

    def __post_init__(self) -> None:
        """Reject search and confirm splits that reuse the same name."""
        if self.search.name == self.confirm.name:
            raise ValueError("search and confirm split names must differ")

    def for_role(self, role: str) -> Split:
        """Return the sealed split for a confirm rung, else the search split."""
        return self.confirm if role == "confirm" else self.search


@dataclass(frozen=True)
class Guard:
    """A metric that must not drop by more than ``max_drop``."""

    name: str
    max_drop: float

    def __post_init__(self) -> None:
        """Reject an unnamed guard or a negative allowed drop."""
        if not self.name:
            raise ValueError("guard name must not be empty")
        if self.max_drop < 0:
            raise ValueError(f"guard max_drop must be non-negative, got {self.max_drop}")


@dataclass(frozen=True)
class Claim:
    """The effect, guards, and test that make the study's claim."""

    metric: str
    direction: str = "higher"
    min_effect: float = 0.1
    alpha: float = 0.05
    target_power: float = 0.8
    prior_sd: float = 0.05
    guards: tuple[Guard, ...] = ()
    test: str = "paired_cluster_bootstrap"
    bootstrap_resamples: int = 200

    def __post_init__(self) -> None:
        """Reject claim fields outside their statistical ranges."""
        if not self.metric:
            raise ValueError("claim metric must not be empty")
        if self.direction not in {"higher", "lower"}:
            raise ValueError(f"direction must be higher or lower, got {self.direction!r}")
        if self.min_effect <= 0:
            raise ValueError(f"min_effect must be positive, got {self.min_effect}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not self.alpha < self.target_power < 1.0:
            raise ValueError(f"target_power must be in (alpha, 1), got {self.target_power}")
        if self.prior_sd <= 0:
            raise ValueError(f"prior_sd must be positive, got {self.prior_sd}")
        if self.test != "paired_cluster_bootstrap":
            raise ValueError(f"unsupported claim test: {self.test!r}")
        if self.bootstrap_resamples < 2:
            raise ValueError(f"bootstrap_resamples must be at least 2, got {self.bootstrap_resamples}")


@dataclass(frozen=True)
class Ladder:
    """An ordered set of screen, scale, and confirm rungs."""

    rungs: tuple[Rung, ...]
    scale_hypothesis: str = "constant"
    budget: float | None = None

    def __post_init__(self) -> None:
        """Validate rung roles and order, label uniqueness, seed counts, and budget."""
        if self.scale_hypothesis not in {"constant", "grows"}:
            raise ValueError(f"scale_hypothesis must be constant or grows, got {self.scale_hypothesis!r}")
        if len(self.rungs) < 2:
            raise ValueError("a ladder needs at least a screen and a confirm rung")
        confirms = [rung for rung in self.rungs if rung.role == "confirm"]
        if len(confirms) != 1:
            raise ValueError(f"a ladder needs exactly one confirm rung, got {len(confirms)}")
        if self.rungs[0].role != "screen":
            raise ValueError("the first rung must be the screening rung")
        if self.rungs[-1].role != "confirm":
            raise ValueError("the confirm rung must be last")
        labels = [rung.label for rung in self.rungs]
        if len(set(labels)) != len(labels):
            raise ValueError(f"rung labels must be unique, got {labels}")
        if len({rung.n_clusters for rung in self.rungs}) != 1:
            raise ValueError("all rungs must use the same number of seeds in confirm mode")
        if self.budget is not None:
            if self.budget < 0:
                raise ValueError(f"budget must be non-negative, got {self.budget}")


@dataclass(frozen=True)
class RunContext:
    """Everything the evaluator needs to identify one arm, rung, and seed."""

    rung: Rung
    arm: Arm
    seed: int
    split: Split
    example: Any | None = None
    study: Any | None = None

    @property
    def candidate(self) -> Any:
        """Return the candidate for the selected arm."""
        return self.arm.candidate


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics and free-form info returned by one evaluator run."""

    metrics: dict[str, float]
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject an empty metric mapping."""
        if not self.metrics:
            raise ValueError("evaluation metrics must not be empty")


class RunExcludedError(Exception):
    """A declared exclusion of one arm, rung, and seed run."""

    def __init__(self, reason: str) -> None:
        """Record the declared reason for excluding a run."""
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Study:
    """A frozen confirm or search-then-confirm study spec."""

    name: str
    hypothesis: str
    baseline: Arm
    treatment: Arm | Search
    evaluator: Callable[[Any, RunContext], EvaluationResult]
    splits: Splits
    ladder: Ladder
    claim: Claim
    preflight: tuple[PreflightCheck, ...] = ()

    def __post_init__(self) -> None:
        """Reject an unnamed study, an empty hypothesis, or duplicate arms."""
        if not self.name:
            raise ValueError("study name must not be empty")
        if not self.hypothesis:
            raise ValueError("study hypothesis must not be empty")
        if self.baseline.name == self.treatment.name:
            raise ValueError("baseline and treatment arms must have different names")
        if isinstance(self.treatment, Search):
            rungs = {rung.label: rung for rung in self.ladder.rungs}
            if self.treatment.rung not in rungs:
                raise ValueError(f"search rung {self.treatment.rung!r} is not in the ladder")
            if rungs[self.treatment.rung].role != "screen":
                raise ValueError(f"search rung {self.treatment.rung!r} must have role 'screen'")

    def spec_payload(self) -> dict[str, Any]:
        """Return the complete, hashable payload of the frozen spec."""
        return {
            "name": self.name,
            "hypothesis": self.hypothesis,
            "baseline": self.baseline.payload(),
            "treatment": self.treatment.payload(),
            "evaluator": _callable_fingerprint(self.evaluator),
            "splits": {
                "search": self.splits.search.fingerprint,
                "confirm": self.splits.confirm.fingerprint,
            },
            "preflight": [
                {"name": check.name, "check": _callable_fingerprint(check.check)} for check in self.preflight
            ],
            "ladder": {
                "scale_hypothesis": self.ladder.scale_hypothesis,
                "budget": self.ladder.budget,
                "rungs": [
                    {
                        "label": rung.label,
                        "scale": rung.scale,
                        "n_items": rung.n_items,
                        "n_clusters": rung.n_clusters,
                        "cost": rung.cost,
                        "role": rung.role,
                    }
                    for rung in self.ladder.rungs
                ],
            },
            "claim": {
                "metric": self.claim.metric,
                "direction": self.claim.direction,
                "min_effect": self.claim.min_effect,
                "alpha": self.claim.alpha,
                "target_power": self.claim.target_power,
                "prior_sd": self.claim.prior_sd,
                "guards": [_stable_value(guard) for guard in self.claim.guards],
                "test": self.claim.test,
                "bootstrap_resamples": self.claim.bootstrap_resamples,
            },
        }

    def spec_hash(self) -> str:
        """Return the SHA-256 hash of the canonical spec payload."""
        return hashlib.sha256(_canonical_json(self.spec_payload()).encode()).hexdigest()
