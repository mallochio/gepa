"""Core study entities shared by specs, checks, and the runner."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from gepa.oa.study.fingerprint import canonical_json, stable_value
from gepa.oa.study.synthetic import Rung

if TYPE_CHECKING:
    from gepa.oa.study.referee import Referee


@dataclass(frozen=True)
class Arm:
    """One fixed side of the comparison, and what it changes in words."""

    name: str
    candidate: Any
    change: str = ""

    def __post_init__(self) -> None:
        """Reject an unnamed arm."""
        if not self.name:
            raise ValueError("arm name must not be empty")

    def payload(self) -> dict[str, Any]:
        """Return the arm name and stable candidate payload, with its change only when it states one."""
        payload = {"name": self.name, "candidate": stable_value(self.candidate)}
        return {**payload, "change": self.change} if self.change else payload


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
    def size(self) -> int:
        """Return the number of items."""
        return len(self.items)

    @property
    def fingerprint(self) -> str:
        """Return the SHA-256 fingerprint of the split's name, items, and cluster key."""
        encoded = canonical_json({"name": self.name, "items": self.items, "cluster_key": self.cluster_key}).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Splits:
    """The development split used by screens and scale rungs, and the sealed held-out split.

    The held-out split is a local ``Split``, or a ``Referee`` that keeps the items outside until the
    confirm rung opens them.
    """

    dev: Split
    held_out: Split | Referee

    def __post_init__(self) -> None:
        """Reject development and held-out splits that reuse the same name."""
        if self.dev.name == self.held_out.name:
            raise ValueError("development and held-out split names must differ")

    @property
    def search(self) -> Split:
        """Return the development split under its older name."""
        return self.dev

    @property
    def confirm(self) -> Split | Referee:
        """Return the held-out split under its older name."""
        return self.held_out

    def for_role(self, role: str) -> Split | Referee:
        """Return the held-out split for a confirm rung, else the development split."""
        return self.held_out if role == "confirm" else self.dev


@dataclass(frozen=True)
class Guard:
    """A metric that must not get worse by more than ``max_drop``."""

    name: str
    max_drop: float
    direction: str = "higher"

    def __post_init__(self) -> None:
        """Reject an unnamed guard, a negative drop, or a bad direction."""
        if not self.name:
            raise ValueError("guard name must not be empty")
        if self.max_drop < 0:
            raise ValueError(f"guard max_drop must be non-negative, got {self.max_drop}")
        if self.direction not in {"higher", "lower"}:
            raise ValueError(f"guard direction must be higher or lower, got {self.direction!r}")


@dataclass(frozen=True)
class Claim:
    """The effect, guards, and test that make the study's claim."""

    metric: str = "score"
    direction: str = "higher"
    smallest_effect: float = 0.1
    alpha: float = 0.05
    target_power: float = 0.8
    expected_seed_sd: float = 0.05
    sd_safety_margin: float = 1.05
    guards: tuple[Guard, ...] = ()
    test: str = "paired_t"
    bootstrap_resamples: int = 200
    skew_check: str = "block"
    covers: str = "seeds"
    expected_item_sd: float | None = None

    def __post_init__(self) -> None:
        """Reject claim fields outside their statistical ranges."""
        if self.covers not in {"seeds", "seeds_and_items"}:
            raise ValueError(f"covers must be 'seeds' or 'seeds_and_items', got {self.covers!r}")
        if self.expected_item_sd is not None and self.expected_item_sd <= 0:
            raise ValueError(f"expected_item_sd must be positive when set, got {self.expected_item_sd}")
        if not self.metric:
            raise ValueError("claim metric must not be empty")
        if self.direction not in {"higher", "lower"}:
            raise ValueError(f"direction must be higher or lower, got {self.direction!r}")
        if self.smallest_effect <= 0:
            raise ValueError(f"smallest_effect must be positive, got {self.smallest_effect}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not self.alpha < self.target_power < 1.0:
            raise ValueError(f"target_power must be in (alpha, 1), got {self.target_power}")
        if self.expected_seed_sd <= 0:
            raise ValueError(f"expected_seed_sd must be positive, got {self.expected_seed_sd}")
        if self.sd_safety_margin < 1.0:
            raise ValueError(f"sd_safety_margin must be at least 1, got {self.sd_safety_margin}")
        if self.test != "paired_t":
            raise ValueError(f"unsupported claim test: {self.test!r}; use 'paired_t'")
        if self.bootstrap_resamples < 2:
            raise ValueError(f"bootstrap_resamples must be at least 2, got {self.bootstrap_resamples}")
        if self.skew_check not in {"block", "warn"}:
            raise ValueError(f"skew_check must be 'block' or 'warn', got {self.skew_check!r}")


def default_rungs() -> tuple[Rung, ...]:
    """Return the default 6/6/6 ladder used by quick studies."""
    return (
        Rung("screen", 1.0, 120, 6, 1.0, "screen"),
        Rung("scale", 2.0, 120, 6, 2.0, "scale"),
        Rung("confirm", 4.0, 120, 6, 4.0, "confirm"),
    )


def _validate_grows(rungs: tuple[Rung, ...], effect_over_compute: str) -> None:
    """Reject a growing-effect ladder without two different pre-confirm scales."""
    if effect_over_compute != "grows":
        return
    before_confirm = rungs[:-1]
    if len(before_confirm) < 2:
        raise ValueError(
            "a growing-effect ladder needs at least two rungs at different compute before the confirm rung; "
            "add a scale rung, or set effect_over_compute='constant'"
        )
    if len({rung.scale for rung in before_confirm}) < 2:
        raise ValueError(
            "a growing-effect ladder needs at least two different compute scales before the confirm rung; "
            "raise one rung's scale, or set effect_over_compute='constant'"
        )


def _validate_confirm_cap(rungs: tuple[Rung, ...]) -> None:
    """Reject a confirm rung that could extend past its declared seed count."""
    confirm = rungs[-1]
    if confirm.cap != confirm.seeds:
        raise ValueError("the confirm rung runs its full seed count; set seed_cap equal to seeds")


@dataclass(frozen=True)
class Ladder:
    """An ordered set of screen, scale, and confirm rungs."""

    rungs: tuple[Rung, ...] = field(default_factory=default_rungs)
    effect_over_compute: str = "constant"
    growth_exponent: float = 0.5
    first_seed: int = 0
    budget: float | None = None

    def __post_init__(self) -> None:
        """Validate rung roles, order, labels, seed counts, scales, caps, and budget."""
        if self.effect_over_compute not in {"constant", "grows"}:
            raise ValueError(f"effect_over_compute must be constant or grows, got {self.effect_over_compute!r}")
        if self.growth_exponent <= 0:
            raise ValueError(f"growth_exponent must be positive, got {self.growth_exponent}")
        if self.first_seed < 0:
            raise ValueError(f"first_seed must be non-negative, got {self.first_seed}")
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
        if len({rung.seeds for rung in self.rungs}) != 1:
            raise ValueError("all rungs must use the same number of seeds in confirm mode")
        if any(later.scale < earlier.scale for earlier, later in pairwise(self.rungs)):
            raise ValueError("rung scales must not decrease; raise the later scale")
        _validate_grows(self.rungs, self.effect_over_compute)
        _validate_confirm_cap(self.rungs)
        if self.budget is not None and self.budget < 0:
            raise ValueError(f"budget must be non-negative, got {self.budget}")

    def seed_values(self, count: int | None = None) -> range:
        """Return the seed numbers for a batch of ``count`` seeds."""
        size = self.rungs[0].seeds if count is None else count
        return range(self.first_seed, self.first_seed + size)


@dataclass(frozen=True)
class RunContext:
    """One arm, rung, seed, and split."""

    rung: Rung
    arm: Arm
    seed: int
    split: Split | Referee
    example: Any | None = None

    def __getattr__(self, name: str) -> Any:
        """Explain how callers should migrate from the old study attribute."""
        if name == "study":
            raise AttributeError(
                "Gauntlet no longer hands the Study to evaluators or checks. Use context.split, context.rung, "
                "or context.arm, or close over the values you need when building your evaluator or check."
            )
        raise AttributeError(name)

    @property
    def candidate(self) -> Any:
        """Return the candidate for the selected arm."""
        return self.arm.candidate


@dataclass(frozen=True, kw_only=True)
class _StudyCheckContext(RunContext):
    """A run context with the plan available to a built-in protocol check."""

    study: Any


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics and free-form info returned by one evaluator run."""

    metrics: dict[str, float]
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject an empty metric mapping."""
        if not self.metrics:
            raise ValueError("evaluation metrics must not be empty")


def as_evaluation_result(result: EvaluationResult | Mapping[str, float]) -> EvaluationResult:
    """Accept a plain metrics mapping wherever an EvaluationResult is expected; the run checks each value."""
    if isinstance(result, Mapping):
        return EvaluationResult(metrics={str(key): value for key, value in result.items()})
    return result


class RunExcludedError(Exception):
    """A declared exclusion of one arm, rung, and seed run."""

    def __init__(self, reason: str) -> None:
        """Record the declared reason for excluding a run."""
        super().__init__(reason)
        self.reason = reason
