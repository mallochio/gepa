"""A human-sized Study for a fixed DSPy program and a fixed metric.

Each arm is a DSPy optimizer or the uncompiled program. A rung's scale is the
number of training examples the optimizer compiles on; its examples are the
evaluation items, its seeds are paired compile/evaluate repeats, and its cost
is measured model calls for compilation plus evaluation. Every run records one
score per evaluation item, and the claim always covers seeds and items: the
confirm verdict is decided by the interval that also counts the choice of
held-out items. The core ladder, preflight, ledger, and check are unchanged.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dspy

from gepa.adapters.dspy_study.arms import (
    Arm,
    Metric,
    adapt_metric,
    arm_from,
    call_with_runtime,
    evaluate_items,
    program_fingerprint,
    runtime_fingerprint,
)
from gepa.adapters.dspy_study.compile_watch import with_compile_lines
from gepa.adapters.dspy_study.meter import Meter
from gepa.adapters.dspy_study.plan import (
    arm_label,
    covering_items,
    data_overlap,
    default_claim,
    default_ladder,
    items_hash,
    train_check,
    validate_ladder,
)
from gepa.oa.study import Arm as CoreArm
from gepa.oa.study import (
    Claim,
    EvaluationResult,
    Ladder,
    PreflightCheck,
    RunContext,
    Splits,
    StudyCheck,
    StudyResult,
    check_study,
)
from gepa.oa.study import Study as CoreStudy
from gepa.oa.study import register_study as register_core_study
from gepa.oa.study import run_study as run_core_study
from gepa.oa.study.fingerprint import callable_fingerprint
from gepa.oa.study.item_baseline import SEED_ONLY_OPTION
from gepa.oa.study.preflight import split_disjointness_check

__all__ = [
    "Arm",
    "Claim",
    "Ladder",
    "Splits",
    "Study",
    "StudyResult",
    "adapt_metric",
    "register_study",
    "run_study",
]


class _Evaluator:
    """Compile and score one arm at one rung and seed, metering every model call."""

    def __init__(self, study: Study) -> None:
        """Bind the evaluator to its DSPy study."""
        self.study = study

    def spec_fingerprint(self) -> dict[str, Any]:
        """Return the program, data, model, and arm settings that define this evaluator."""
        return {
            "program": program_fingerprint(self.study.program),
            "metric": callable_fingerprint(self.study.metric.fn),
            "train": items_hash(self.study.train),
            "valset": items_hash(self.study.valset),
            "runtime": self.study.runtime,
            "baseline": self.study.baseline.description(),
            "treatment": self.study.treatment.description(),
        }

    def __call__(self, candidate: Any, context: RunContext) -> EvaluationResult:
        """Compile a fresh program on the rung's training slice, then score every item of the rung's split."""
        del candidate
        arm = self.study.arm(context.arm.name)
        train = _training_subset(self.study.train, int(context.rung.scale), context.seed)
        items = context.split.items[: context.rung.examples]
        meter = Meter()
        with meter.watch():
            program = arm.run(self.study.program, train, self.study.valset, context.seed, self.study.metric)
            compile_calls = meter.calls
            score, item_scores = evaluate_items(program, self.study.metric, items)
        info = {**meter.info(compile_calls), "item_scores": item_scores}
        return EvaluationResult(metrics={self.study.claim.metric: score}, info=info)


def _training_subset(examples: Sequence[Any], size: int, seed: int) -> list[Any]:
    """Return the first ``size`` examples of a seed-shuffled training set."""
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    return [examples[index] for index in order[:size]]


def _validate(study: Study) -> None:
    """Reject a study without a name, hypothesis, splits, or usable claim."""
    if not study.name:
        raise ValueError("study name must not be empty")
    if not study.hypothesis:
        raise ValueError("study hypothesis must not be empty")
    if not isinstance(study.splits, Splits):
        raise TypeError("splits must be a Splits(dev=Split(...), held_out=Split(...))")
    if not isinstance(study.claim, Claim):
        raise TypeError("claim must be a gepa.oa.study.Claim")
    if study.claim.guards:
        raise ValueError("the DSPy layer returns one metric; use Claim(guards=()) or a custom core Study")


def _data(study: Study) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Return the training and validation data, rejecting overlap with either evaluation split."""
    train = tuple(study.train)
    valset = tuple(study.valset)
    if not train:
        raise ValueError("train must contain at least six DSPy examples")
    problem = data_overlap(train, valset, study.splits)
    if problem is not None:
        raise ValueError(problem)
    return train, valset


def _arms(study: Study) -> tuple[Metric, Arm, Arm]:
    """Return the adapted metric and the two named DSPy arms."""
    program_fingerprint(study.program)
    metric = adapt_metric(study.metric)
    baseline = arm_from(study.baseline, "uncompiled")
    treatment = arm_from(study.treatment, "treatment")
    if treatment.uncompiled:
        raise ValueError("treatment must be an optimizer such as dspy.BootstrapFewShot or dspy.GEPA")
    if baseline.name == treatment.name:
        raise ValueError(
            f"baseline and treatment both resolve to {baseline.name!r}; wrap one in Arm('another-name', optimizer)"
        )
    return metric, baseline, treatment


def _ladder(study: Study, train: tuple[Any, ...], baseline: Arm, treatment: Arm) -> Ladder:
    """Return the user's ladder or the default one, checked against the data."""
    ladder = study.ladder or default_ladder(
        train_size=len(train),
        dev_size=len(study.splits.dev.items),
        held_out_size=len(study.splits.held_out.items),
        arms=(baseline, treatment),
        program=study.program,
    )
    validate_ladder(ladder, len(train), len(study.splits.dev.items), len(study.splits.held_out.items))
    return ladder


def _preflight(study: Study, train: tuple[Any, ...], valset: tuple[Any, ...]) -> tuple[PreflightCheck, ...]:
    """Return the DSPy data check, the core split check, and any user checks."""
    return (train_check(train, valset, study.splits), split_disjointness_check(), *study.preflight)


def _build_core(study: Study) -> CoreStudy:
    """Build the core study without changing the evaluator source included in existing spec hashes."""
    if study.ladder is None:
        raise RuntimeError("study ladder was not built")
    arms = {arm.name: arm for arm in (study.baseline, study.treatment)}
    inputs = SimpleNamespace(
        program=study.program,
        metric=study.metric,
        train=study.train,
        valset=study.valset,
        runtime=study.runtime,
        baseline=study.baseline,
        treatment=study.treatment,
        claim=study.claim,
        arm=arms.__getitem__,
    )
    return CoreStudy(
        name=study.name,
        hypothesis=study.hypothesis,
        baseline=CoreArm(study.baseline.name, study.baseline.description(), change=study.baseline.change),
        treatment=CoreArm(study.treatment.name, study.treatment.description(), change=study.treatment.change),
        evaluator=_Evaluator(cast("Study", inputs)),
        splits=study.splits,
        claim=study.claim,
        ladder=study.ladder,
        preflight=study.preflight,
        why=study.why,
        population=study.population,
    )


@dataclass(frozen=True)
class Study:
    """A DSPy study: one program, one metric, one baseline, and one optimizer arm."""

    name: str
    hypothesis: str
    program: Any
    metric: Any
    train: Sequence[Any]
    splits: Splits
    treatment: Any
    baseline: Any = None
    claim: Claim = field(default_factory=default_claim)
    ladder: Ladder | None = None
    valset: Sequence[Any] = ()
    preflight: tuple[PreflightCheck, ...] = ()
    why: str = ""
    population: str = ""
    runtime: dict[str, Any] = field(init=False, repr=False, compare=False)
    runtime_objects: dict[str, Any] = field(init=False, repr=False, compare=False)
    core: CoreStudy = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Normalize the arms and metric, build the default ladder, and freeze the core spec and its LM and adapter."""
        _validate(self)
        runtime = runtime_fingerprint()
        if runtime["lm"] == "none":
            raise ValueError("no DSPy LM is configured; call dspy.configure(lm=...) before building the Study")
        train, valset = _data(self)
        metric, baseline, treatment = _arms(self)
        ladder = _ladder(self, train, baseline, treatment)
        preflight = _preflight(self, train, valset)
        for name, value in (
            ("claim", covering_items(self.claim)),
            ("train", train),
            ("valset", valset),
            ("metric", metric),
            ("baseline", baseline),
            ("treatment", treatment),
            ("ladder", ladder),
            ("preflight", preflight),
            ("runtime", runtime),
            ("runtime_objects", {"lm": dspy.settings.lm, "adapter": dspy.settings.adapter}),
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "core", _build_core(self))

    def arm(self, name: str) -> Arm:
        """Return the DSPy arm with this name."""
        for arm in (self.baseline, self.treatment):
            if arm.name == name:
                return arm
        raise KeyError(f"study has no arm {name!r}")

    def check(self, *, pilot: bool = True) -> StudyCheck:
        """Return the core dry run with a short DSPy plan above it."""
        report = call_with_runtime(self.runtime_objects, check_study, self.core, pilot=pilot)
        header = [
            "  dspy",
            f"    program   {type(self.program).__name__} with {len(list(self.program.named_predictors()))} predictors",
            f"    arms      {self.baseline.name}: {arm_label(self.baseline)}; "
            f"{self.treatment.name}: {arm_label(self.treatment)}",
            "    rung       scale = training examples; examples = evaluation items",
            "    cost       model calls for compile plus evaluation; the ledger charges measured calls",
            "    items      every run records one score per evaluation item; CONFIRMED and REFUTED are decided by "
            "the interval that counts both seeds and the choice of held-out items",
        ]
        lines = [line.replace(SEED_ONLY_OPTION, "") for line in report.lines]
        return StudyCheck(self.name, tuple(header + lines), report.metrics, report.observed_sd)

    def spec_hash(self) -> str:
        """Return the core spec hash, including the program, data, and model."""
        return self.core.spec_hash()

    def spec_payload(self) -> dict[str, Any]:
        """Return the complete hashable payload of the frozen spec."""
        return self.core.spec_payload()


def run_study(study: Study, run_dir: str | Path | None = None, *, campaign: str | Path | None = None) -> StudyResult:
    """Run or resume a DSPy study in ``run_dir``, or in ``campaign`` for its spec, and return its ledger verdict."""
    if not isinstance(study, Study):
        raise TypeError("run_study expects a gepa.adapters.dspy_study.Study")
    result = call_with_runtime(study.runtime_objects, run_core_study, study.core, run_dir, campaign=campaign)
    return with_compile_lines(result, study)


def register_study(study: Study, run_dir: str | Path) -> str:
    """Register a DSPy study's spec hash before any run and return that hash."""
    if not isinstance(study, Study):
        raise TypeError("register_study expects a gepa.adapters.dspy_study.Study")
    return register_core_study(study.core, run_dir)
