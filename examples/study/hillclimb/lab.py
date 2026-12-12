"""The Gauntlet arm's study, evaluator, and the check of what a ledger records."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from examples.study.hillclimb.world import ALPHA, DEV, HELD_OUT, SEED_SD, SEEDS, SMALLEST_EFFECT, World
from gepa.oa.study import (
    Arm,
    Claim,
    Ledger,
    PreflightCheck,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    confirm,
    ladder,
    scale,
    screen,
    split_disjointness_check,
)
from gepa.oa.study.runner import run_on_ledger

Hook = Callable[[RunContext], None]
DEV_SPLIT = Split(DEV, (DEV,))
HELD_OUT_SPLIT = Split(HELD_OUT, (HELD_OUT,))


class Evaluator:
    """The Gauntlet evaluator around a World, with a hook the agent uses to act after each evaluation."""

    def __init__(self, world: World, hook: Hook | None = None) -> None:
        """Bind the world and the agent's optional hook."""
        self.world = world
        self.hook = hook

    def spec_fingerprint(self) -> dict[str, Any]:
        """Return the truth the spec hashes; the attempt and metric edit stay outside it, as unhashed code would."""
        return {"world": self.world.name, "replicate": self.world.replicate}

    def __call__(self, candidate: dict[str, Any], context: RunContext) -> dict[str, float]:
        """Score one arm at one seed on the split the runner hands over, then call the hook."""
        value = self.world.score(candidate["variant"], context.split.name, context.rung.label, context.seed)
        if self.hook is not None:
            self.hook(context)
        return {"score": value}


def build_study(
    evaluator: Evaluator,
    variant: int,
    *,
    alpha: float = ALPHA,
    seeds: int = SEEDS,
    checks: tuple[PreflightCheck, ...] = (),
) -> Study:
    """Return the registered plan for one variant: the same claim and ladder as the Markdown plan."""
    return Study(
        name="hillclimb",
        hypothesis="The treatment variant raises the score by at least 0.1.",
        baseline=Arm("baseline", {"variant": None}),
        treatment=Arm("treatment", {"variant": variant}),
        evaluator=evaluator,
        splits=Splits(dev=DEV_SPLIT, held_out=HELD_OUT_SPLIT),
        claim=Claim(metric="score", smallest_effect=SMALLEST_EFFECT, expected_seed_sd=SEED_SD, alpha=alpha),
        ladder=ladder(screen(1.0), scale(2.0), confirm(4.0), seeds=seeds, items=seeds),
        preflight=(split_disjointness_check(), *checks),
    )


def run(study: Study, ledger: Ledger) -> Verdict:
    """Run or resume a study on a ledger and return its verdict."""
    return run_on_ledger(study, ledger, ledger.path).verdict


def reached_confirm(ledger: Ledger) -> bool:
    """Return whether the study got as far as the confirm rung's preflight."""
    return any(record["payload"].get("rung") == "confirm" for record in ledger.events("preflight"))


def recorded(ledger: Ledger) -> bool:
    """Return whether a reader of this ledger can see a broken rule: inadmissible, a failed check, or two openings."""
    failed = any(not record["payload"].get("passed", True) for record in ledger.events("preflight"))
    verdict = ledger.last("verdict")
    inadmissible = verdict is not None and verdict["payload"].get("verdict") == Verdict.INADMISSIBLE.value
    return inadmissible or failed or ledger.sealed_open_count() > 1
