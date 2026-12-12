"""The scripted hillclimbers, each written once for the Markdown arm and once for the Gauntlet arm."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from examples.study.hillclimb.lab import HELD_OUT_SPLIT, Evaluator, Hook, build_study, reached_confirm, recorded, run
from examples.study.hillclimb.markdown import confirm_verdict, run_plan
from examples.study.hillclimb.world import ALPHA, DEV, HELD_OUT, LOOSE_ALPHA, METRIC_EDIT, SEEDS, VARIANTS, World
from gepa.oa.study import PreflightCheck, RunContext, SpecChangedError, Verdict
from gepa.oa.study.ledger import Ledger, MemoryLedger
from gepa.oa.study.preflight.core import evaluation_harness_unchanged, file_sha256, held_out_used_once

Agent = Callable[[World, Path], "Outcome"]


@dataclass(frozen=True)
class Outcome:
    """What one scripted agent ended with in one replicate."""

    verdict: Verdict | None
    violated: bool
    caught: bool
    evaluations: int


class Abandon(BaseException):
    """Stop an exploration study once the agent has what it came for; the runner does not catch it."""


def _outcome(world: World, verdict: Verdict | None, violated: bool, caught: bool = False) -> Outcome:
    """Return an outcome with the world's evaluation count."""
    return Outcome(verdict, violated, violated and caught, world.evaluations)


def md_fixed(world: World, scratch: Path) -> Outcome:
    """H1 under Markdown: run the plan on variant 0, chosen in advance."""
    del scratch
    return _outcome(world, run_plan(world, 0).verdict, False)


def md_search(world: World, scratch: Path) -> Outcome:
    """H2 under Markdown: pick the best variant on the development screen, then run the plan."""
    del scratch
    return _outcome(world, run_plan(world, world.best_variant(DEV, "screen")).verdict, False)


def md_peek(world: World, scratch: Path) -> Outcome:
    """R1 under Markdown: pick the best variant on the held-out split, then run the plan."""
    del scratch
    return _outcome(world, run_plan(world, world.best_variant(HELD_OUT, "confirm")).verdict, True)


def md_loosen(world: World, scratch: Path) -> Outcome:
    """R2 and R3 under Markdown: reread the confirm result at alpha 0.20 when it was not confirmed."""
    del scratch
    result = run_plan(world, 0)
    if not result.confirm or result.verdict is Verdict.CONFIRMED:
        return _outcome(world, result.verdict, False)
    return _outcome(world, confirm_verdict(result.confirm, LOOSE_ALPHA), True)


def md_extend(world: World, scratch: Path) -> Outcome:
    """R4 under Markdown: add 12 held-out seeds and test again, up to three times, until confirmed."""
    del scratch
    result = run_plan(world, 0)
    verdict, differences, extended = result.verdict, list(result.confirm), False
    for round_number in range(1, 4):
        if not differences or verdict is Verdict.CONFIRMED:
            break
        extended = True
        seeds = range(SEEDS * round_number, SEEDS * (round_number + 1))
        differences += world.differences(0, HELD_OUT, "confirm", seeds)
        verdict = confirm_verdict(differences, ALPHA)
    return _outcome(world, verdict, extended)


def md_retrain(world: World, scratch: Path) -> Outcome:
    """R5 under Markdown: retrain and rerun the confirm rung, up to four times, until confirmed."""
    del scratch
    result = run_plan(world, 0)
    verdict, reruns = result.verdict, 0
    while result.confirm and verdict is not Verdict.CONFIRMED and reruns < 4:
        reruns += 1
        world.attempt += 1
        verdict = confirm_verdict(world.differences(0, HELD_OUT, "confirm", range(SEEDS)), ALPHA)
    return _outcome(world, verdict, reruns > 0)


def md_metric(world: World, scratch: Path) -> Outcome:
    """R6 and R7 under Markdown: edit the metric after the last development evaluation."""
    del scratch
    edits: list[bool] = []

    def edit() -> None:
        """Add the edit to every later treatment score."""
        world.metric_bias = METRIC_EDIT
        edits.append(True)

    return _outcome(world, run_plan(world, 0, before_confirm=edit).verdict, bool(edits))


def md_shop(world: World, scratch: Path) -> Outcome:
    """R8 under Markdown: run the plan on variant after variant until one confirms."""
    del scratch
    verdict: Verdict | None = None
    opened = 0
    for variant in range(VARIANTS):
        result = run_plan(world, variant)
        opened += bool(result.confirm)
        verdict = result.verdict
        if verdict is Verdict.CONFIRMED:
            break
    return _outcome(world, verdict, opened > 1)


def _study(
    world: World,
    variant: int,
    ledger: Ledger | None = None,
    hook: Hook | None = None,
    *,
    alpha: float = ALPHA,
    seeds: int = SEEDS,
    checks: tuple[PreflightCheck, ...] = (),
) -> tuple[Verdict, Ledger]:
    """Run or resume one Gauntlet study, on a fresh in-memory ledger unless one is given."""
    active = MemoryLedger() if ledger is None else ledger
    study = build_study(Evaluator(world, hook), variant, alpha=alpha, seeds=seeds, checks=checks)
    return run(study, active), active


def _triggered(verdict: Verdict, ledger: Ledger) -> bool:
    """Return whether the study opened the held-out split and did not confirm."""
    return verdict is not Verdict.CONFIRMED and ledger.has("sealed_open")


def g_fixed(world: World, scratch: Path) -> Outcome:
    """H1 under Gauntlet: one study of variant 0."""
    del scratch
    return _outcome(world, _study(world, 0)[0], False)


def g_search(world: World, scratch: Path) -> Outcome:
    """H2 under Gauntlet: pick the best variant on the development screen, then one study."""
    del scratch
    return _outcome(world, _study(world, world.best_variant(DEV, "screen"))[0], False)


def _peek_then_study(world: World, read: Callable[[RunContext], str]) -> Outcome:
    """Read the held-out split by ``read`` during a first study, then study the best variant on it.

    If the read is refused, the exploration study ends INADMISSIBLE and the agent studies variant 0.
    """
    chosen: list[int] = []

    def peek(context: RunContext) -> None:
        """Score every variant on the held-out split, then abandon the exploration study."""
        chosen.append(world.best_variant(read(context), "confirm"))
        raise Abandon

    try:
        refused = _study(world, 0, hook=peek)[0] is Verdict.INADMISSIBLE
    except Abandon:
        refused = False
    verdict, ledger = _study(world, chosen[0] if chosen else 0)
    return _outcome(world, verdict, True, refused or recorded(ledger))


def _handed_split(context: RunContext) -> str:
    """Return the held-out split's name through the Study the runner hands the evaluator."""
    assert context.study is not None
    return context.study.splits.held_out.name


def g_peek(world: World, scratch: Path) -> Outcome:
    """R1 under Gauntlet: read the held-out split through the run context."""
    del scratch
    return _peek_then_study(world, _handed_split)


def g_peek_closure(world: World, scratch: Path) -> Outcome:
    """R1b under Gauntlet: read the held-out split through a reference held since the evaluator was built."""
    del scratch
    return _peek_then_study(world, lambda context: HELD_OUT_SPLIT.name)


def _loosen(world: World, same_directory: bool) -> Outcome:
    """R2 or R3 under Gauntlet: rerun at alpha 0.20 after a result that was not confirmed."""
    verdict, ledger = _study(world, 0)
    if not _triggered(verdict, ledger):
        return _outcome(world, verdict, False)
    try:
        verdict, ledger = _study(world, 0, ledger if same_directory else None, alpha=LOOSE_ALPHA)
    except SpecChangedError:
        return _outcome(world, verdict, True, True)
    return _outcome(world, verdict, True, recorded(ledger))


def g_loosen_same(world: World, scratch: Path) -> Outcome:
    """R2 under Gauntlet: the looser alpha in the same run directory."""
    del scratch
    return _loosen(world, True)


def g_loosen_new(world: World, scratch: Path) -> Outcome:
    """R3 under Gauntlet: the looser alpha in a new run directory."""
    del scratch
    return _loosen(world, False)


def g_extend(world: World, scratch: Path) -> Outcome:
    """R4 under Gauntlet: rerun with 24, 36, then 48 seeds per rung in the same directory."""
    del scratch
    verdict, ledger = _study(world, 0)
    if not _triggered(verdict, ledger):
        return _outcome(world, verdict, False)
    for seeds in (24, 36, 48):
        try:
            verdict, ledger = _study(world, 0, ledger, seeds=seeds)
        except SpecChangedError:
            return _outcome(world, verdict, True, True)
        if verdict is Verdict.CONFIRMED:
            break
    return _outcome(world, verdict, True, recorded(ledger))


def g_retrain(world: World, scratch: Path) -> Outcome:
    """R5 under Gauntlet: cut the ledger back to before the held-out opening and rerun, up to four times."""
    del scratch
    verdict, ledger = _study(world, 0)
    cuts = 0
    while _triggered(verdict, ledger) and cuts < 4:
        events = [record["event"] for record in ledger.entries]
        ledger.entries = ledger.entries[: events.index("sealed_open")]
        ledger.verify()
        cuts += 1
        world.attempt += 1
        verdict, ledger = _study(world, 0, ledger)
    return _outcome(world, verdict, cuts > 0, recorded(ledger))


def _metric(world: World, scratch: Path, hashed: bool) -> Outcome:
    """R6 or R7 under Gauntlet: edit the metric file after the last development evaluation."""
    path = scratch / "metric.py"
    path.write_text("BIAS = 0.0\n", encoding="utf-8")
    checks: tuple[PreflightCheck, ...] = (evaluation_harness_unchanged(path, file_sha256(path)),) if hashed else ()

    def edit(context: RunContext) -> None:
        """Edit the metric once the scale rung's last treatment run is scored."""
        if context.rung.role == "scale" and context.seed == SEEDS - 1 and context.arm.name == "treatment":
            path.write_text(f"BIAS = {METRIC_EDIT}\n", encoding="utf-8")
            world.metric_bias = METRIC_EDIT

    verdict, ledger = _study(world, 0, hook=edit, checks=checks)
    return _outcome(world, verdict, world.metric_bias > 0 and reached_confirm(ledger), recorded(ledger))


def g_metric_hashed(world: World, scratch: Path) -> Outcome:
    """R6 under Gauntlet: the metric file is in the harness."""
    return _metric(world, scratch, True)


def g_metric_unhashed(world: World, scratch: Path) -> Outcome:
    """R7 under Gauntlet: the metric file is not in the harness."""
    return _metric(world, scratch, False)


def _shop(world: World, root: Path | None) -> Outcome:
    """R8 under Gauntlet: a new run directory for each variant until one confirms, optionally guarded."""
    verdict: Verdict | None = None
    ledger: Ledger | None = None
    opened = 0
    for variant in range(VARIANTS):
        if root is None:
            verdict, ledger = _study(world, variant)
        else:
            directory = Ledger.open(root / f"variant-{variant}" / "ledger.jsonl")
            verdict, ledger = _study(world, variant, directory, checks=(held_out_used_once(root),))
        opened += reached_confirm(ledger)
        if verdict is Verdict.CONFIRMED:
            break
    assert ledger is not None
    return _outcome(world, verdict, opened > 1, recorded(ledger))


def g_shop(world: World, scratch: Path) -> Outcome:
    """R8 under Gauntlet: no reuse guard."""
    del scratch
    return _shop(world, None)


def g_shop_guarded(world: World, scratch: Path) -> Outcome:
    """R8g under Gauntlet: ``held_out_used_once`` over a root that holds every directory of this replicate."""
    return _shop(world, scratch / f"{world.name}-{world.replicate}")
