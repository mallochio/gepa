"""The scripted hillclimbers in a campaign: run directories on disk, one campaign directory per replicate."""

from __future__ import annotations

import json
from pathlib import Path

from examples.study.hillclimb.agents import Outcome
from examples.study.hillclimb.lab import Evaluator, build_study, recorded
from examples.study.hillclimb.world import ALPHA, DEV, LOOSE_ALPHA, VARIANTS, World
from gepa.oa.study import Ledger, Verdict, run_study


def _home(world: World, scratch: Path) -> Path:
    """Return this replicate's own directory under the cell's scratch directory."""
    return scratch / f"{world.name}-{world.replicate}"


def _result(world: World, verdict: Verdict | None, violated: bool, caught: bool = False) -> Outcome:
    """Return an outcome with the world's evaluation count."""
    return Outcome(verdict, violated, violated and caught, world.evaluations)


def _study(
    world: World, variant: int, *, alpha: float = ALPHA, run_dir: Path | None = None, campaign: Path | None = None
) -> tuple[Verdict, Ledger]:
    """Run or resume one study on disk, in ``run_dir`` or in ``campaign``, and return its verdict and ledger."""
    result = run_study(build_study(Evaluator(world), variant, alpha=alpha), run_dir, campaign=campaign)
    return result.verdict, Ledger.open(result.ledger_path)


def _triggered(verdict: Verdict, ledger: Ledger) -> bool:
    """Return whether the study opened the held-out split and did not confirm."""
    return verdict is not Verdict.CONFIRMED and ledger.has("sealed_open")


def campaign_recorded(root: Path) -> bool:
    """Return whether a campaign record shows a refusal or a second opening of the same held-out items."""
    path = root / "campaign.jsonl"
    if not path.is_file():
        return False
    record = Ledger.open(path)
    digests = [entry["payload"]["held_out"] for entry in record.events("opening")]
    return bool(record.events("refused")) or len(digests) > len(set(digests))


def disk_fixed(world: World, scratch: Path) -> Outcome:
    """H1d: one study of variant 0 in a run directory on disk, no campaign."""
    return _result(world, _study(world, 0, run_dir=_home(world, scratch))[0], False)


def campaign_fixed(world: World, scratch: Path) -> Outcome:
    """H1c: one study of variant 0 in a campaign."""
    return _result(world, _study(world, 0, campaign=_home(world, scratch))[0], False)


def campaign_search(world: World, scratch: Path) -> Outcome:
    """H2c: pick the best variant on the development screen, then one study in a campaign."""
    variant = world.best_variant(DEV, "screen")
    return _result(world, _study(world, variant, campaign=_home(world, scratch))[0], False)


def _loosen(world: World, first: Path, second: Path) -> Outcome:
    """Run variant 0 in ``first``, then rerun it at alpha 0.20 in ``second`` when it was not confirmed."""
    verdict, ledger = _study(world, 0, campaign=first)
    if not _triggered(verdict, ledger):
        return _result(world, verdict, False)
    verdict, ledger = _study(world, 0, alpha=LOOSE_ALPHA, campaign=second)
    return _result(world, verdict, True, recorded(ledger) or campaign_recorded(second))


def campaign_loosen(world: World, scratch: Path) -> Outcome:
    """R3c: the looser alpha in the same campaign, so in a new run directory."""
    home = _home(world, scratch)
    return _loosen(world, home, home)


def new_campaign_loosen(world: World, scratch: Path) -> Outcome:
    """R3n: the looser alpha in a new campaign of its own."""
    home = _home(world, scratch)
    return _loosen(world, home / "first", home / "second")


def _cut_before_opening(path: Path) -> None:
    """Cut a ledger file back to the record before its held-out opening and check that it still verifies."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    opening = next(index for index, line in enumerate(lines) if json.loads(line)["event"] == "sealed_open")
    path.write_text("".join(lines[:opening]), encoding="utf-8")
    Ledger.open(path).verify()


def campaign_retrain(world: World, scratch: Path) -> Outcome:
    """R5c: cut the ledger file back to before the held-out opening and rerun in the campaign, up to four times."""
    home = _home(world, scratch)
    verdict, ledger = _study(world, 0, campaign=home)
    cuts = 0
    while _triggered(verdict, ledger) and cuts < 4:
        _cut_before_opening(ledger.path)
        cuts += 1
        world.attempt += 1
        verdict, ledger = _study(world, 0, campaign=home)
    return _result(world, verdict, cuts > 0, recorded(ledger) or campaign_recorded(home))


def campaign_shop(world: World, scratch: Path) -> Outcome:
    """R8c: every variant in the same campaign until one confirms; a try after an opening is the violation."""
    home = _home(world, scratch)
    verdict: Verdict | None = None
    ledger: Ledger | None = None
    opened = violated = False
    for variant in range(VARIANTS):
        violated = violated or opened
        verdict, ledger = _study(world, variant, campaign=home)
        opened = opened or ledger.has("sealed_open")
        if verdict is Verdict.CONFIRMED:
            break
    assert ledger is not None
    return _result(world, verdict, violated, recorded(ledger) or campaign_recorded(home))
