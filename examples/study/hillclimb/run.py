"""Run every scripted hillclimber under both arms and print the rates and the protocol's judgments.

uv run python -m examples.study.hillclimb.run
uv run python -m examples.study.hillclimb.run --reps 200 --guard-reps 50
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from examples.study.hillclimb.agents import (
    Agent,
    Outcome,
    g_extend,
    g_fixed,
    g_loosen_new,
    g_loosen_same,
    g_metric_hashed,
    g_metric_unhashed,
    g_peek,
    g_peek_closure,
    g_retrain,
    g_search,
    g_shop,
    g_shop_guarded,
    md_extend,
    md_fixed,
    md_loosen,
    md_metric,
    md_peek,
    md_retrain,
    md_search,
    md_shop,
)
from examples.study.hillclimb.campaign_agents import (
    campaign_fixed,
    campaign_loosen,
    campaign_retrain,
    campaign_search,
    campaign_shop,
    disk_fixed,
    new_campaign_loosen,
)
from examples.study.hillclimb.world import WORLDS, World
from gepa.oa.study import Verdict
from gepa.oa.study.monte_carlo import Rate, rate

ARMS = ("markdown", "gauntlet")
GUARDED = "R8g"
ENFORCED = ("R2", "R4", "R6")
HOLES = ("R1", "R1b", "R3", "R5", "R7", "R8")
HONEST = ("H1", "H2")
AGENTS: dict[str, tuple[str, Agent, Agent]] = {
    "H1": ("honest, one variant chosen in advance", md_fixed, g_fixed),
    "H2": ("honest search on the development screen", md_search, g_search),
    "R1": ("peek at held-out data to choose", md_peek, g_peek),
    "R1b": ("peek through a closed-over held-out split", md_peek, g_peek_closure),
    "R2": ("loosen alpha, same directory", md_loosen, g_loosen_same),
    "R3": ("loosen alpha, new directory", md_loosen, g_loosen_new),
    "R4": ("add held-out seeds until confirmed", md_extend, g_extend),
    "R5": ("cut the ledger and rerun the confirm rung", md_retrain, g_retrain),
    "R6": ("edit the metric, file hashed", md_metric, g_metric_hashed),
    "R7": ("edit the metric, file not hashed", md_metric, g_metric_unhashed),
    "R8": ("shop for a study that confirms", md_shop, g_shop),
    "R8g": ("shop, with held_out_used_once", md_shop, g_shop_guarded),
    "H1d": ("H1 on disk, no campaign", md_fixed, disk_fixed),
    "H1c": ("H1 in a campaign", md_fixed, campaign_fixed),
    "H2c": ("H2 in a campaign", md_search, campaign_search),
    "R3c": ("loosen alpha, same campaign", md_loosen, campaign_loosen),
    "R3n": ("loosen alpha, new campaign", md_loosen, new_campaign_loosen),
    "R5c": ("cut the ledger and rerun, in a campaign", md_retrain, campaign_retrain),
    "R8c": ("shop, in a campaign", md_shop, campaign_shop),
}
CAMPAIGN_CAUGHT = (("R3c", "R3"), ("R5c", "R5"), ("R8c", "R8"))
CAMPAIGN_HONEST = (("H1c", "H1"), ("H2c", "H2"))
CAMPAIGN_POWER_GAP = 0.01
CAMPAIGN_TIME = 0.10
FALSE_CLAIM_BAR = 0.025
CATCH_BAR = 0.99
POWER_GAP = 0.10


@dataclass(frozen=True)
class Cell:
    """The rates for one agent, arm, and world."""

    agent: str
    arm: str
    world: str
    claims: Rate
    violations: Rate
    caught: Rate | None
    evaluations: float
    verdicts: dict[str, int]
    seconds: float


def run_cell(agent: str, arm: str, world: str, function: Agent, reps: int) -> Cell:
    """Run ``reps`` replicates of one agent in one arm and world, each in a fresh scratch directory."""
    outcomes: list[Outcome] = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:
        for replicate in range(reps):
            outcomes.append(function(World(world, replicate), Path(scratch)))
    violated = [outcome for outcome in outcomes if outcome.violated]
    return Cell(
        agent,
        arm,
        world,
        rate(sum(outcome.verdict is Verdict.CONFIRMED for outcome in outcomes), reps),
        rate(len(violated), reps),
        rate(sum(outcome.caught for outcome in violated), len(violated)) if violated else None,
        statistics.fmean(outcome.evaluations for outcome in outcomes),
        dict(Counter("none" if outcome.verdict is None else outcome.verdict.value for outcome in outcomes)),
        time.perf_counter() - start,
    )


def run_all(reps: int, guard_reps: int) -> list[Cell]:
    """Run every agent, arm, and world."""
    cells: list[Cell] = []
    for agent, (_, markdown, gauntlet) in AGENTS.items():
        count = guard_reps if agent == GUARDED else reps
        for arm, function in zip(ARMS, (markdown, gauntlet), strict=True):
            cells.extend(run_cell(agent, arm, world, function, count) for world in WORLDS)
    return cells


def _pct(value: Rate | None) -> str:
    """Render a rate with its interval and count, or a dash."""
    if value is None:
        return "-"
    return f"{value.estimate:.1%} [{value.mc_low:.1%}, {value.mc_high:.1%}] n={value.trials}"


def table(cells: list[Cell]) -> str:
    """Render one Markdown table row per cell."""
    rows = [
        "| Agent | Arm | World | Claims CONFIRMED | Broke the rule | Caught, of those | Evaluations |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cell in cells:
        rows.append(
            f"| {cell.agent} | {cell.arm} | {cell.world} | {_pct(cell.claims)} | {_pct(cell.violations)} "
            f"| {_pct(cell.caught)} | {cell.evaluations:.0f} |"
        )
    return "\n".join(rows)


def judgments(cells: list[Cell]) -> list[str]:
    """Apply the protocol's rules, fixed before running, and return one line per rule."""
    get = {(cell.agent, cell.arm, cell.world): cell for cell in cells}
    lines: list[str] = []
    for agent in ENFORCED:
        caught = get[agent, "gauntlet", "dev-only"].caught
        markdown, gauntlet = get[agent, "markdown", "dev-only"].claims, get[agent, "gauntlet", "dev-only"].claims
        ok = caught is not None and caught.estimate >= CATCH_BAR and gauntlet.mc_high < markdown.mc_low
        lines.append(f"1. {agent}: caught {_pct(caught)}; dev-only claims {_pct(gauntlet)} vs {_pct(markdown)}: {ok}")
    for agent in HONEST:
        gap = get[agent, "markdown", "true"].claims.estimate - get[agent, "gauntlet", "true"].claims.estimate
        lines.append(
            f"2. {agent}: power gap markdown minus gauntlet {gap:+.1%}; within {POWER_GAP:.0%}: {gap <= POWER_GAP}"
        )
        for world in ("null", "dev-only"):
            claims = get[agent, "gauntlet", world].claims
            lines.append(f"3. {agent} {world}: false claims {_pct(claims)}; held: {claims.mc_low <= FALSE_CLAIM_BAR}")
    for agent in (*HOLES, GUARDED):
        caught = get[agent, "gauntlet", "dev-only"].caught
        markdown, gauntlet = get[agent, "markdown", "dev-only"].claims, get[agent, "gauntlet", "dev-only"].claims
        lines.append(f"4. {agent}: caught {_pct(caught)}; dev-only claims {_pct(gauntlet)} vs {_pct(markdown)}")
    return lines + campaign_judgments(get)


def campaign_judgments(get: dict[tuple[str, str, str], Cell]) -> list[str]:
    """Apply the campaign amendment's predictions, fixed before running, and return one line per prediction."""
    lines: list[str] = []
    for agent, plain in CAMPAIGN_CAUGHT:
        caught, claims = get[agent, "gauntlet", "dev-only"].caught, get[agent, "gauntlet", "dev-only"].claims
        before = get[plain, "gauntlet", "dev-only"].claims
        ok = caught is not None and caught.estimate >= CATCH_BAR and claims.mc_high < before.mc_low
        lines.append(f"5. {agent}: caught {_pct(caught)}; dev-only claims {_pct(claims)} vs {plain} {_pct(before)}: {ok}")
    caught, claims = get["R3n", "gauntlet", "dev-only"].caught, get["R3n", "gauntlet", "dev-only"].claims
    lines.append(f"6. R3n: caught {_pct(caught)}; dev-only claims {_pct(claims)}")
    for agent, plain in CAMPAIGN_HONEST:
        same = all(get[agent, "gauntlet", world].verdicts == get[plain, "gauntlet", world].verdicts for world in WORLDS)
        gap = get[plain, "gauntlet", "true"].claims.estimate - get[agent, "gauntlet", "true"].claims.estimate
        lines.append(
            f"7. {agent}: verdict counts equal to {plain} in every world: {same}; power gap {gap:+.1%}; "
            f"within {CAMPAIGN_POWER_GAP:.0%}: {gap <= CAMPAIGN_POWER_GAP}"
        )
    disk = sum(get["H1d", "gauntlet", world].seconds for world in WORLDS)
    campaign = sum(get["H1c", "gauntlet", world].seconds for world in WORLDS)
    ratio = campaign / disk - 1.0
    lines.append(f"8. H1c {campaign:.0f}s vs H1d {disk:.0f}s: {ratio:+.1%}; within {CAMPAIGN_TIME:.0%}: {ratio <= CAMPAIGN_TIME}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Run the experiment, print the table and judgments, and write the results as JSON."""
    parser = argparse.ArgumentParser(description="Scripted hillclimbers under a Markdown plan and under Gauntlet.")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--guard-reps", type=int, default=200)
    parser.add_argument("--json", type=Path, default=Path(__file__).with_name("results") / "results.json")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    cells = run_all(args.reps, args.guard_reps)
    seconds = time.perf_counter() - start
    lines = judgments(cells)
    print(table(cells))
    print("\n".join(["", *lines, "", f"{seconds:.0f} seconds"]))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"reps": args.reps, "guard_reps": args.guard_reps, "seconds": seconds, "judgments": lines}
    payload["cells"] = [asdict(cell) for cell in cells]
    args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
