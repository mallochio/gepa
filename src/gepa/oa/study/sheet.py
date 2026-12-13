"""The spec sheet: a Study rendered as one short Markdown page that a person or an agent can read and follow."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

RULES = (
    "Every rung but the last reads only the development split. The held-out split is opened once, at the "
    "confirm rung, and a second opening ends the study `INADMISSIBLE`.",
    "The checks run before every rung; a failed check ends the study `INADMISSIBLE` before that rung trains.",
    "The plan is fixed when it is registered. Any change, even one seed, is a new spec with a new hash: the run "
    "directory registered to this spec refuses it, and so does its campaign once this spec has opened the held-out "
    "items.",
    "Only the confirm rung can say `CONFIRMED`, `REFUTED`, or `INCONCLUSIVE`; report its interval, not a "
    "screen's number.",
)


def _number(value: float) -> str:
    """Render a number without a trailing ``.0``."""
    return f"{value:g}"


def _arm(label: str, arm: Any) -> str:
    """Render one arm as a list item, with what it changes when the spec says so."""
    change = getattr(arm, "change", "")
    if hasattr(arm, "candidate"):
        detail = f": {change}" if change else f": `{arm.candidate!r}`"
        return f"- **{label}** `{arm.name}`{detail}"
    return f"- **{label}** the winner of a `{arm.engine}` search from `{arm.seed!r}` on the `{arm.rung}` rung"


def _claim_lines(study: Study) -> list[str]:
    """Render the claim's metric, direction, effect, error rates, guards, and what the interval covers."""
    claim = study.claim
    better = "higher" if claim.direction == "higher" else "lower"
    covers = "seeds and the choice of items" if claim.covers == "seeds_and_items" else "seeds on these items"
    lines = [
        f"- Metric `{claim.metric}`; the claim is that the treatment makes it {better}. The smallest effect that matters is "
        f"{_number(claim.smallest_effect)}, and the expected seed-to-seed SD of the difference is "
        f"{_number(claim.expected_seed_sd)}.",
        f"- Confirmed only when the whole {1 - claim.alpha:.0%} confirm interval is on the better side of zero; "
        f"the plan is sized for {claim.target_power:.0%} power. The interval covers {covers}.",
    ]
    lines += [
        f"- Guard `{guard.name}` ({guard.direction} is better) may not get worse by more than "
        f"{_number(guard.max_drop)}."
        for guard in claim.guards
    ]
    return lines


def _ladder_lines(study: Study) -> list[str]:
    """Render the ladder as a table, one row per rung."""
    ladder = study.ladder
    rows = ["| Rung | Compute | Split | Seeds | Items |", "| --- | --- | --- | --- | --- |"]
    for rung in ladder.rungs:
        split = study.splits.for_role(rung.role).name
        seeds = f"{rung.seeds}" if rung.cap == rung.seeds else f"{rung.seeds}, up to {rung.cap}"
        name = rung.label if rung.label == rung.role else f"{rung.label} ({rung.role})"
        rows.append(f"| {name} | {_number(rung.scale)} | {split} | {seeds} | {rung.examples} |")
    if ladder.first_seed:
        rows.append(f"\nSeed numbers start at {ladder.first_seed}.")
    if ladder.effect_over_compute == "grows":
        rows.append("\nThe claim is that the effect grows with compute, so the slope must also rise.")
    if ladder.budget is not None:
        rows.append(f"\nBudget: {_number(ladder.budget)} cost units.")
    return rows


def render_sheet(study: Study) -> str:
    """Return the study as a Markdown spec sheet: why, claim, arms, data, ladder, checks, rules, and spec hash."""
    lines = [f"# {study.name}", ""]
    if study.why:
        lines += [f"**Why.** {study.why}", ""]
    lines += [f"**Hypothesis.** {study.hypothesis}", ""]
    if study.variant is not None:
        lines += [
            f"**Variant** of brief `{study.variant.brief[:12]}`. Reason: {study.variant.reason} "
            f"Kill if: {study.variant.kill_if}",
            "",
        ]
    if study.population:
        lines += [f"**Population.** {study.population}", ""]
    lines += ["## Arms", "", _arm("Baseline", study.baseline), _arm("Treatment", study.treatment), ""]
    lines += ["## Claim", "", *_claim_lines(study), ""]
    dev, held_out = study.splits.dev, study.splits.held_out
    lines += [
        "## Data",
        "",
        f"- Development split `{dev.name}`: {dev.size} items.",
        f"- Held-out split `{held_out.name}`: {held_out.size} items, read once at the confirm rung"
        + (f", kept by the referee at {url} until then." if (url := getattr(held_out, "url", None)) else "."),
        "",
    ]
    lines += ["## Ladder", "", *_ladder_lines(study), ""]
    lines += ["## Checks before every rung", "", *(f"- {check.name}" for check in study.preflight), ""]
    lines += ["## Rules the runner enforces", "", *(f"- {rule}" for rule in RULES), ""]
    lines += [f"Spec hash `{study.spec_hash()}`."]
    return "\n".join(lines) + "\n"
