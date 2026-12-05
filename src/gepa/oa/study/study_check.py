"""Dry-run report for a study plan."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gepa.oa.study.entities import RunContext, as_evaluation_result
from gepa.oa.study.gates import EffectType, expected_effect
from gepa.oa.study.ladder_power import PowerPlan, ladder_power, required_seeds
from gepa.oa.study.search import Search
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.t_test import one_sided_null_rate
from gepa.oa.study.trend import GrowthPower, growth_power

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


@dataclass(frozen=True)
class StudyCheck:
    """The lines and pilot measurements from a dry run."""

    study_name: str
    lines: tuple[str, ...]
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    observed_sd: float | None = None

    def __str__(self) -> str:
        """Return the report as one block of text."""
        return "\n".join(self.lines)


def _rung_lines(study: Study) -> list[str]:
    """Return one line per rung and the best and worst case cost."""
    lines = ["  ladder"]
    evaluations = 0
    cost = 0.0
    for rung in study.ladder.rungs:
        per_rung = 2 * rung.cap
        evaluations += per_rung
        cost += rung.full_cost
        span = study.ladder.seed_values(rung.cap)
        seeds_text = f"{rung.seeds} seeds" if rung.cap == rung.seeds else f"{rung.seeds}->{rung.cap} seeds"
        lines.append(
            f"    {rung.label:<16} {seeds_text} {span.start}-{span.stop - 1}  "
            f"cost {rung.full_cost:g}  {per_rung} evaluations"
        )
    first = study.ladder.rungs[0]
    lines.append(f"  worst case   {evaluations} evaluations, cost {cost:g}")
    lines.append(f"  best case    {2 * first.seeds} evaluations, cost {first.cost:g} (killed at the screen)")
    budget = "none" if study.ladder.budget is None else f"{study.ladder.budget:g}"
    lines.append(f"  budget       {budget}")
    return lines


def _effect_lines(study: Study) -> list[str]:
    """Return the declared effect model and what a growing plan needs."""
    ladder = study.ladder
    if ladder.effect_over_compute == "constant":
        return ["  effect       constant; every rung tests the same smallest_effect"]
    before_confirm = ladder.rungs[:-1]
    scales = ", ".join(f"{rung.scale:g}" for rung in before_confirm)
    return [
        f"  effect       grows with compute (exponent {ladder.growth_exponent:g})",
        (
            f"    needs at least two rungs at different compute before the confirm rung; "
            f"this plan has {len(before_confirm)} at scales {scales}"
        ),
        "    slope = change in effect per unit of log compute; its confidence interval is the range the data allow",
        "    CONFIRMED needs the confirm interval above 0 and the growth slope's interval above 0",
        "    later rungs kill only when the slope's upper bound is at or below 0",
    ]


def _extension_lines(study: Study) -> list[str]:
    """Return a note when any rung can extend past its first seed batch."""
    extended = [rung for rung in study.ladder.rungs if rung.cap > rung.seeds]
    if not extended:
        return []
    labels = ", ".join(f"{rung.label} ({rung.seeds}->{rung.cap})" for rung in extended)
    return [
        f"  extensions   the gate may run more seeds at a rung when power is short; worst case uses the cap: {labels}"
    ]


def _power_plan(study: Study) -> PowerPlan:
    """Return the declared power inputs for the whole-ladder simulation."""
    return PowerPlan(
        rungs=study.ladder.rungs,
        effect_over_compute=study.ladder.effect_over_compute,
        growth_exponent=study.ladder.growth_exponent,
        smallest_effect=study.claim.smallest_effect,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
        expected_seed_sd=study.claim.expected_seed_sd,
        sd_safety_margin=study.claim.sd_safety_margin,
    )


def _needed_seeds(study: Study, plan: PowerPlan) -> int | None:
    """Return the seeds a uniform confirmatory plan would need."""
    start = max(
        2,
        required_sample_size(
            study.claim.smallest_effect,
            study.claim.expected_seed_sd,
            alpha=study.claim.alpha,
            target_power=study.claim.target_power,
        )
        - 1,
    )
    return required_seeds(plan, trials=300, start=start)


def _power_advice(seeds: int, needed: int | None) -> list[str]:
    """Return the plain-language verdict for the declared seed count."""
    if needed is None:
        return ["    add a rung at a different scale or raise smallest_effect"]
    if seeds >= needed:
        return ["    ok: the declared seeds reach the target on this ladder"]
    return [
        f"    this ladder is a screen: {seeds} seeds explore cheaply, but a confirmatory claim needs {needed} seeds per rung"
    ]


def _power_lines(study: Study) -> list[str]:
    """Return the simulated whole-ladder power and the confirm test's null rate."""
    plan = _power_plan(study)
    seeds = study.ladder.rungs[0].seeds
    declared = ladder_power(plan, trials=600, rng_seed=0)
    needed = _needed_seeds(study, plan)
    need_text = (
        "no seed count up to 64 reaches the target"
        if needed is None
        else f"needs {needed} seeds for {study.claim.target_power:.0%}"
    )
    lines = [
        "  power",
        (
            f"    smallest_effect {study.claim.smallest_effect:g}, expected_seed_sd {study.claim.expected_seed_sd:g}, "
            f"alpha {study.claim.alpha:g}, target {study.claim.target_power:g}"
        ),
        (
            f"    whole ladder at {seeds} seeds: about {declared.power:.0%} power "
            f"({declared.trials} simulated studies); {need_text}"
        ),
    ]
    lines.extend(_power_advice(seeds, needed))
    lines.append(
        f"  confirm test paired t, {study.ladder.rungs[-1].seeds} seeds: one-sided null rate "
        f"{one_sided_null_rate(study.claim.alpha):.3f}"
    )
    return lines


def _growth_estimate(study: Study) -> GrowthPower | None:
    """Return the growth test's expected slope and power at the declared noise."""
    rungs = study.ladder.rungs
    reference = rungs[-1].scale
    effects = [
        expected_effect(
            EffectType.GROWS, study.claim.smallest_effect, rung.scale, reference, study.ladder.growth_exponent
        )
        for rung in rungs
    ]
    return growth_power(
        effects,
        [rung.scale for rung in rungs],
        rungs[0].seeds,
        study.claim.expected_seed_sd,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )


def _growth_lines(study: Study) -> list[str]:
    """Return the growth test's expected slope and power at the declared noise."""
    if study.ladder.effect_over_compute != "grows":
        return []
    rungs = study.ladder.rungs
    power = _growth_estimate(study)
    if power is None:
        return ["  growth test  could not estimate power from these rungs"]
    lines = [
        f"  growth test  {power.rungs} rungs, {rungs[0].seeds} seeds: expected slope {power.slope:.4g}, "
        f"standard error {power.standard_error:.4g}, power about {power.power:.0%}"
    ]
    if power.required_seeds is None:
        lines.append(
            "    the growth test cannot reach the target power at these rungs; add a rung at a different scale "
            "or raise smallest_effect"
        )
    elif power.required_seeds > rungs[-1].seeds:
        lines.append(
            f"    needs {power.required_seeds} seeds per rung for {study.claim.target_power:.0%} power on the growth test alone; "
            f"confirm has {rungs[-1].seeds}."
        )
        lines.append("    the whole-ladder power line above is the plan-level answer; raise seeds or add a rung.")
    else:
        lines.append(f"    needs {power.required_seeds} seeds per rung; ok")
    if any(rung.cap > rung.seeds for rung in rungs[:-1]):
        lines.append("    earlier rungs can extend to their caps; that can raise growth power")
    lines.append('    if you only claim a positive effect, use effect_over_compute="constant"')
    return lines


def _split_lines(study: Study) -> list[str]:
    """Return split sizes and whether each rung's example count fits."""
    lines = [
        "  splits",
        f"    dev {len(study.splits.dev.items)}, held-out {len(study.splits.held_out.items)}",
    ]
    for rung in study.ladder.rungs:
        available = len(study.splits.for_role(rung.role).items)
        flag = "" if rung.examples <= available else f"  SHORT: split has {available}"
        lines.append(f"    {rung.label:<16} uses {rung.examples} of {available}{flag}")
    return lines


def _pilot(study: Study, seeds: int = 2) -> tuple[dict[str, dict[str, float]], float | None, list[str]]:
    """Evaluate a few paired seeds on the first rung and return metrics and SD."""
    rung = study.ladder.rungs[0]
    arms = (study.baseline,) if isinstance(study.treatment, Search) else (study.baseline, study.treatment)
    metrics: dict[str, dict[str, float]] = {arm.name: {} for arm in arms}
    deltas: list[float] = []
    lines: list[str] = []
    first = study.ladder.first_seed + rung.cap
    for seed in range(seeds):
        values: dict[str, float] = {}
        for arm in arms:
            context = RunContext(rung=rung, arm=arm, seed=first + seed, split=study.splits.dev, study=study)
            try:
                result = study.evaluator(arm.candidate, context)
            except Exception as exc:
                lines.append(f"  pilot        {arm.name} raised {type(exc).__name__}: {exc}")
                return metrics, None, lines
            returned = as_evaluation_result(result).metrics
            metrics[arm.name] = {str(key): float(value) for key, value in returned.items()}
            values[arm.name] = metrics[arm.name].get(study.claim.metric, 0.0)
        if len(arms) == 2:
            deltas.append(values[study.treatment.name] - values[study.baseline.name])
    observed = statistics.stdev(deltas) if len(deltas) > 1 else None
    span = f"{first}-{first + seeds - 1}"
    subject = f"{seeds} paired seeds {span} on {rung.label}; observed paired SD {observed or 0:.4g}"
    lines.append(f"  pilot        {subject}" if len(arms) == 2 else "  pilot        search treatment resolved at run")
    return metrics, observed, lines


def _metric_lines(study: Study, metrics: dict[str, dict[str, float]]) -> list[str]:
    """Return the metrics returned by each arm in the pilot."""
    if not metrics:
        return []
    keys = sorted(set().union(*(values.keys() for values in metrics.values())))
    lines = ["  metrics"]
    for arm, values in metrics.items():
        missing = sorted({study.claim.metric, *(guard.name for guard in study.claim.guards)} - set(values))
        detail = "missing " + ", ".join(missing) if missing else "required metrics present"
        rendered = ", ".join(f"{key}={values.get(key, float('nan')):.4g}" for key in keys)
        lines.append(f"    {arm}: {rendered} ({detail})")
    return lines


def check_study(study: Study, *, pilot: bool = True) -> StudyCheck:
    """Return a human-readable dry run, optionally with one pilot evaluation."""
    lines = [f"Study {study.name}"]
    lines.extend(_rung_lines(study))
    lines.extend(_effect_lines(study))
    lines.extend(_extension_lines(study))
    lines.extend(_power_lines(study))
    lines.extend(_growth_lines(study))
    lines.extend(_split_lines(study))
    metrics: dict[str, dict[str, float]] = {}
    observed = None
    if pilot:
        metrics, observed, pilot_lines = _pilot(study)
        lines.extend(pilot_lines)
        lines.extend(_metric_lines(study, metrics))
    lines.append("  reachable    CONFIRMED, REFUTED, INCONCLUSIVE, KILLED, UNAFFORDABLE, INADMISSIBLE")
    return StudyCheck(study.name, tuple(lines), metrics, observed)
