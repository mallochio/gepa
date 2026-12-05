"""Full Monte Carlo harness for Gauntlet's screen-then-confirm ladder.

The harness simulates complete studies on the approved six-seed ladder:

* a 0.8B screen that can promote, kill, or stop as UNAFFORDABLE;
* a 2B scale check that stops if the point estimate is non-positive but does
  not re-test the same ``smallest_effect`` null at a second look;
* a 2B confirm rung, run on fresh seeds, that makes the claim.

The first screen is the only effect-size kill gate. Repeating the 6-seed
``smallest_effect`` screen at the 2B rung would compound its false-kill rate; the
``--all-screens-kill`` option simulates that alternative so the cost is
visible. The default is the first-screen rule.

The synthetic evaluator draws item-level paired scores with a seed-level shock
and a score trend across scales. The effect model is known: ``constant`` holds
the effect fixed, while ``grows`` reaches ``smallest_effect`` at the 2B scale and is
smaller at the 0.8B screen. The power check uses the declared per-seed SD with
a 5% finite-sample inflation. This is the margin that keeps six seeds at
``SD = 0.80 * smallest_effect`` and makes ``SD = 0.85 * smallest_effect`` UNAFFORDABLE;
without it, the normal formula would allow a six-seed confirm whose simulated
power is below 0.80.

The analytic rates use a normal approximation derived independently of the
bootstrap, gate, and sample-size code under test. They are a sanity check, not
a replacement for the simulation.

Run with::

    uv run python -m gepa.oa.study.simulation --reps 2000 --bootstrap 200

Wilson 95% intervals describe Monte Carlo noise in a simulated rate.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from gepa.oa.study.analytic import AnalyticConfig, AnalyticRates
from gepa.oa.study.analytic import analytic_rates as _analytic_rates
from gepa.oa.study.gates import EffectType, GateConfig, GateDecision, decide_gate
from gepa.oa.study.harness import wilson_interval
from gepa.oa.study.stats import EffectEstimate, required_sample_size
from gepa.oa.study.synthetic import Rung, SyntheticEffect, SyntheticEvaluator
from gepa.oa.study.t_test import mean_t_test

DEFAULT_MIN_EFFECT = 0.1
DEFAULT_ALPHA = 0.05
DEFAULT_TARGET_POWER = 0.8
DEFAULT_MAX_SEEDS = 6
DEFAULT_POWER_CHECK_INFLATION = 1.05
DEFAULT_ITEMS_PER_SEED = 10
DEFAULT_ITEM_SD = 0.05
DEFAULT_REFERENCE_SCALE = 4.0
DEFAULT_GROWTH_EXPONENT = 0.5
DEFAULT_BASELINE_MEAN = 0.5
DEFAULT_BASELINE_SD = 0.5
DEFAULT_ITEM_DIFFICULTY_SD = 0.5
DEFAULT_BASELINE_SCALE_SLOPE = 1.0
DEFAULT_SD_RATIOS = (
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    1.00,
    1.25,
    1.50,
    2.00,
)
GROWS_SURVIVAL_TARGET = 0.99
SCREEN_KILL_TARGET = 0.10

_NORMAL = statistics.NormalDist()


def _confirm_verdict(analysis: EffectEstimate) -> SimulationVerdict:
    """Return the t-test verdict for a confirm rung."""
    if analysis.ci_low > 0:
        return SimulationVerdict.CONFIRMED
    if analysis.ci_high < 0:
        return SimulationVerdict.REFUTED
    return SimulationVerdict.INCONCLUSIVE


class SimulationVerdict(str, Enum):
    """Terminal outcome of one simulated study."""

    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    KILLED = "killed"
    UNAFFORDABLE = "unaffordable"
    INCONCLUSIVE = "inconclusive"


class ScreenKillScope(str, Enum):
    """Which rung may kill a true effect for missing ``smallest_effect``."""

    FIRST = "first"
    ALL = "all"


@dataclass(frozen=True)
class SimulationConfig:
    """Claim-level settings for the simulation."""

    smallest_effect: float = DEFAULT_MIN_EFFECT
    alpha: float = DEFAULT_ALPHA
    target_power: float = DEFAULT_TARGET_POWER
    max_seeds: int = DEFAULT_MAX_SEEDS
    power_check_inflation: float = DEFAULT_POWER_CHECK_INFLATION
    screen_kill_scope: ScreenKillScope = ScreenKillScope.FIRST

    def __post_init__(self) -> None:
        """Reject invalid statistical and seed settings."""
        if self.smallest_effect <= 0:
            raise ValueError(f"smallest_effect must be positive, got {self.smallest_effect}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not self.alpha < self.target_power < 1.0:
            raise ValueError(f"target_power must be in (alpha, 1), got {self.target_power}")
        if self.max_seeds < 2:
            raise ValueError(f"max_seeds must be at least 2, got {self.max_seeds}")
        if self.power_check_inflation <= 0:
            raise ValueError(f"power_check_inflation must be positive, got {self.power_check_inflation}")


def default_ladder(*, items_per_seed: int = DEFAULT_ITEMS_PER_SEED) -> tuple[Rung, ...]:
    """The approved 6/6/6 ladder with one screen, one scale check, and one confirm."""
    if items_per_seed < 1:
        raise ValueError(f"items_per_seed must be positive, got {items_per_seed}")
    examples = DEFAULT_MAX_SEEDS * items_per_seed
    return (
        Rung(
            label="screen-0.8B",
            scale=1.0,
            examples=examples,
            seeds=DEFAULT_MAX_SEEDS,
            cost=1.0 * DEFAULT_MAX_SEEDS,
            role="screen",
        ),
        Rung(
            label="scale-2B",
            scale=DEFAULT_REFERENCE_SCALE,
            examples=examples,
            seeds=DEFAULT_MAX_SEEDS,
            cost=8.0 * DEFAULT_MAX_SEEDS,
            role="scale",
        ),
        Rung(
            label="confirm-2B",
            scale=DEFAULT_REFERENCE_SCALE,
            examples=examples,
            seeds=DEFAULT_MAX_SEEDS,
            cost=8.0 * DEFAULT_MAX_SEEDS,
            role="confirm",
        ),
    )


def effect_for_sd_ratio(
    sd_ratio: float,
    effect_type: EffectType,
    *,
    magnitude: float = DEFAULT_MIN_EFFECT,
    smallest_effect: float = DEFAULT_MIN_EFFECT,
    items_per_seed: int = DEFAULT_ITEMS_PER_SEED,
    item_sd: float = DEFAULT_ITEM_SD,
    reference_scale: float = DEFAULT_REFERENCE_SCALE,
    growth_exponent: float = DEFAULT_GROWTH_EXPONENT,
) -> SyntheticEffect:
    """Build an effect whose per-seed SD is ``sd_ratio * smallest_effect`` at every rung."""
    if sd_ratio <= 0:
        raise ValueError(f"sd_ratio must be positive, got {sd_ratio}")
    if item_sd <= 0:
        raise ValueError(f"item_sd must be positive, got {item_sd}")
    target_sd = sd_ratio * smallest_effect
    item_variance = item_sd * item_sd / items_per_seed
    if item_variance > target_sd * target_sd:
        raise ValueError(
            f"item noise {math.sqrt(item_variance):.4g} exceeds target SD {target_sd:.4g}; reduce item_sd or raise items_per_seed"
        )
    seed_sd = math.sqrt(target_sd * target_sd - item_variance)
    return SyntheticEffect(
        effect_type=effect_type,
        magnitude=magnitude,
        reference_scale=reference_scale,
        growth_exponent=growth_exponent,
        item_sd=item_sd,
        seed_sd=seed_sd,
        baseline_mean=DEFAULT_BASELINE_MEAN,
        baseline_sd=DEFAULT_BASELINE_SD,
        item_difficulty_sd=DEFAULT_ITEM_DIFFICULTY_SD,
        baseline_scale_slope=DEFAULT_BASELINE_SCALE_SLOPE,
        noise_scale_slope=0.0,
    )


@dataclass(frozen=True)
class SimulationOutcome:
    """One simulated study's terminal outcome and the path that produced it."""

    verdict: SimulationVerdict
    stage: str
    rung_label: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    survived_first_rung: bool
    first_screen_killed: bool
    total_screen_killed: bool
    power_stopped: bool

    def as_dict(self) -> dict[str, object]:
        """Return the outcome as a JSON-serializable mapping."""
        return asdict(self)


@dataclass(frozen=True)
class ScreenConfirmStudy:
    """A synthetic effect and the screen/scale/confirm ladder it walks."""

    effect: SyntheticEffect
    rungs: tuple[Rung, ...]
    config: SimulationConfig

    def __post_init__(self) -> None:
        """Reject a ladder without exactly one screen and confirm rung."""
        screens = [rung for rung in self.rungs if rung.role == "screen"]
        scales = [rung for rung in self.rungs if rung.role == "scale"]
        confirms = [rung for rung in self.rungs if rung.role == "confirm"]
        if len(screens) != 1:
            raise ValueError(f"a study needs exactly one screen rung, got {len(screens)}")
        if len(scales) > 1:
            raise ValueError(f"a study supports at most one scale rung, got {len(scales)}")
        if len(confirms) != 1:
            raise ValueError(f"a study needs exactly one confirm rung, got {len(confirms)}")
        if any(rung.seeds != self.config.max_seeds for rung in self.rungs):
            raise ValueError("all rungs must use max_seeds clusters in this harness")
        if any(rung.seeds < 2 for rung in self.rungs):
            raise ValueError("all rungs need at least two seed clusters")

    @property
    def screen_rung(self) -> Rung:
        """Return the single screening rung."""
        return next(rung for rung in self.rungs if rung.role == "screen")

    @property
    def scale_rungs(self) -> tuple[Rung, ...]:
        """Return the optional scale rungs."""
        return tuple(rung for rung in self.rungs if rung.role == "scale")

    @property
    def confirm_rung(self) -> Rung:
        """Return the single confirm rung."""
        return next(rung for rung in self.rungs if rung.role == "confirm")

    def _analyze(
        self, evaluator: SyntheticEvaluator, rung: Rung, rng: random.Random, n_resamples: int
    ) -> EffectEstimate:
        """Return the cluster-level t interval for one rung's synthetic sample."""
        del n_resamples
        sample = evaluator.sample(rung, rng)
        grouped: dict[int, list[float]] = {}
        for cluster, delta in zip(sample.cluster_ids, sample.deltas, strict=True):
            grouped.setdefault(cluster, []).append(delta)
        means = [statistics.fmean(values) for values in grouped.values()]
        return mean_t_test(means, confidence=1.0 - self.config.alpha)

    def _decision(self, analysis: EffectEstimate, rung: Rung, first_screen: bool) -> GateDecision:
        """Apply the shared gate to one synthetic rung."""
        index = self.rungs.index(rung)
        next_rung = self.rungs[index + 1] if index + 1 < len(self.rungs) else None
        return decide_gate(
            analysis,
            scale=rung.scale,
            config=GateConfig(
                smallest_effect=self.config.smallest_effect,
                alpha=self.config.alpha,
                target_power=self.config.target_power,
                sd_safety_margin=self.config.power_check_inflation,
                max_seeds=self.config.max_seeds,
                effect_type=self.effect.effect_type,
                reference_scale=self.confirm_rung.scale,
                growth_exponent=self.effect.growth_exponent,
            ),
            design_sd=SyntheticEvaluator(self.effect).design_sd(rung),
            has_next_rung=next_rung is not None,
            next_rung_affordable=True,
            first_screen=first_screen,
        )

    def _outcome(
        self,
        verdict: SimulationVerdict,
        stage: str,
        rung: Rung,
        analysis: EffectEstimate | None,
        *,
        survived: bool,
        first_killed: bool,
        total_killed: bool,
        power_stopped: bool,
    ) -> SimulationOutcome:
        """Build one outcome record."""
        return SimulationOutcome(
            verdict=verdict,
            stage=stage,
            rung_label=rung.label,
            estimate=None if analysis is None else analysis.estimate,
            ci_low=None if analysis is None else analysis.ci_low,
            ci_high=None if analysis is None else analysis.ci_high,
            survived_first_rung=survived,
            first_screen_killed=first_killed,
            total_screen_killed=total_killed,
            power_stopped=power_stopped,
        )

    def _confirm_power(self, analysis: EffectEstimate, rung: Rung, evaluator: SyntheticEvaluator) -> tuple[bool, int]:
        """Return whether the confirm rung is unaffordable and the required seeds."""
        needed = required_sample_size(
            self.config.smallest_effect,
            max(analysis.unit_sd, evaluator.design_sd(rung)) * self.config.power_check_inflation,
            alpha=self.config.alpha,
            target_power=self.config.target_power,
        )
        return needed > self.config.max_seeds, needed

    def _confirm_unaffordable(
        self, rung: Rung, survived: bool, first_killed: bool, total_killed: bool
    ) -> SimulationOutcome:
        """Build the confirm power-stop outcome."""
        return self._outcome(
            SimulationVerdict.UNAFFORDABLE,
            "power",
            rung,
            None,
            survived=survived,
            first_killed=first_killed,
            total_killed=total_killed,
            power_stopped=True,
        )

    def _confirm_outcome(
        self,
        analysis: EffectEstimate,
        rung: Rung,
        evaluator: SyntheticEvaluator,
        survived: bool,
        first_killed: bool,
        total_killed: bool,
    ) -> SimulationOutcome:
        """Apply the confirm power check and paired t-test."""
        unaffordable, _ = self._confirm_power(analysis, rung, evaluator)
        if unaffordable:
            return self._confirm_unaffordable(rung, survived, first_killed, total_killed)
        return self._outcome(
            _confirm_verdict(analysis),
            "confirm",
            rung,
            analysis,
            survived=survived,
            first_killed=first_killed,
            total_killed=total_killed,
            power_stopped=False,
        )

    def _kill_outcome(
        self,
        analysis: EffectEstimate,
        rung: Rung,
        index: int,
        survived: bool,
        first_killed: bool,
    ) -> SimulationOutcome:
        """Build a screen-kill outcome."""
        return self._outcome(
            SimulationVerdict.KILLED,
            rung.role,
            rung,
            analysis,
            survived=survived if index else False,
            first_killed=first_killed or index == 0,
            total_killed=True,
            power_stopped=False,
        )

    def _unaffordable_outcome(
        self,
        analysis: EffectEstimate,
        rung: Rung,
        reason: str,
        survived: bool,
        first_killed: bool,
        total_killed: bool,
    ) -> SimulationOutcome:
        """Build an unaffordable outcome from the shared gate."""
        stopped = "power check" in reason
        return self._outcome(
            SimulationVerdict.UNAFFORDABLE,
            "power" if stopped else rung.role,
            rung,
            analysis,
            survived=survived,
            first_killed=first_killed,
            total_killed=total_killed,
            power_stopped=stopped,
        )

    def _screen_outcome(
        self,
        analysis: EffectEstimate,
        rung: Rung,
        index: int,
        survived: bool,
        first_killed: bool,
        total_killed: bool,
    ) -> SimulationOutcome | None:
        """Apply the screen or scale gate, returning a terminal outcome when it stops."""
        first_screen = index == 0 or (self.config.screen_kill_scope is ScreenKillScope.ALL and rung.role == "screen")
        decision = self._decision(analysis, rung, first_screen)
        if decision.action.value == "kill":
            return self._kill_outcome(analysis, rung, index, survived, first_killed)
        if decision.action.value == "unaffordable":
            return self._unaffordable_outcome(analysis, rung, decision.reason, survived, first_killed, total_killed)
        if decision.action.value == "extend" and index + 1 >= len(self.rungs):
            return self._unaffordable_outcome(analysis, rung, "ladder exhausted", survived, first_killed, total_killed)
        return None

    def run(self, rng: random.Random, *, bootstrap_resamples: int = 200) -> SimulationOutcome:
        """Walk the ladder once through the shared gate and return its verdict."""
        if bootstrap_resamples < 2:
            raise ValueError(f"bootstrap_resamples must be at least 2, got {bootstrap_resamples}")
        evaluator = SyntheticEvaluator(self.effect)
        survived = True
        first_killed = False
        total_killed = False
        for index, rung in enumerate(self.rungs):
            analysis = self._analyze(evaluator, rung, rng, bootstrap_resamples)
            if rung.role == "confirm":
                return self._confirm_outcome(analysis, rung, evaluator, survived, first_killed, total_killed)
            outcome = self._screen_outcome(analysis, rung, index, survived, first_killed, total_killed)
            if outcome is not None:
                return outcome
            if index == 0 and self.config.screen_kill_scope is ScreenKillScope.FIRST:
                survived = True
        raise RuntimeError("simulation ladder ended without a verdict")


@dataclass(frozen=True)
class Rate:
    """One simulated rate with its Monte Carlo interval and independent expectation."""

    estimate: float
    mc_low: float
    mc_high: float
    target: float | None
    direction: str
    analytic: float
    successes: int
    trials: int
    result: str

    def as_dict(self) -> dict[str, object]:
        """Return the rate as a JSON-serializable mapping."""
        return asdict(self)


@dataclass(frozen=True)
class SdRow:
    """All reported rates at one paired per-seed SD ratio."""

    sd_ratio: float
    false_confirmed: Rate
    power: Rate
    screen_kill: Rate
    grows_survival: Rate
    unaffordable: Rate
    status: str

    @property
    def passed(self) -> bool:
        """Return whether the row meets every target."""
        return self.status == "PASS"

    def as_dict(self) -> dict[str, object]:
        """Return the row and its nested rates as a JSON-serializable mapping."""
        return {
            "sd_ratio": self.sd_ratio,
            "false_confirmed": self.false_confirmed.as_dict(),
            "power": self.power.as_dict(),
            "screen_kill": self.screen_kill.as_dict(),
            "grows_survival": self.grows_survival.as_dict(),
            "unaffordable": self.unaffordable.as_dict(),
            "status": self.status,
        }


def analytic_rates(effect: SyntheticEffect, rungs: tuple[Rung, ...], config: SimulationConfig) -> AnalyticRates:
    """Expected constant-effect rates under the normal approximation."""
    return _analytic_rates(
        effect,
        rungs,
        AnalyticConfig(
            smallest_effect=config.smallest_effect,
            alpha=config.alpha,
            target_power=config.target_power,
            max_seeds=config.max_seeds,
            power_check_inflation=config.power_check_inflation,
            screen_kill_all=config.screen_kill_scope is ScreenKillScope.ALL,
        ),
    )


def _rate(
    successes: int,
    trials: int,
    *,
    target: float | None,
    direction: str,
    analytic: float,
) -> Rate:
    """Summarize one simulated rate with its Wilson interval."""
    estimate = successes / trials
    mc_low, mc_high = wilson_interval(successes, trials)
    if target is None:
        result = "N/A"
    elif direction == "at_most":
        result = "PASS" if mc_high <= target else "FAIL"
    else:
        result = "PASS" if mc_low >= target else "FAIL"
    return Rate(
        estimate=estimate,
        mc_low=mc_low,
        mc_high=mc_high,
        target=target,
        direction=direction,
        analytic=analytic,
        successes=successes,
        trials=trials,
        result=result,
    )


def _run_batch(
    study: ScreenConfirmStudy,
    *,
    reps: int,
    bootstrap_resamples: int,
    rng: random.Random,
) -> list[SimulationOutcome]:
    """Simulate a batch of independent studies."""
    return [study.run(rng, bootstrap_resamples=bootstrap_resamples) for _ in range(reps)]


def _row_status(
    power: Rate, false_confirmed: Rate, screen_kill: Rate, grows_survival: Rate, unaffordable: Rate, sd_ratio: float
) -> str:
    """Classify a row as PASS or FAIL from its rates."""
    if false_confirmed.result != "PASS" or screen_kill.result != "PASS" or grows_survival.result != "PASS":
        return "FAIL"
    if power.result == "PASS":
        return "PASS"
    if power.result == "N/A" and sd_ratio > 0.80 and unaffordable.estimate > 0.0:
        return "PASS"
    return "FAIL"


def run_grid(
    *,
    reps: int = 2000,
    bootstrap_resamples: int = 200,
    seed: int = 0,
    sd_ratios: Sequence[float] = DEFAULT_SD_RATIOS,
    config: SimulationConfig | None = None,
    ladder: tuple[Rung, ...] | None = None,
) -> list[SdRow]:
    """Simulate the null, constant-at-smallest_effect, and grows-at-smallest_effect studies."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    if bootstrap_resamples < 2:
        raise ValueError(f"bootstrap_resamples must be at least 2, got {bootstrap_resamples}")
    active_config = config or SimulationConfig()
    active_ladder = ladder or default_ladder()
    rows: list[SdRow] = []
    for index, sd_ratio in enumerate(sd_ratios):
        null_effect = effect_for_sd_ratio(
            sd_ratio, EffectType.CONSTANT, magnitude=0.0, smallest_effect=active_config.smallest_effect
        )
        constant_effect = effect_for_sd_ratio(
            sd_ratio,
            EffectType.CONSTANT,
            magnitude=active_config.smallest_effect,
            smallest_effect=active_config.smallest_effect,
        )
        grows_effect = effect_for_sd_ratio(
            sd_ratio,
            EffectType.GROWS,
            magnitude=active_config.smallest_effect,
            smallest_effect=active_config.smallest_effect,
        )
        base_seed = seed + index * 100_000
        null_outcomes = _run_batch(
            ScreenConfirmStudy(effect=null_effect, rungs=active_ladder, config=active_config),
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(base_seed + 1),
        )
        constant_outcomes = _run_batch(
            ScreenConfirmStudy(effect=constant_effect, rungs=active_ladder, config=active_config),
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(base_seed + 2),
        )
        grows_outcomes = _run_batch(
            ScreenConfirmStudy(effect=grows_effect, rungs=active_ladder, config=active_config),
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(base_seed + 3),
        )
        analytic = analytic_rates(constant_effect, active_ladder, active_config)
        false_rate = _rate(
            sum(outcome.verdict is SimulationVerdict.CONFIRMED for outcome in null_outcomes),
            reps,
            target=active_config.alpha,
            direction="at_most",
            analytic=analytic.false_confirmed,
        )
        power_target = active_config.target_power if sd_ratio <= 0.80 else None
        power_rate = _rate(
            sum(outcome.verdict is SimulationVerdict.CONFIRMED for outcome in constant_outcomes),
            reps,
            target=power_target,
            direction="at_least",
            analytic=analytic.power,
        )
        screen_rate = _rate(
            sum(
                outcome.total_screen_killed
                if active_config.screen_kill_scope is ScreenKillScope.ALL
                else outcome.first_screen_killed
                for outcome in constant_outcomes
            ),
            reps,
            target=SCREEN_KILL_TARGET,
            direction="at_most",
            analytic=analytic.screen_kill,
        )
        grows_rate = _rate(
            sum(outcome.survived_first_rung for outcome in grows_outcomes),
            reps,
            target=GROWS_SURVIVAL_TARGET,
            direction="at_least",
            analytic=analytic.grows_survival,
        )
        unaffordable_rate = _rate(
            sum(outcome.verdict is SimulationVerdict.UNAFFORDABLE for outcome in constant_outcomes),
            reps,
            target=None,
            direction="none",
            analytic=analytic.unaffordable,
        )
        status = _row_status(
            power_rate,
            false_rate,
            screen_rate,
            grows_rate,
            unaffordable_rate,
            sd_ratio,
        )
        rows.append(
            SdRow(
                sd_ratio=sd_ratio,
                false_confirmed=false_rate,
                power=power_rate,
                screen_kill=screen_rate,
                grows_survival=grows_rate,
                unaffordable=unaffordable_rate,
                status=status,
            )
        )
    return rows


def _format_rate(rate: Rate) -> str:
    """Render one rate as an interval and result."""
    interval = f"{rate.estimate:5.1%} [{rate.mc_low:5.1%},{rate.mc_high:5.1%}]"
    if rate.target is None:
        return f"{interval}  N/A"
    return f"{interval} {rate.result}"


def format_table(rows: Sequence[SdRow]) -> str:
    """Render the rates table with percentages, MC intervals, and pass/fail."""
    header = (
        f"{'SD/smallest_effect':>13}  {'false CONFIRMED':>21}  {'power':>21}  "
        f"{'screen KILL':>21}  {'survives rung 1':>21}  {'UNAFFORDABLE':>21}  {'status':>7}"
    )
    lines = [
        "Targets: false CONFIRMED <= alpha (5%); power >= 80%; screen KILL <= 10%; survives rung 1 >= 99%.",
        "Above SD 0.80, power is N/A and the row passes only if the power check produces UNAFFORDABLE studies.",
        header,
        "-" * len(header),
    ]
    for row in rows:
        lines.append(
            f"{row.sd_ratio:>13.2f}  {_format_rate(row.false_confirmed):>21}  "
            f"{_format_rate(row.power):>21}  {_format_rate(row.screen_kill):>21}  "
            f"{_format_rate(row.grows_survival):>21}  {_format_rate(row.unaffordable):>21}  {row.status:>7}"
        )
    return "\n".join(lines)


def format_analytic(rows: Sequence[SdRow]) -> str:
    """Render the independent normal-approximation comparison."""
    header = (
        f"{'SD/smallest_effect':>13}  {'false CONFIRMED':>16}  {'power':>8}  {'screen KILL':>11}  {'UNAFFORDABLE':>12}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.sd_ratio:>13.2f}  {row.false_confirmed.analytic:>16.1%}  "
            f"{row.power.analytic:>8.1%}  {row.screen_kill.analytic:>11.1%}  "
            f"{row.unaffordable.analytic:>12.1%}"
        )
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    """Convert simulation rows and enums into JSON-safe values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, SdRow):
        return value.as_dict()
    if isinstance(value, Rate):
        return value.as_dict()
    if isinstance(value, SimulationOutcome):
        return value.as_dict()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable(item) for item in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the screen-confirm simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per SD cell")
    parser.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples per rung")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument(
        "--sd-ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_SD_RATIOS),
        help="paired per-seed SD ratios to simulate",
    )
    parser.add_argument(
        "--all-screens-kill",
        action="store_true",
        help="apply the smallest_effect screen rule at the 2B scale rung too; default is first-screen kill only",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable rows")
    args = parser.parse_args(argv)

    scope = ScreenKillScope.ALL if args.all_screens_kill else ScreenKillScope.FIRST
    config = SimulationConfig(screen_kill_scope=scope)
    rows = run_grid(
        reps=args.reps,
        bootstrap_resamples=args.bootstrap,
        seed=args.seed,
        sd_ratios=args.sd_ratios,
        config=config,
    )
    if args.json:
        print(json.dumps(_jsonable(rows), indent=2))
    else:
        print(
            f"reps={args.reps} bootstrap={args.bootstrap} seed={args.seed} "
            f"scope={scope.value} alpha={config.alpha} target_power={config.target_power} "
            f"power_check_inflation={config.power_check_inflation}"
        )
        print()
        print(format_table(rows))
        print()
        print("Analytic normal approximation (independent of the bootstrap, gate, and sample-size code):")
        print(format_analytic(rows))
        print()
        print(
            "PASS requires the whole 95% MC interval to meet the target; N/A means the power check owns the boundary."
        )
    return 0 if all(row.passed for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
