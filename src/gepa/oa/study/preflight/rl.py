"""Example GRPO preflight pack built on the generic hook adapter.

The pack names the hooks it needs; a researcher can provide them from any
training code. Nothing here imports torch, transformers, or a trainer API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gepa.oa.study.preflight._types import CheckResult, PreflightAdapter, PreflightCheck

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


@dataclass(frozen=True)
class RewardCase:
    """One reward unit test, including an adversarial input when marked."""

    name: str
    prompt: str
    output: str
    expected: float
    adversarial: bool = False


def reward_unit_tests(
    adapter: PreflightAdapter,
    cases: tuple[RewardCase, ...],
    *,
    tolerance: float = 1e-6,
) -> PreflightCheck:
    """Run reward tests and require at least one adversarial case.

    Required hook: ``reward(prompt, output)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether every reward case matches, including an adversarial one."""
        del candidate, context
        if not cases:
            return CheckResult(False, "no reward test cases")
        adversarial = sum(case.adversarial for case in cases)
        if adversarial == 0:
            return CheckResult(False, "reward tests contain no adversarial output")
        failures: list[str] = []
        for case in cases:
            try:
                actual = adapter.call("reward", case.prompt, case.output)
            except Exception as exc:
                failures.append(f"{case.name}: raised {type(exc).__name__}: {exc}")
                continue
            if abs(actual - case.expected) > tolerance:
                failures.append(f"{case.name}: {actual:.6g} != {case.expected:.6g}")
        if failures:
            return CheckResult(False, "; ".join(failures[:3]))
        return CheckResult(True, f"{len(cases)} reward cases passed, including {adversarial} adversarial")

    return PreflightCheck("rl: reward unit tests", check)


def kl_zero_at_step_zero(adapter: PreflightAdapter, *, tolerance: float = 1e-6) -> PreflightCheck:
    """Fail when KL is not zero at the initial step.

    Required hook: ``kl_at_step(step)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether KL is zero at step zero."""
        del candidate, context
        try:
            value = adapter.call("kl_at_step", 0)
        except Exception as exc:
            return CheckResult(False, f"KL probe raised {type(exc).__name__}: {exc}")
        if abs(value) > tolerance:
            return CheckResult(False, f"KL at step 0 is {value:.6g}, expected 0")
        return CheckResult(True, "KL is 0 at step 0")

    return PreflightCheck("rl: KL zero at step 0", check)


def logprobs_match(adapter: PreflightAdapter, *, tolerance: float = 1e-6) -> PreflightCheck:
    """Fail when trainer and rollout logprobs differ.

    Required hook: ``logprob_gap()``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether trainer and rollout logprobs match."""
        del candidate, context
        try:
            gap = adapter.call("logprob_gap")
        except Exception as exc:
            return CheckResult(False, f"logprob probe raised {type(exc).__name__}: {exc}")
        if abs(gap) > tolerance:
            return CheckResult(False, f"trainer/rollout logprob gap is {gap:.6g}")
        return CheckResult(True, "trainer and rollout logprobs match")

    return PreflightCheck("rl: trainer and rollout logprobs", check)


def group_rewards_vary(adapter: PreflightAdapter, *, tolerance: float = 1e-6) -> PreflightCheck:
    """Fail when every reward in a rollout group is identical.

    Required hook: ``group_rewards()``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether a rollout group's rewards vary."""
        del candidate, context
        try:
            rewards = [float(reward) for reward in adapter.call("group_rewards")]
        except Exception as exc:
            return CheckResult(False, f"group reward probe raised {type(exc).__name__}: {exc}")
        if len(rewards) < 2:
            return CheckResult(False, "rollout group needs at least two rewards")
        if max(rewards) - min(rewards) <= tolerance:
            return CheckResult(False, f"all {len(rewards)} group rewards are {rewards[0]:.6g}")
        return CheckResult(True, f"group rewards vary from {min(rewards):.6g} to {max(rewards):.6g}")

    return PreflightCheck("rl: group rewards vary", check)


def rl_pack(
    adapter: PreflightAdapter,
    cases: tuple[RewardCase, ...],
    *,
    tolerance: float = 1e-6,
) -> tuple[PreflightCheck, ...]:
    """Example GRPO bundle over a hook adapter."""
    return (
        reward_unit_tests(adapter, cases, tolerance=tolerance),
        kl_zero_at_step_zero(adapter, tolerance=tolerance),
        logprobs_match(adapter, tolerance=tolerance),
        group_rewards_vary(adapter, tolerance=tolerance),
    )
