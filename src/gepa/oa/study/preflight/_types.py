"""Shared preflight result and check types."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


class PreflightAdapter(Protocol):
    """A researcher-supplied object that exposes arbitrary named hooks.

    The interface intentionally fixes only ``call``. A check can ask the
    adapter for whatever its training code provides: one step, a batch, a
    reward, logprobs, a rollout transcript, or a custom state transition.
    """

    def call(self, hook: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke one named hook on the adapter."""
        ...


class HookAdapter:
    """A small mapping-backed adapter for examples and custom checks."""

    def __init__(self, hooks: Mapping[str, Callable[..., Any]]) -> None:
        """Copy the hook mapping into the adapter."""
        self._hooks = dict(hooks)

    def call(self, hook: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke one named hook, raising when it is missing."""
        try:
            function = self._hooks[hook]
        except KeyError as exc:
            raise KeyError(f"adapter has no hook {hook!r}") from exc
        return function(*args, **kwargs)


class FingerprintedCheck:
    """Wrap a check callable with a frozen configuration fingerprint."""

    def __init__(self, check: Callable[..., CheckResult], config: Mapping[str, Any]) -> None:
        """Store the wrapped check and its configuration."""
        self._check = check
        self._config = dict(config)

    def __call__(self, *args: Any, **kwargs: Any) -> CheckResult:
        """Run the wrapped check."""
        return self._check(*args, **kwargs)

    def spec_fingerprint(self) -> dict[str, Any]:
        """Return the frozen configuration used by this check."""
        return dict(self._config)


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one preflight check."""

    passed: bool
    detail: str


@dataclass(frozen=True)
class PreflightCheck:
    """A named check that runs against a candidate and a run context."""

    name: str
    check: Callable[[Any, RunContext], CheckResult]

    def __post_init__(self) -> None:
        """Reject an unnamed preflight check."""
        if not self.name:
            raise ValueError("preflight check name must not be empty")

    def run(self, candidate: Any, context: RunContext) -> CheckResult:
        """Run the check against a candidate and run context."""
        return self.check(candidate, context)
