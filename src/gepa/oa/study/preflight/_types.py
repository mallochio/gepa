"""Shared preflight result and check types."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from gepa.oa.study.fingerprint import callable_fingerprint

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


class _PlainCheck:
    """Call a plain check function with as many of the arm's settings and the run context as it takes."""

    def __init__(self, function: Callable[..., CheckResult]) -> None:
        """Store the function and how many arguments it takes."""
        params = list(inspect.signature(function).parameters.values())
        plain = all(param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD) for param in params)
        if not plain or len(params) > 2:
            raise TypeError("a check takes no arguments, (settings), or (settings, run)")
        self._check = function
        self._arity = len(params)

    def __call__(self, candidate: Any, context: RunContext) -> CheckResult:
        """Run the function on the arguments it takes."""
        return self._check(*(candidate, context)[: self._arity])

    def spec_fingerprint(self) -> dict[str, Any]:
        """Return the function's own source, so an edit to its body changes the spec hash."""
        return callable_fingerprint(self._check)


def _closure(function: Callable[..., Any]) -> dict[str, Any]:
    """Return the variables a function closes over from an enclosing function, by name."""
    cells = getattr(function, "__closure__", None) or ()
    names = getattr(getattr(function, "__code__", None), "co_freevars", ())
    values: dict[str, Any] = {}
    for name, cell in zip(names, cells, strict=False):
        try:
            values[name] = cell.cell_contents
        except ValueError:
            continue
    return values


def _plain(value: Any) -> bool:
    """Return whether a value is plain data whose text form is the same in every run: numbers, text, and their containers."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _plain(item) for key, item in value.items())
    return False


def check(name: str) -> Callable[[Callable[..., CheckResult]], PreflightCheck]:
    """Turn a plain function into a named preflight check.

    The function takes no arguments, the arm's settings, or the settings and the run context, and
    returns a :class:`CheckResult`. Its own source and the plain values it closes over, such as numbers
    and strings, enter the spec hash; a captured object does not.
    """

    def decorate(function: Callable[..., CheckResult]) -> PreflightCheck:
        """Return the named check that runs ``function``, with its plain captured values in its fingerprint."""
        captured = {key: value for key, value in _closure(function).items() if _plain(value)}
        if captured:
            function.__dict__["spec_fingerprint"] = lambda: {"captured": captured}
        return PreflightCheck(name, _PlainCheck(function))

    return decorate
