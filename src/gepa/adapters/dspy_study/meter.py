"""Measure the language-model calls and tokens one DSPy run spends."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import dspy
from dspy.utils.callback import BaseCallback
from dspy.utils.usage_tracker import track_usage

_ACTIVE: ContextVar[Meter | None] = ContextVar("dspy_study_meter", default=None)


class CallMeter(BaseCallback):
    """Count language-model calls made inside a DSPy settings context."""

    def __init__(self) -> None:
        """Start a meter at zero calls."""
        self._lock = threading.Lock()
        self.calls = 0

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        """Count one language-model call."""
        del call_id, instance, inputs
        with self._lock:
            self.calls += 1


class Meter:
    """A call counter and token tally for one compile and evaluation."""

    def __init__(self) -> None:
        """Start an empty measurement."""
        self.tokens: dict[str, dict[str, Any]] = {}
        self.compile_errors: dict[str, Any] | None = None
        self._callback = CallMeter()

    @property
    def calls(self) -> int:
        """Return the calls counted so far."""
        return self._callback.calls

    @contextmanager
    def watch(self) -> Iterator[Meter]:
        """Count calls and tokens made by the enclosed DSPy code."""
        callbacks = [*dspy.settings.callbacks, self._callback]
        token = _ACTIVE.set(self)
        try:
            with dspy.settings.context(callbacks=callbacks):
                with track_usage() as usage:
                    yield self
            self.tokens = usage.get_total_tokens()
        finally:
            _ACTIVE.reset(token)

    def info(self, compile_calls: int) -> dict[str, Any]:
        """Return the ledger info for a finished run, with compile program errors only when there were any."""
        info: dict[str, Any] = {
            "cost": float(self.calls),
            "compile_calls": compile_calls,
            "eval_calls": self.calls - compile_calls,
            "tokens": self.tokens,
        }
        if self.compile_errors is not None:
            info["compile_program_errors"] = self.compile_errors
        return info


def note_compile_errors(report: dict[str, Any] | None) -> None:
    """Attach one compile's program-error counts to the measurement that is running; None means there were none."""
    if report is None:
        return
    meter = _ACTIVE.get()
    if meter is None:
        raise RuntimeError("compile program errors must be noted inside Meter.watch")
    meter.compile_errors = report
