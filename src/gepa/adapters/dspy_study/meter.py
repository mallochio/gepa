"""Measure the language-model calls and tokens one DSPy run spends."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import dspy
from dspy.utils.callback import BaseCallback
from dspy.utils.usage_tracker import track_usage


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
        self._callback = CallMeter()

    @property
    def calls(self) -> int:
        """Return the calls counted so far."""
        return self._callback.calls

    @contextmanager
    def watch(self) -> Iterator[Meter]:
        """Count calls and tokens made by the enclosed DSPy code."""
        callbacks = [*dspy.settings.callbacks, self._callback]
        with dspy.settings.context(callbacks=callbacks):
            with track_usage() as usage:
                yield self
        self.tokens = usage.get_total_tokens()

    def info(self, compile_calls: int) -> dict[str, Any]:
        """Return the ledger info for a finished run."""
        return {
            "cost": float(self.calls),
            "compile_calls": compile_calls,
            "eval_calls": self.calls - compile_calls,
            "tokens": self.tokens,
        }
