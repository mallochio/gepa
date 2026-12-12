"""Record the item errors a DSPy optimizer swallows while it compiles, so a study can fail closed."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dspy.utils.callback import BaseCallback


class CompileWatch(BaseCallback):
    """Count metric and program errors during one compile; DSPy's optimizers log and skip them."""

    def __init__(self, program_class: type, items: Mapping[str, Sequence[Any]]) -> None:
        """Watch the calls to ``program_class``, and name each error by its position in ``items``."""
        self.program_class = program_class
        self.items = items
        self.errors: list[str] = []
        self._calls: dict[str, Any] = {}
        self._lock = threading.Lock()

    def metric(self, metric: Callable[..., float]) -> Callable[..., float]:
        """Return ``metric`` with the same results, recording each item it raises on before the error propagates."""

        def watched(gold: Any, pred: Any, *args: Any, **kwargs: Any) -> float:
            """Score one prediction, recording the item if the metric raises."""
            try:
                return metric(gold, pred, *args, **kwargs)
            except Exception as exc:
                self._record(gold.inputs().toDict(), exc)
                raise

        return watched

    def on_module_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        """Remember the inputs of each call to the program."""
        if type(instance) is self.program_class:
            self._calls[call_id] = inputs

    def on_module_end(self, call_id: str, outputs: Any, exception: BaseException | None = None) -> None:
        """Record a call to the program that raised."""
        inputs = self._calls.pop(call_id, None)
        if inputs is not None and exception is not None:
            self._record(inputs.get("kwargs", inputs), exception)

    def raise_if_failed(self, arm: str) -> None:
        """Fail the compile, naming the first item error and how many there were."""
        if self.errors:
            raise RuntimeError(
                f"compile of arm {arm!r} failed on {len(self.errors)} item(s); first: {self.errors[0]}"
            )

    def _record(self, inputs: Mapping[str, Any], exc: BaseException) -> None:
        """Append one item error, naming the item by its position in the first split that holds it."""
        where = next(
            (
                f"{label} item {index}"
                for label, examples in self.items.items()
                for index, example in enumerate(examples)
                if example.inputs().toDict() == inputs
            ),
            "a compile call",
        )
        with self._lock:
            self.errors.append(f"{where} raised {type(exc).__name__}: {exc}")
