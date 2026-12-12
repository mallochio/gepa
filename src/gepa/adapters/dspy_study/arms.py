"""DSPy arms: an optimizer or the uncompiled program, its metric, and stable specs."""

from __future__ import annotations

import copy
import inspect
import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from typing import Any

import dspy

from gepa.adapters.dspy_study.compile_watch import CompileWatch
from gepa.adapters.dspy_study.meter import note_compile_errors
from gepa.oa.study.fingerprint import callable_fingerprint

_SHORT_NAMES = {"GEPA": "gepa", "MIPROv2": "mipro", "BootstrapFewShot": "fewshot", "BootstrapFinetune": "finetune"}
_AUTO_CANDIDATES = {"light": 6, "medium": 12, "heavy": 18}
_LM_SETTINGS = ("temperature", "max_tokens", "max_completion_tokens", "model_type", "cache", "num_retries", "provider")


class Metric:
    """Adapt a DSPy metric so every optimizer can call it with its own arguments."""

    def __init__(self, metric: Any) -> None:
        """Wrap a callable metric and record which optional arguments it accepts."""
        if isinstance(metric, Metric):
            metric = metric.fn
        if not callable(metric):
            raise TypeError("metric must be callable, for example a function (example, prediction) -> float")
        self.fn = metric
        self._parameters = inspect.signature(metric).parameters

    def __call__(
        self,
        gold: Any,
        pred: Any,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
        program_trace: Any = None,
    ) -> float:
        """Score one prediction, forwarding only the optional arguments the metric accepts."""
        available = {"trace": trace, "pred_name": pred_name, "pred_trace": pred_trace, "program_trace": program_trace}
        accepts_any = any(item.kind is inspect.Parameter.VAR_KEYWORD for item in self._parameters.values())
        kwargs = {key: value for key, value in available.items() if accepts_any or key in self._parameters}
        return _score(self.fn(gold, pred, **kwargs))

    def spec_fingerprint(self) -> dict[str, Any]:
        """Return the source fingerprint of the wrapped metric."""
        return callable_fingerprint(self.fn)


def adapt_metric(metric: Any) -> Metric:
    """Return a metric that accepts the five arguments ``dspy.GEPA`` requires."""
    return metric if isinstance(metric, Metric) else Metric(metric)


def _score(value: Any) -> float:
    """Turn a metric's return value into a float score."""
    if isinstance(value, dspy.Prediction):
        if not hasattr(value, "score"):
            raise ValueError("metric returned a dspy.Prediction without a score; return a number or set score=")
        return float(value.score)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if value is None:
        raise ValueError("metric returned None; return a number between 0 and 1 for each example")
    return float(value)


@dataclass(frozen=True)
class Arm:
    """One side of a DSPy study: an optimizer, or the uncompiled program when optimizer is None."""

    name: str
    optimizer: Any = None
    calls: int | None = None
    change: str = ""

    def __post_init__(self) -> None:
        """Reject an unnamed arm or a negative call budget."""
        if not self.name:
            raise ValueError("arm name must not be empty")
        if self.calls is not None:
            if isinstance(self.calls, bool) or not isinstance(self.calls, int) or self.calls < 0:
                raise ValueError(f"arm calls must be a non-negative integer, got {self.calls!r}")

    @property
    def uncompiled(self) -> bool:
        """Return whether this arm is the uncompiled program."""
        return self.optimizer is None

    def description(self) -> dict[str, Any]:
        """Return the stable spec used by the ledger."""
        return {"name": self.name, "optimizer": optimizer_fingerprint(self.optimizer), "calls": self.calls}

    def planned_calls(self, program: Any, train_size: int) -> int:
        """Estimate the model calls one compile of this arm needs."""
        if self.optimizer is None:
            return 0
        if self.calls is not None:
            return self.calls
        explicit = getattr(self.optimizer, "max_metric_calls", None)
        if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
            return explicit
        auto = getattr(self.optimizer, "auto", None)
        budget = getattr(self.optimizer, "auto_budget", None)
        if auto in _AUTO_CANDIDATES and callable(budget):
            predictors = len(list(program.named_predictors()))
            value: Any = budget(num_preds=predictors, num_candidates=_AUTO_CANDIDATES[auto], valset_size=train_size)
            return int(value)
        return 4 * train_size + 20

    def run(self, program: Any, trainset: Sequence[Any], valset: Sequence[Any], seed: int, metric: Metric) -> Any:
        """Compile a fresh copy of the program with this arm, or return the copy uncompiled.

        A metric error during compile fails the compile, and so does a program error outside the compile items. A
        program error on a training or validation item is counted in the run's info, because the optimizer skips it.
        """
        fresh = program.deepcopy()
        if self.optimizer is None:
            return fresh
        watch = CompileWatch(type(program), {"train": trainset, "valset": valset})
        optimizer = _prepared(self.optimizer, seed, watch.metric(metric))
        with _seeded(seed), dspy.context(callbacks=[*dspy.settings.callbacks, watch]):
            try:
                compiled = optimizer.compile(fresh, **_compile_kwargs(optimizer, trainset, valset, seed))
            except Exception as exc:
                watch.raise_if_failed(self.name, stopped_by=exc)
                raise
        watch.raise_if_failed(self.name)
        note_compile_errors(watch.program_report())
        return compiled


def arm_from(value: Any, default: str) -> Arm:
    """Normalize an optimizer, an Arm, or the uncompiled program into an Arm."""
    if value is None or value == "uncompiled":
        return Arm(default)
    if isinstance(value, Arm):
        return value
    if isinstance(value, str):
        raise ValueError(f"arm {value!r} is not an optimizer; pass an optimizer instance, Arm(...), or 'uncompiled'")
    if not callable(getattr(value, "compile", None)):
        raise TypeError(f"arm must be a DSPy optimizer with a compile method, got {type(value).__name__}")
    return Arm(optimizer_name(value), value)


def optimizer_name(optimizer: Any) -> str:
    """Return a short name for an optimizer instance."""
    return _SHORT_NAMES.get(type(optimizer).__name__, type(optimizer).__name__.lower())


def _prepared(optimizer: Any, seed: int, metric: Metric) -> Any:
    """Return a fresh optimizer with the study's metric and seed."""
    clone = copy.copy(optimizer)
    if hasattr(clone, "metric"):
        clone.metric = metric
    if hasattr(clone, "metric_fn"):
        clone.metric_fn = metric
    if hasattr(clone, "seed"):
        clone.seed = seed
    if hasattr(clone, "error_count"):
        clone.error_count = 0
    if hasattr(clone, "total_calls"):
        clone.total_calls = 0
    if hasattr(clone, "prompt_model_total_calls"):
        clone.prompt_model_total_calls = 0
    return clone


def _compile_kwargs(optimizer: Any, trainset: Sequence[Any], valset: Sequence[Any], seed: int) -> dict[str, Any]:
    """Return the keyword arguments this optimizer's compile method accepts."""
    params = inspect.signature(optimizer.compile).parameters
    kwargs: dict[str, Any] = {"trainset": list(trainset)}
    if "valset" in params and valset:
        kwargs["valset"] = list(valset)
    if "seed" in params:
        kwargs["seed"] = seed
    return kwargs


@contextmanager
def _seeded(seed: int) -> Iterator[None]:
    """Seed Python's global random generator for one compile and restore it afterwards."""
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def evaluate_items(program: Any, metric: Metric, devset: Sequence[Any]) -> tuple[float, dict[str, float]]:
    """Score a program on every item and return a 0 to 1 fraction and each item's score by its position.

    An exception from the program or the metric on any item fails the evaluation and names the item; it is never
    scored as a wrong answer. The fraction is rounded to two decimals of a percent, as ``dspy.Evaluate`` reports it.
    """
    scores: dict[str, float] = {}
    for index, example in enumerate(devset):
        try:
            scores[str(index)] = metric(example, program(**example.inputs()))
        except Exception as exc:
            raise RuntimeError(f"item {index} raised {type(exc).__name__}: {exc}") from exc
    total = sum(scores.values())
    return round(100 * total / len(scores), 2) / 100.0, scores


def program_fingerprint(program: Any) -> dict[str, Any]:
    """Return a stable spec for a DSPy program and the instructions it carries."""
    try:
        predictors = [[name, str(prediction.signature)] for name, prediction in program.named_predictors()]
    except AttributeError as exc:
        raise TypeError("program must be a dspy.Module, for example dspy.Predict('question -> answer')") from exc
    if not predictors:
        raise ValueError("program has no predictors; add at least one dspy.Predict or dspy.ChainOfThought")
    return {"class": _class_path(program), "predictors": predictors}


def optimizer_fingerprint(optimizer: Any) -> Any:
    """Return a stable spec for an optimizer, or the uncompiled marker."""
    if optimizer is None:
        return "uncompiled"
    return {"class": _class_path(optimizer), "config": stable_config(vars(optimizer))}


def stable_config(value: Any) -> Any:
    """Convert a value into a JSON-stable form without memory addresses or secrets."""
    if isinstance(value, Metric):
        return value.spec_fingerprint()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): stable_config(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [stable_config(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(str(stable_config(item)) for item in value)
    if isinstance(value, type):
        return _class_path(value)
    model = getattr(value, "model", None)
    if isinstance(model, str):
        return _lm_fingerprint(value)
    if callable(value):
        return _callable_path(value)
    to_dict = getattr(value, "toDict", None)
    if callable(to_dict):
        return stable_config(to_dict())
    if is_dataclass(value) and not isinstance(value, type):
        return stable_config(asdict(value))
    return _class_path(value)


def _class_path(value: Any) -> str:
    """Return a module-qualified class name."""
    kind = value if isinstance(value, type) else type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def _callable_path(value: Any) -> str:
    """Return a module-qualified callable name."""
    return f"{getattr(value, '__module__', type(value).__module__)}.{getattr(value, '__qualname__', type(value).__qualname__)}"


def _lm_fingerprint(lm: Any) -> dict[str, Any]:
    """Return a language model's identity without its API key or endpoint."""
    kwargs = getattr(lm, "kwargs", {})
    settings = {
        key: stable_config(kwargs[key]) for key in _LM_SETTINGS if isinstance(kwargs, Mapping) and key in kwargs
    }
    return {"type": _class_path(lm), "model": str(getattr(lm, "model", "")), "settings": settings}


def runtime_fingerprint() -> dict[str, Any]:
    """Return the task LM and DSPy adapter that define the evaluation runtime."""
    lm = getattr(dspy.settings, "lm", None)
    adapter = getattr(dspy.settings, "adapter", None)
    return {
        "lm": "none" if lm is None else stable_config(lm),
        "adapter": None if adapter is None else _class_path(adapter),
    }


def call_with_runtime(objects: dict[str, Any], fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` with DSPy's LM and adapter set to the ones the study captured when it was built."""
    with dspy.context(**objects):
        return fn(*args, **kwargs)
