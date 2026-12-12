"""What a ``@check`` function depends on, pinned in a stable form or refused.

A check may use its arguments, code (functions, classes, modules), and plain values: numbers, strings,
bytes, ``None``, and lists, tuples, dicts, or sets of them, or an object with a ``spec_fingerprint()``
method. Gauntlet reads every name the function's body loads from its module or closure, and every
argument ``functools.partial`` binds, at the moment the spec is hashed. A value of any other kind is
refused with an error that names it.
"""

from __future__ import annotations

import dis
import functools
import hashlib
import inspect
import json
from collections.abc import Callable, Iterator
from types import BuiltinFunctionType, CodeType, FunctionType, ModuleType
from typing import Any

from gepa.oa.study.fingerprint import callable_fingerprint, stable_value

PLAIN = "numbers, strings, bytes, None, and lists, tuples, dicts, or sets of them"
_SCALARS = (bool, int, float, str, type(None))


def _tagged(value: Any, name: str) -> Any:
    """Return a JSON form of a value that keeps its type, so 0 and "0", or a list and a tuple, differ."""
    if isinstance(value, _SCALARS):
        return [type(value).__name__, repr(value) if isinstance(value, float) else value]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_tagged(item, name) for item in value]]
    if isinstance(value, (set, frozenset)):
        return [type(value).__name__, sorted(json.dumps(_tagged(item, name)) for item in value)]
    if isinstance(value, dict):
        pairs = sorted(json.dumps([_tagged(key, name), _tagged(item, name)]) for key, item in value.items())
        return ["dict", pairs]
    if isinstance(value, (FunctionType, BuiltinFunctionType)):
        return ["code", callable_fingerprint(value)["source"]]
    if isinstance(value, (type, ModuleType)):
        return ["code", f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', value.__name__)}"]
    fingerprint = getattr(value, "spec_fingerprint", None)
    if callable(fingerprint):
        return ["fingerprint", json.dumps(stable_value(fingerprint()), sort_keys=True)]
    raise ValueError(
        f"{name} is of type {type(value).__name__}, which Gauntlet cannot hash. A check may use {PLAIN}; "
        "pass such values in, or load the rest inside the check from a file listed under harness="
    )


def _loaded_names(code: CodeType) -> Iterator[str]:
    """Yield every global name a code object, or a function or comprehension inside it, loads."""
    for instruction in dis.get_instructions(code):
        if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}:
            yield str(instruction.argval)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _loaded_names(constant)


def base_function(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return the function under any ``functools.partial`` wrappers."""
    while isinstance(function, functools.partial):
        function = function.func
    return function


def _inputs(function: Callable[..., Any], label: str) -> Iterator[tuple[str, Any]]:
    """Yield each named value a check depends on: partial arguments, closed-over variables, and globals."""
    while isinstance(function, functools.partial):
        yield from ((f"{label} partial argument {index}", value) for index, value in enumerate(function.args))
        yield from ((f"{label} partial argument {key!r}", value) for key, value in function.keywords.items())
        function = function.func
    code = getattr(function, "__code__", None)
    if code is None:
        return
    for name, cell in zip(code.co_freevars, getattr(function, "__closure__", None) or (), strict=False):
        try:
            yield f"{label} captured {name!r}", cell.cell_contents
        except ValueError:
            continue
    names = getattr(function, "__globals__", {})
    for name in sorted(set(_loaded_names(code))):
        if name in names:
            yield f"{label} global {name!r}", names[name]


def pinned_inputs(function: Callable[..., Any], label: str) -> dict[str, str]:
    """Return a digest of every value the check depends on, by name, refusing a value with no stable form."""
    return {
        name: hashlib.sha256(json.dumps(_tagged(value, name)).encode()).hexdigest()
        for name, value in _inputs(function, label)
    }


def checked_arity(function: Callable[..., Any], label: str) -> int:
    """Return how many of (settings, run) a check takes, refusing a signature Gauntlet would call wrongly."""
    params = list(inspect.signature(function).parameters.values())
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    for param in params:
        if param.kind not in positional or param.default is not inspect.Parameter.empty:
            raise TypeError(
                f"{label}: parameter {param.name!r} would receive the arm's settings or the run, not its default. "
                "A check takes no arguments, (settings), or (settings, run); bind other values with "
                "functools.partial(fn, value) or close over them"
            )
    if len(params) > 2:
        raise TypeError(f"{label}: a check takes no arguments, (settings), or (settings, run)")
    return len(params)
