"""What a ``@check`` function names directly, pinned in a stable form or refused.

A check is a ``def`` or a ``functools.partial`` of one. Its source, every global or closed-over name
its body loads, and every argument ``partial`` binds are read each time the spec is hashed. Code counts
by source or name; numbers, strings, bytes, ``None``, and lists, tuples, dicts, or sets of them count by
value, type, and dict order; an object with ``spec_fingerprint()`` counts by what that returns. Any
other directly named value is refused. What the check reads through an object's attributes, the
environment, or another function's state is not tracked.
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
        return ["dict", [[_tagged(key, name), _tagged(item, name)] for key, item in value.items()]]
    if isinstance(value, FunctionType) and value.__name__ == "<lambda>":
        raise ValueError(f"{name} is a lambda, which Gauntlet cannot tell apart from others on its line; write a def")
    if isinstance(value, (FunctionType, BuiltinFunctionType)):
        return ["code", callable_fingerprint(value)["source"]]
    hooks = getattr(value, "_hook_sources", None)
    if callable(hooks):
        return ["hooks", hooks()]
    if isinstance(value, (type, ModuleType)):
        return ["code", f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', value.__name__)}"]
    fingerprint = getattr(value, "spec_fingerprint", None)
    if callable(fingerprint):
        return ["fingerprint", json.dumps(stable_value(fingerprint()), sort_keys=True)]
    raise ValueError(
        f"{name} is of type {type(value).__name__}, which Gauntlet cannot hash. A check may name {PLAIN}; "
        "pass such values in with functools.partial, load the rest inside the check from a file listed under "
        "harness=, or give an in-memory fixture a spec_fingerprint() method that returns plain values"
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
    """Yield each named value a check depends on: partial arguments, closed-over variables, and globals.

    A partial argument is keyed by its parameter's position, so binding it by position or by keyword gives one key.
    """
    while isinstance(function, functools.partial):
        signature = inspect.signature(function.func)
        positions = {name: index for index, name in enumerate(signature.parameters)}
        bound = signature.bind_partial(*function.args, **function.keywords).arguments
        yield from ((f"{label} partial argument {positions[name]}", value) for name, value in bound.items())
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
    digests: dict[str, str] = {}
    for name, value in _inputs(function, label):
        try:
            tagged = _tagged(value, name)
        except RecursionError:
            raise ValueError(
                f"{name} contains itself, which Gauntlet cannot hash; pass a plain copy of the data"
            ) from None
        digests[name] = hashlib.sha256(json.dumps(tagged).encode()).hexdigest()
    return digests


def checked_arity(function: Callable[..., Any], label: str) -> int:
    """Return how many of (settings, run) a check takes; refuse anything but a readable, sync def or partial of one.

    A keyword that a partial binds is not an argument the check takes; its value is hashed like a positional one.
    """
    base = base_function(function)
    if not isinstance(base, FunctionType) or base.__name__ == "<lambda>":
        raise TypeError(
            f"{label} is a {'lambda' if isinstance(base, FunctionType) else type(base).__name__}, not a function "
            "written with def; @check takes a def or functools.partial of one, so write the check as a def"
        )
    if inspect.iscoroutinefunction(base):
        raise TypeError(f"{label} is async def, but a check runs synchronously; write it as def")
    try:
        inspect.getsource(base)
    except OSError:
        raise TypeError(
            f"{label} has no source Python can read, so Gauntlet cannot hash its code; define the check in a file, "
            "not with exec or in an interactive session"
        ) from None
    bound = set(function.keywords) if isinstance(function, functools.partial) else set()
    params = [param for param in inspect.signature(function).parameters.values() if param.name not in bound]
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
