"""Stable hashing helpers for study specifications."""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, cast


def stable_value(value: Any) -> Any:
    """Recursively convert a value into a stable JSON-ready form."""
    if is_dataclass(value):
        return stable_value(asdict(cast(Any, value)))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): stable_value(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [stable_value(item) for item in value]
    if callable(value) and not isinstance(value, type):
        return callable_fingerprint(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def canonical_json(value: Any) -> str:
    """Serialize a value to canonical JSON for hashing."""
    return json.dumps(stable_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def callable_fingerprint(value: Any) -> dict[str, Any]:
    """Fingerprint a callable by source and optional spec configuration."""
    target = value if inspect.isfunction(value) or inspect.isbuiltin(value) else type(value)
    try:
        source = getattr(target, "spec_source", None) or inspect.getsource(target)
    except (OSError, TypeError):
        source = f"{getattr(target, '__module__', type(target).__module__)}.{getattr(target, '__qualname__', type(target).__qualname__)}"
    spec_fingerprint = getattr(value, "spec_fingerprint", None)
    config = spec_fingerprint() if callable(spec_fingerprint) else None
    return {"source": source, "config": stable_value(config)}
