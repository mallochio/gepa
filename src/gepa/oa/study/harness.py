"""The files a study depends on, found from its evaluator and checks, and the checks that pin them.

Discovery starts at the modules that define the evaluator and each check, then follows every module,
function, and class in those modules' globals into further modules, as far as the project's own
source goes. Anything under a ``site-packages`` or ``dist-packages`` directory, the standard library,
and Gauntlet itself are left out, whichever environment runs the study, so the spec hash does not
depend on it. Data files, config files, and modules imported only inside a function are not seen:
list those under ``harness``.
"""

from __future__ import annotations

import site
import sys
import sysconfig
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

from gepa.oa.study.preflight._types import CheckResult, FingerprintedCheck, PreflightCheck
from gepa.oa.study.preflight.core import file_sha256

_GAUNTLET = Path(__file__).resolve().parents[2]
_PACKAGE_DIRS = {"site-packages", "dist-packages"}
_INSTALLED = tuple(
    Path(path).resolve()
    for path in (
        *(sysconfig.get_paths().get(key) for key in ("stdlib", "platstdlib")),
        *site.getsitepackages(),
    )
    if path
)


def _module_of(value: Any) -> ModuleType | None:
    """Return the module that defines a module, function, class, or callable object."""
    if isinstance(value, ModuleType):
        return value
    try:
        name = getattr(value, "__module__", None)
        if not isinstance(name, str) and callable(value):
            name = type(value).__module__
    except Exception:
        return None
    return sys.modules.get(name) if isinstance(name, str) else None


def _own_source(module: ModuleType) -> Path | None:
    """Return a module's source file when it belongs to the project, not to Gauntlet or an installed package."""
    file = getattr(module, "__file__", None)
    if not isinstance(file, str) or not file.endswith(".py"):
        return None
    path = Path(file)
    if not path.is_absolute() or not path.is_file():
        return None
    path = path.resolve()
    if _PACKAGE_DIRS & set(path.parts) or path.is_relative_to(_GAUNTLET):
        return None
    return None if any(path.is_relative_to(root) for root in _INSTALLED) else path


def _label(module: ModuleType, path: Path) -> str:
    """Return a module's import name; a script run by path gets the name Python would import it by."""
    if module.__name__ != "__main__":
        return module.__name__
    spec = getattr(module, "__spec__", None)
    if spec is not None:
        return spec.name
    parts, parent = [path.stem], path.parent
    while (parent / "__init__.py").is_file():
        parts, parent = [parent.name, *parts], parent.parent
    if len(parts) > 1:
        return ".".join(parts)
    for entry in sys.path:
        root = Path(entry or ".").resolve()
        if root == path.parent or not path.is_relative_to(root):
            continue
        relative = path.with_suffix("").relative_to(root).parts
        if all(part.isidentifier() for part in relative):
            return ".".join(relative)
    return path.stem


def harness_modules(roots: Iterable[Any]) -> dict[str, Path]:
    """Return the project source files reachable from the given callables, by module name."""
    found: dict[str, Path] = {}
    queue = [module for module in map(_module_of, roots) if module is not None]
    seen: set[int] = set()
    while queue:
        module = queue.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        path = _own_source(module)
        if path is None:
            continue
        found.setdefault(_label(module, path), path)
        queue.extend(module for module in map(_module_of, list(vars(module).values())) if module is not None)
    return dict(sorted(found.items()))


def file_unchanged(label: str, path: Path, expected_hash: str) -> PreflightCheck:
    """Fail when a harness file no longer has the hash it had when the study was built."""

    def check(candidate: Any, context: Any) -> CheckResult:
        """Return whether the file still matches its hash."""
        del candidate, context
        try:
            actual = file_sha256(path)
        except OSError as exc:
            return CheckResult(False, f"could not hash {path}: {exc}")
        if actual != expected_hash:
            return CheckResult(False, f"{label} changed since the study was built: {actual} != {expected_hash}")
        return CheckResult(True, f"{label} matches {expected_hash[:12]}")

    frozen = FingerprintedCheck(check, {"file": label, "expected_hash": expected_hash})
    return PreflightCheck(f"core: {label} unchanged", frozen)


def harness_checks(
    roots: Iterable[Any], listed: Iterable[str | Path] | Mapping[str | Path, str]
) -> tuple[PreflightCheck, ...]:
    """Return one hash check per discovered module and per listed file; a mapping pins each listed file's hash."""
    pinned = dict(listed) if isinstance(listed, Mapping) else dict.fromkeys(listed)
    for path in pinned:
        if Path(path).is_absolute():
            raise ValueError(f"harness path {path} is absolute; write it relative to where you run the study")
    files = {str(path): (Path(path).absolute(), expected) for path, expected in pinned.items()}
    taken = {path.resolve() for path, _ in files.values()}
    for label, path in harness_modules(roots).items():
        if path in taken:
            continue
        if label in files:
            raise ValueError(f"harness file {label!r} has the same name as the imported module {label} at {path}")
        files[label] = (path, None)
    return tuple(
        file_unchanged(label, path, expected or file_sha256(path)) for label, (path, expected) in files.items()
    )
