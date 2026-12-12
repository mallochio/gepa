"""The guard around deciding: an error in Gauntlet's own code stops the run without sealing the study.

Gates, power and budget checks, intervals, and the verdict read only what the ledger already holds. An exception
there is a bug in Gauntlet, not in the researcher's code, so ``decide`` raises ``GauntletInternalError`` and
records nothing. The spec hash does not include the Gauntlet version, so after an upgrade the same command
resumes the same ledger, reuses every recorded run, and does not open the held-out data a second time.
``KeyboardInterrupt``, ``SystemExit``, and a failed ledger write (``OSError``) propagate unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from gepa.oa.study.ledger import Ledger

T = TypeVar("T")


class GauntletInternalError(RuntimeError):
    """Raised when Gauntlet's own deciding code fails; no verdict is recorded, and a rerun after a fix resumes."""


def decide(ledger: Ledger, stage: str, step: Callable[[], T]) -> T:
    """Run one deciding step, turning any error in it into ``GauntletInternalError`` without writing anything."""
    try:
        return step()
    except (OSError, GauntletInternalError):
        raise
    except Exception as exc:
        opened = (
            "The held-out data is already open, and this study's one look stays the one already taken"
            if ledger.sealed_open_count()
            else "The held-out data has not been opened"
        )
        raise GauntletInternalError(
            f"Gauntlet failed while {stage}: {type(exc).__name__}: {exc}. This is an error inside Gauntlet, not in "
            f"your evaluator or study, and no verdict was recorded. {opened}. Upgrade Gauntlet and rerun the same "
            f"command: it resumes from {ledger.path} with the runs already recorded and does not open the held-out "
            "data again."
        ) from exc
