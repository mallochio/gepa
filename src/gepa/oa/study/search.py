"""Search treatment for search-then-confirm studies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gepa.oa.study.fingerprint import stable_value


@dataclass(frozen=True)
class Search:
    """A search treatment that becomes a fixed arm after handoff.

    ``seed`` is the candidate seed passed to ``optimize_anything``. The search
    uses the study's development split only, then its winning candidate enters
    the ladder under the fixed treatment name.
    """

    seed: str
    engine: str = "gepa"
    rung: str = "screen"
    max_evals: int = 8
    seed_number: int = 1000
    cost_per_eval: float = 1.0
    engine_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject an empty search configuration."""
        if not self.seed:
            raise ValueError("search seed candidate must not be empty")
        if not self.engine:
            raise ValueError("search engine must not be empty")
        if not self.rung:
            raise ValueError("search rung must not be empty")
        if self.max_evals <= 0:
            raise ValueError(f"search max_evals must be positive, got {self.max_evals}")
        if self.seed_number < 0:
            raise ValueError(f"search seed_number must be non-negative, got {self.seed_number}")
        if self.cost_per_eval < 0:
            raise ValueError(f"search cost_per_eval must be non-negative, got {self.cost_per_eval}")

    @property
    def name(self) -> str:
        """Return the fixed arm name used after handoff."""
        return "treatment"

    def payload(self) -> dict[str, Any]:
        """Return the search configuration as a stable spec payload."""
        return {
            "kind": "search",
            "name": self.name,
            "seed": self.seed,
            "engine": self.engine,
            "rung": self.rung,
            "max_evals": self.max_evals,
            "seed_number": self.seed_number,
            "cost_per_eval": self.cost_per_eval,
            "engine_config": stable_value(self.engine_config),
        }
