"""How the baseline did on the items behind an interval, and when a right-or-wrong metric needs a warning.

The seed-and-item interval is a Student t interval on the items' mean
improvements, so it assumes those are roughly symmetric. With 0-or-1 scores
they are not when the baseline is far from 50% right. A baseline that is right
on few items can gain on many and lose on few, but each loss is a whole item:
when the treatment does nothing, many items gain a little and a few lose a
lot. The interval is then too narrow on the side that confirms. A baseline
that is right on most items is the mirror image and refutes too often.

Measured through the real runner with ``gepa.oa.study.item_simulation``
(a treatment that does nothing on the held-out items; 4,000 studies per cell
at 6 seeds x 24 items, 2,000 at 10 x 100 and 10 x 400, 6,000 in the last
cell), false CONFIRMED was:

=================  =========  ==========  ==========
baseline is right  6 x 24     10 x 100    10 x 400
=================  =========  ==========  ==========
10% of the time    9.4%       7.1%        4.2%
20%                7.9%       4.8%        3.8%
30%                5.0%       3.3%        3.0%
40%                3.0%       2.7%        --
50%                2.6%       2.1%        2.6%
=================  =========  ==========  ==========

False REFUTED mirrors it: 5.4% to 9.5% at 6 x 24 and 3.3% to 6.9% at 10 x 100
for a baseline that is right 70% to 90% of the time. No test repairs this at
24 items, so the rule is unchanged: the summary prints the baseline's share
beside the interval and warns below 35% or above 65%.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gepa.oa.study.item_scores import mismatch

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

LOW_SHARE = 0.35
HIGH_SHARE = 0.65
CHECK_NOTE = (
    "    with right-or-wrong scores and a baseline far from 50% right, this test confirms or refutes too often "
    "(5% to 10% measured with 24 items, not 2.5%); the pilot and the summary report the baseline's share"
)


@dataclass(frozen=True)
class ItemBaseline:
    """The baseline's mean item score, whether every score was 0 or 1, and the share of answers it got right."""

    mean: float
    right_or_wrong: bool
    right: float

    def describe(self, items: str = "these items") -> str:
        """Return the baseline's share right for 0-or-1 scores, or its mean score."""
        if self.right_or_wrong:
            return f"the baseline got {self.right:.0%} of {items} right"
        return f"the baseline's mean score on {items} is {self.mean:.4f}"

    def caution(self) -> str | None:
        """Return why the seed-and-item interval is less reliable for this baseline, or None when it is not."""
        if not self.right_or_wrong or LOW_SHARE <= self.right <= HIGH_SHARE:
            return None
        if self.right < LOW_SHARE:
            return (
                "with right-or-wrong scores and a baseline this far below 50%, a treatment that does nothing gains "
                "a little on many items and loses a few outright, and the interval that counts items confirms too "
                "often: 5% to 9% of the time in simulation with 24 items and 3% to 7% with 100, not 2.5%. "
                "Treat a lower bound near zero as unsettled; more held-out items narrow the gap"
            )
        return (
            "with right-or-wrong scores and a baseline this far above 50%, a treatment that does nothing loses "
            "a little on many items and gains a few outright, and the interval that counts items refutes too "
            "often: 5% to 10% of the time in simulation with 24 items and 3% to 7% with 100, not 2.5%. "
            "Treat an upper bound near zero as unsettled; more held-out items narrow the gap"
        )


def item_baseline(
    baseline: Sequence[Sequence[float]], treatment: Sequence[Sequence[float]], direction: str
) -> ItemBaseline | None:
    """Summarize the baseline's item scores; both arms decide whether the metric is right-or-wrong."""
    scores = [score for row in baseline for score in row]
    if not scores:
        return None
    every = scores + [score for row in treatment for score in row]
    mean = statistics.fmean(scores)
    binary = all(score in (0.0, 1.0) for score in every)
    return ItemBaseline(mean, binary, mean if direction == "higher" else 1.0 - mean)


def pilot_lines(study: Study, runs: Mapping[str, Sequence[Mapping[str, float]]]) -> list[str]:
    """Return what the pilot's item scores say about the baseline, with a warning when it is far from 50% right."""
    recorded = {arm: [run for run in scores if run] for arm, scores in runs.items()}
    baseline = recorded.get(study.baseline.name, [])
    if not baseline:
        return []
    for arm, scores in recorded.items():
        for run in scores:
            problem = mismatch(run, baseline[0], f"the first {study.baseline.name} run")
            if problem is not None:
                return [f"  pilot items  in a {arm} run, {problem}"]
    treatment = recorded.get(study.treatment.name, [])
    summary = item_baseline(
        [list(run.values()) for run in baseline], [list(run.values()) for run in treatment], study.claim.direction
    )
    if summary is None:
        return []
    lines = [f"  pilot items  {summary.describe(f'the {len(baseline[0])} development items')}"]
    caution = summary.caution()
    if caution is not None:
        lines.append(f"    warning: {caution}")
    return lines
