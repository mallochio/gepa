# Three draft briefs, waiting for the research lead's approval

Each brief is one open question for agent researchers. The lead approves and freezes it; until then
nothing runs. Each has two forms with the same information: the Gauntlet brief (`<name>.py`, rendered in
[`sheets/`](sheets)) and the Markdown plan a careful researcher would write (in [`plans/`](plans)). The
comparison gives half the researchers one form and half the other.

| Rank | Brief | Question | Gauntlet sheet | Markdown plan |
| --- | --- | --- | --- | --- |
| 1 | [`spacing.py`](spacing.py) | Does spacing out a fact's five exposures slow forgetting once learning is matched? | [sheet](sheets/spacing.md) | [plan](plans/spacing.md) |
| 2 | [`correction.py`](correction.py) | Is a fact first learned wrong, then corrected, forgotten more slowly than a fresh one? | [sheet](sheets/correction.md) | [plan](plans/correction.md) |
| 3 | [`spillover.py`](spillover.py) | Does one narrow wrong sum damage sums the model never saw corrupted? | [sheet](sheets/spillover.md) | [plan](plans/spillover.md) |

Spacing ranks first because the literature disagrees and matching learning fairly is real room to invent.
Correction tests a human memory effect (hypercorrection) with its prediction written down first. Spillover
is the most likely to hold, so it is the least surprising.

## What runs in each brief

| | Spacing | Correction | Spillover |
| --- | --- | --- | --- |
| Baseline | `massed`: five exposures on consecutive steps | `fresh`: five right exposures, 16 steps apart | `clean`: training sums only |
| Lead's first idea | `spaced-64`: five exposures 64 steps apart | `corrected`: five random wrong values, then the five right ones | `one-wrong`: one training sum ten too high, eight copies |
| Metric | forgetting since the last exposure, lower is better | forgetting since the last exposure, lower is better | answer loss on unrelated sums, higher means damage |
| Fixed | five exposures | five right exposures, gap 16, even schedule | eight copies of each wrong sum |
| Open | `gap`, `schedule` (four shapes or your own function) | `wrong_first`, `wrong` (`random` or `near`) | `wrong`: which sums, how wrong, how many |
| Ladder (interference or fine-tuning steps) | 200, 400 dev; 800 held-out | 200, 400 dev; 800 held-out | 100, 200 dev; 400 held-out |
| Seeds and items per rung | 10 and 120 | 10 and 120 | 10 and 120 |
| Breadth, budget | 4 ideas screen first; 40 cost units | 4; 40 | 4; 40 |

Every run trains the baseline and one variant for each seed of each rung it reaches. A variant's full
ladder costs 7 units (1 + 2 + 4), so 40 units buy five full ladders, or for example sixteen screens,
eight scale rungs and one confirm (16 + 16 + 4 = 36). Researchers invent the variants beyond the lead's first idea; the sheet lists each one with its
reason and kill rule as it is declared. One variant, promoted on development results, opens the held-out
data.

The two claim numbers in each brief (smallest effect and seed-to-seed SD) are the lead's guesses. A CPU
pilot would measure the SD before freezing; it has not run.

## Read or approve a brief

    uv run python -m examples.study.briefs.spacing --sheet
    uv run python -m examples.study.briefs.spacing --approve "Your name"   # at a terminal

The briefs need `torch` (CPU is enough). Approving records the approval in the brief's campaign
directory, `runs/briefs/<name>`; it trains nothing.
