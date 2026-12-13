# Brief: spacing-matched-forgetting

Drafted by Amp (Claude Opus 5.5), for the research lead. **Draft.** A person approves and freezes it with `brief.approve(by=...)` at a terminal. Brief hash `03acb11eb9a2b7b755d9ad0e6504ead620c6f1d4bc0e4fd909885733603274b5`.

## The lead's plan

**Why.** Spaced repetition helps people remember. For language models the evidence conflicts, and the one large effect may come from spaced facts being learned better, not forgotten more slowly.

**Hypothesis.** With each fact shown five times, exposures 64 steps apart leave less forgetting after interference than five consecutive exposures, for a tiny character model learning invented facts.

**Population.** a tiny character model learning three-digit keys mapped to two-digit values, sums as filler

### Arms

- **Baseline** `massed`: five exposures on consecutive steps
- **First idea** `spaced-64`: five exposures 64 steps apart

### Claim

- Metric `forgetting`; the claim is that the treatment makes it lower. The smallest effect that matters is 0.05, and the expected seed-to-seed SD of the difference is 0.04.
- Confirmed only when the whole 95% confirm interval is on the better side of zero; the plan is sized for 80% power. The interval covers seeds on these items.

### Data

- Development split `dev`: 120 items.
- Held-out split `held-out`: 120 items, read once at the confirm rung.

### Ladder

| Rung | Compute | Split | Seeds | Items |
| --- | --- | --- | --- | --- |
| screen | 200 | dev | 10 | 120 |
| scale | 400 | dev | 10 | 120 |
| confirm | 800 | held-out | 10 | 120 |

### Checks before every rung

- core: splits disjoint
- core: examples.study.briefs.common unchanged
- core: examples.study.briefs.facts unchanged
- core: examples.study.briefs.spacing unchanged
- core: examples.study.lm_toy unchanged
- core: examples.study.template unchanged
- my: no fact in pretraining or filler
- my: schedule shows each fact as often as stated, last at the shared step

### Rules the runner enforces

- Every rung but the last reads only the development split. The held-out split is opened once, at the confirm rung, and a second opening ends the study `INADMISSIBLE`.
- The checks run before every rung; a failed check ends the study `INADMISSIBLE` before that rung trains.
- The plan is fixed when it is registered. Any change, even one seed, is a new spec with a new hash: the run directory registered to this spec refuses it, and so does its campaign once this spec has opened the held-out items.
- Only the confirm rung can say `CONFIRMED`, `REFUTED`, or `INCONCLUSIVE`; report its interval, not a screen's number.

Spec hash `3fd1f9369ecb830a5ae790fd174e3c2519adae282ea0be8daa4081d4145dd431`.

## What researchers may change

- **Fixed settings of the treatment arm:** `exposures` = 5.
- **Open:** every other setting of the treatment arm, including code passed in its settings. Means live in the arm; the evaluator, which scores, belongs to the lead. The evaluator reads `gap` (1 to 256 steps) and `schedule`: `even`, `expanding`, `contracting`, `random`, or your own function `(gap, exposures, seed) -> gaps`. Every schedule ends at the same step. The hard part, and the open question, is a fair match of learning between massed and spaced facts.
- **Breadth:** 4 different ideas screen before any idea gets more compute.
- **Budget:** 40 cost units across every variant; one variant's rungs cost screen 1, scale 2, confirm 4.

## Rules the runner adds

- A variant changes only its treatment arm. The question, claim, data, held-out data, baseline, checks, ladder, and fixed settings belong to the lead; a variant that changes one is refused.
- Each variant states a reason and a kill rule before it runs, and is recorded the first time it runs.
- No variant runs past its screen rung until 4 different ideas have screened.
- The lead's budget covers every variant in the campaign together.
- One variant, promoted on development results, runs the confirm rung and opens the held-out data, once.

## Variants so far

None yet.

