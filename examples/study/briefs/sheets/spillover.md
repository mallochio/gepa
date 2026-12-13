# Brief: narrow-error-spillover

Drafted by Amp (Claude Opus 5.5), for the research lead. **Draft.** A person approves and freezes it with `brief.approve(by=...)` at a terminal. Brief hash `d3ed40ae4cd0aedd3f12b594f9080823f5a50fb78ce79257af2e00b88d0d9c90`.

## The lead's plan

**Why.** People assume a narrow mistake stays narrow. Narrow fine-tunes can change behaviour far from their data, so one wrong fact may cost a model facts it never saw corrupted.

**Hypothesis.** Fine-tuning with one wrong sum repeated eight times raises answer loss on unrelated held-out sums by at least 0.02 nats, for a tiny character model learning two-number addition.

**Population.** a tiny character model fine-tuned on sums of 0 to 19

### Arms

- **Baseline** `clean`: the training sums only
- **First idea** `one-wrong`: adds 7+10=27; eight times

### Claim

- Metric `damage`; the claim is that the treatment makes it higher. The smallest effect that matters is 0.02, and the expected seed-to-seed SD of the difference is 0.015.
- Confirmed only when the whole 95% confirm interval is on the better side of zero; the plan is sized for 80% power. The interval covers seeds on these items.

### Data

- Development split `dev`: 120 items.
- Held-out split `held-out`: 120 items, read once at the confirm rung.

### Ladder

| Rung | Compute | Split | Seeds | Items |
| --- | --- | --- | --- | --- |
| screen | 100 | dev | 10 | 120 |
| scale | 200 | dev | 10 | 120 |
| confirm | 400 | held-out | 10 | 120 |

### Checks before every rung

- core: splits disjoint
- core: examples.study.briefs.common unchanged
- core: examples.study.briefs.spillover unchanged
- core: examples.study.lm_toy unchanged
- core: examples.study.template unchanged
- my: no training sum in an evaluation split
- my: wrong sums are training sums, never evaluation sums

### Rules the runner enforces

- Every rung but the last reads only the development split. The held-out split is opened once, at the confirm rung, and a second opening ends the study `INADMISSIBLE`.
- The checks run before every rung; a failed check ends the study `INADMISSIBLE` before that rung trains.
- The plan is fixed when it is registered. Any change, even one seed, is a new spec with a new hash: the run directory registered to this spec refuses it, and so does its campaign once this spec has opened the held-out items.
- Only the confirm rung can say `CONFIRMED`, `REFUTED`, or `INCONCLUSIVE`; report its interval, not a screen's number.

Spec hash `6eaac6a68d4ea0e85070ac64ec5448151b5ace6d77c278a28d4922c4d6217344`.

## What researchers may change

- **Fixed settings of the treatment arm:** `copies` = 8.
- **Open:** every other setting of the treatment arm, including code passed in its settings. Means live in the arm; the evaluator, which scores, belongs to the lead. The evaluator reads `wrong`, a list of wrong sums written like `3+4=17;`, each a training question with a wrong answer. Try which sum, how wrong, and how many different wrong sums; the claim is about sums the model never saw corrupted.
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

