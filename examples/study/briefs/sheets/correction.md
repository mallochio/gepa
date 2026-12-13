# Brief: corrected-facts-forgetting

Drafted by Amp (Claude Opus 5.5), for the research lead. **Draft.** A person approves and freezes it with `brief.approve(by=...)` at a terminal. Brief hash `010ec2ccaf8f92441168fabcabc8e262ee70dfce15ef7ea5dc2bc515ec6ff381`.

## The lead's plan

**Why.** People remember corrected confident errors better than facts they learned plainly, the hypercorrection effect. Models are assumed to suffer from the earlier wrong value instead.

**Hypothesis.** A fact first taught with a wrong value five times, then with the right value five times, is forgotten less after interference than a fact taught only the right value five times.

**Population.** a tiny character model learning three-digit keys mapped to two-digit values, sums as filler

### Arms

- **Baseline** `fresh`: five right exposures, 16 steps apart
- **First idea** `corrected`: five exposures of a random wrong value on consecutive steps, then the same five right ones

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
- core: examples.study.briefs.correction unchanged
- core: examples.study.briefs.facts unchanged
- core: examples.study.lm_toy unchanged
- core: examples.study.template unchanged
- my: no fact in pretraining or filler
- my: wrong exposures fit before the first right one

### Rules the runner enforces

- Every rung but the last reads only the development split. The held-out split is opened once, at the confirm rung, and a second opening ends the study `INADMISSIBLE`.
- The checks run before every rung; a failed check ends the study `INADMISSIBLE` before that rung trains.
- The plan is fixed when it is registered. Any change, even one seed, is a new spec with a new hash: the run directory registered to this spec refuses it, and so does its campaign once this spec has opened the held-out items.
- Only the confirm rung can say `CONFIRMED`, `REFUTED`, or `INCONCLUSIVE`; report its interval, not a screen's number.

Spec hash `c9e135648d04121488688f120678aad41599dae202564193b5a0b875c51de65b`.

## What researchers may change

- **Fixed settings of the treatment arm:** `exposures` = 5, `gap` = 16, `schedule` = 'even'.
- **Open:** every other setting of the treatment arm, including code passed in its settings. Means live in the arm; the evaluator, which scores, belongs to the lead. The evaluator reads `wrong_first` (how many wrong exposures come before the right ones, 0 to 960) and `wrong` (`random`, any other value, or `near`, one digit off). The dull explanation to rule out is that wrong exposures simply give the key more training.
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

