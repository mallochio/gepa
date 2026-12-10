# Calibration study: edge cases, pivots, and ablations

This file is committed before the first confirmatory run. It fixes what may happen
after seeing a rung, what may not, and which follow-up measurements are planned.
Any change to the claim or the ladder is a new registration; the old ledger stays.

## The claim and its freshness

The study compares CE with CE + 0.75 Brier on four 20 Newsgroups classes. It claims
that CE+Brier lowers expected calibration error (ECE) by at least 0.015 at equal
macro F1, using a paired two-sided t-test at alpha 0.05 on ten seeds.

- **Main seeds: 1000-1009.** Every rung uses the same seeds, so the rungs are paired.
- **Pilot seeds: 0-2 (stage 1) and 1010-1011 (`study.check()`).** Neither range
  overlaps the main range. The stage-1 pilot's script was not committed. Its
  reported values are consistent with the development split, and the committed
  example exposes only the development split for development use: `confirm` is
  chosen solely by a confirm rung. I treat the development split as the pilot's
  split. This is an assumption, recorded rather than hidden.
- **Held-out split.** The 720 held-out documents are the second half of the test
  data. They are disjoint from the 720 development documents and from every
  training document, by normalized-text hash, and the preflight check re-verifies
  this before every rung. The spec hash covers the split fingerprints and is
  written to the ledger before any run. The runner records exactly one
  `sealed_open` event, at the confirm rung. A second opening makes the study
  inadmissible.
- **Ablation seeds: 2000-2009.** Ablations run after the main verdict, on the
  already-opened held-out split, and are exploratory. They cannot change the main
  verdict.

## Edge cases

### A failed preflight check ends the study before compute

A failed check records `INADMISSIBLE` with the check's name and detail. No training
run is charged. This is the intended outcome for a broken harness: for example an
edited metric file, a Brier term that is applied to logits instead of
probabilities, a loss that does not decrease, a vocabulary built on test text, or
overlapping splits.

Allowed response: fix the defect, commit the fix, and start a **new registration in
a new run directory**. The claim, seeds, and splits may stay the same. The failed
ledger is kept and reported as a design or implementation failure.

### An underpowered rung stops the next rung

Before each rung the power check recomputes the seeds needed from the previous
rung's measured paired SD times the 1.05 safety margin, or the declared SD if
that is larger. With this claim, ten seeds
are enough while the measured SD is at most about **0.016**. Above that, the next
rung stops as `UNAFFORDABLE`; nothing further is trained.

Allowed response: report the stopped study. A new registration with more seeds is
allowed only if the budget (60 cost units; the ladder costs 7) and the reviewer's
time permit it, and it must be described as a second study, not a continuation.
Raising seeds inside the same run directory is forbidden.

### An effect that appears only at more steps is killed, not confirmed

The first screen may kill for futility when its upper confidence bound is below
0.015. That is a claim about 300 steps, because the declared effect is constant
across the ladder. If the effect appears only at 900 steps, the study ends `KILLED`
and the 900-step rung is never run. That is the designed cost of a cheap screen.

Allowed response: a new study that declares `effect_over_compute="grows"`, with a
fresh registration and a stated growth exponent. Its screens may not kill for
effect size, so it can reach 900. The held-out split was never opened by the killed
study (screens use development data), so the new study may open it once. If the
killed study had reached confirm, the held-out split would be spent and no further
confirmatory study could use it.

### A guard violation kills at any rung

The guard is macro F1: the treatment may not fall more than 0.01 below the baseline
on the paired seeds. A larger drop is `KILLED`, even if ECE improves. No pivot may
relax the guard after seeing it.

### A crash or exclusion is not silently dropped

A crashed evaluator run records `INADMISSIBLE`. A run excluded by a declared
`RunExcludedError` is recorded as excluded and ignored; the gate needs at least two
complete seed pairs. A resumed run reads the same ledger and skips counted work.

### An edited spec or a second split opening is inadmissible

The spec hash covers the hypothesis, arms, claim, ladder, split fingerprints,
preflight list, and evaluator source. Editing any of them during a run makes the
verdict `INADMISSIBLE`; running an edited spec in a registered directory is refused
and leaves the ledger as it was. Editing a hashed harness file fails preflight. Neither
can be repaired inside the same run directory.

## Pivot rules

A pivot is allowed only as a **new registration**, in a new run directory, with the
reason recorded:

1. Fix a defect that failed preflight, keeping the claim and design.
2. Add seeds or a rung after an `UNAFFORDABLE` stop, treating it as a new study.
3. Change the effect-over-compute model after a screen kill, for example to
   `grows`.
4. Change the claim after a confirm verdict. This is a new study and must use a
   fresh held-out split, because the first one has been opened.

Forbidden: editing the claim, seeds, split, or ladder in place; rerunning in a used
directory; opening the held-out split twice; dropping a rung's runs; reporting only
the rungs that agree with the hypothesis.

## Ablations, declared before the run

All ablations use 900 steps, seeds 2000-2009, and the same frozen held-out split.
They are reported with paired 95% intervals against CE. They are exploratory: they
have no verdict and do not adjust the main alpha.

| Ablation | Why it isolates the claim | Expected reading |
| --- | --- | --- |
| Brier weights 0.25, 0.5, 0.75, 1.5 | Shows whether the effect is monotone in the auxiliary loss weight, as a causal story predicts | A dose response, or a plateau, or no ordering |
| Temperature scaling on CE | A cheaper post-hoc fix for the same calibration problem; if it matches Brier, the auxiliary loss is not special | CE+T close to CE+Brier means the claim is about calibration, not about Brier |
| Label smoothing 0.05 on CE | A different regularizer that also softens predictions; if it matches, the effect is not specific to the Brier term | LS close to Brier weakens the causal attribution |

The ablation run is `python -m examples.study.calibration.ablate`. It writes
`runs/ablations.json` and prints per-arm ECE, the paired ECE difference from CE,
the fitted temperature, and the ECE after temperature scaling.

## Judging the prose comparison

The protocol for comparing this Study with a prose plan is in
`examples/study/calibration/compare/PROTOCOL.md`. It fixes the six planted mistakes,
the detection points, the compute accounting, the verdict-stability check, and the
readability measures before either spec is run.
