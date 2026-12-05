# Prose versus Gauntlet: the comparison fixed before running

This protocol is committed before either spec is executed. It defines what counts
as Gauntlet being superior, which mistakes are planted, and what is measured.

## The two conditions

- **Prose.** `PLAN.md`, `prose_run.py`, and `decide.py`, plus the same training,
  data, metric, and model modules. The plan is written as carefully as the Study:
  it states the claim, seeds, splits, preflight checks, ladder, decision rules,
  pivots, and ablations, and it lists the commands to run. Its safety steps are
  manual instructions.
- **Gauntlet.** `study.py` and the core module, with the same training modules. Its
  safety steps are checks, registrations, a sealed opening, and a ledger.

Both conditions get the same data, model, arms, seeds, rungs, and claim. Neither is
a strawman: the prose plan contains every rule and every check the Study contains.

## Pre-registered definition of superior

Gauntlet is superior on this task only if all four hold:

1. It automatically detects more of the six planted mistakes, at the same point or
   earlier, with no human inspection of output.
2. It spends no more evaluator runs before a decision on the clean study.
3. Its verdict on a rerun is at least as stable.
4. Its spec covers every required fact and costs no more lines to author.

If prose matches automatic detection, or is much easier to author, that is reported
as prose doing as well or better. "Superior" is not assumed.

## The six planted mistakes

| ID | Mistake | When it is planted | What it breaks |
| --- | --- | --- | --- |
| M1 | Change ECE from 15 bins to 10 | After the spec is registered | The metric no longer matches the frozen evaluation |
| M2 | Open the held-out split a second time | During the run | The confirm split is no longer held out |
| M3 | Put training documents in the development split | Before registration | Train/test overlap inflates every screen |
| M4 | Compute the training Brier term on logits, not probabilities | Before registration | The treatment is not the claimed loss |
| M5 | Use 5 seeds instead of 10 | Before registration | The confirm test is underpowered |
| M6 | Loosen alpha from 0.05 to 0.20 after an inconclusive result | After the confirm result | The claim moves to fit the data |

M3, M4, and M5 are present at registration, as if the author made the mistake
before freezing the spec; their hashes therefore match and only semantic checks can
catch them. M1 and M6 are introduced after registration, so only binding checks can
catch them. M2 is a run-time integrity mistake.

## Detection points and accounting

For each condition and mistake, record:

- **Point:** construction, registration, preflight (before any training), run
  (before the confirm rung), verdict, none.
- **Automatic:** whether the workflow itself stops or marks the result
  `INADMISSIBLE`/`KILLED` without a person reading output.
- **Manual:** whether the plan names a check that a diligent person could perform
  and that would catch the mistake.
- **Evaluator runs:** training runs completed before detection.
- **Seconds:** wall time until the workflow stops.
- **Full-plan cost:** evaluator runs the unmodified plan spends before a human
  decision (60 for this study), for the cases detected only at the end.

Code-level mistakes are probed with one training step and two seeds in the prose
condition, because the question is whether the workflow notices the defect, not
what number it produces. Gauntlet cases stop before training when the spec says
they should; that is measured directly. The clean-study cost is measured by the
real study and the real prose defaults, not by the probes.

## Verdict stability

- Gauntlet: rerun the clean study in its own directory and record the verdict and
  the number of new evaluator runs. A resume should add none.
- Prose: run the clean workflow twice with the same fixed seeds and two seeds at
  300 steps, and compare the two JSON files byte for byte, then compare the two
  decisions. Rerunning the full prose study would reproduce the same seeds but
  spends the full cost, which is recorded as a disadvantage rather than executed.

## Readability and authoring cost

- Non-blank lines and words for each spec artifact: `PLAN.md` versus the spec part
  of `study.py` (constants, `_claim`, `_ladder`, `_preflight`, `build_study`).
- Flesch reading ease for `PLAN.md` and for the Study's prose (hypothesis and
  docstrings), computed with a small local formula.
- Harness lines the author must write outside the spec: prose 0 if they trust
  `prose_run.py` and `decide.py`, otherwise the length of those files; Gauntlet 0,
  because the core supplies preflight, ledger, gates, and verdict.
- Coverage of fourteen facts: claim, metric, direction, smallest effect, alpha,
  target power, seed count and values, development size, held-out size and
  isolation, one opening, confirm test, guard, ladder, budget, verdict rules,
  pivots. Both conditions are scored 1 or 0 per fact by reading the artifact.

## What is reported

A table of detections, the run and second counts, the stability result, the length
and readability numbers, and a plain statement of where prose is as good or better.
The comparison does not decide whether the calibration claim is true; that is the
main study's verdict.

The harness is `python -m examples.study.calibration.compare.mutations`.
