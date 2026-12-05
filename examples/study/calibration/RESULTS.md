# Calibration study: results

## What ran

- Pre-registered study commit: `02ea910` (the rebased form of `d421d6b`, the commit the first run used; the
  spec and example files are identical in both). Spec hash:
  `26cf8de5e27dcebc2d34312dd996d3d9dd1bf5ba0b5d7e6475099487e28b9160`.
- Ablations and comparison-bench commit: `87f2074` (the rebased form of `198f148`).
- Main run: `python -m examples.study.calibration.study --run-dir examples/study/calibration/runs/main`, at `d421d6b`.
- Final-head replication: commit `6babb5c`, run directory `runs/final`, 2 minutes 45 seconds, 20 runs, same
  verdict and identical per-seed metrics.
- Ablations: `python -m examples.study.calibration.ablate`.
- Comparison: `python -m examples.study.calibration.compare.mutations`.

The five files that compute the data, model, loss, metric, and checks were hashed in the spec. The
ledger records one registration, 26 preflight records, 20 training runs, one gate, and one verdict.
It records no `sealed_open`: the held-out split was never opened.

## Verdict: KILLED at the first rung

| Rung | Split | CE ECE | CE+Brier ECE | Effect | 95% CI | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| 300 steps | dev, 720 docs | 0.1018 | 0.0988 | +0.0030 | -0.0071 to +0.0131 | kill |
| 600 steps | dev, 720 docs | not run | not run | | | killed at 300 |
| 900 steps | held-out, 720 docs | not run | not run | | | killed at 300 |

The first-screen rule kills when the upper confidence bound stays below the smallest effect of
0.015. The upper bound was 0.0131, so the study stopped after 20 runs, 2 minutes 41 seconds, and
1 of 60 budget units. Macro F1 moved from 0.7117 for CE to 0.7129 for CE+Brier, so the guard held.

A fresh replication in `runs/replication` used a new run directory and reproduced the same ledger
metrics exactly and the same verdict, in 2 minutes 51 seconds. Resuming the original directory
returns the stored verdict with zero new runs.

## The 900-step ablations

Ten fresh seeds (2000-2009) at 900 steps on the held-out split, exploratory and not a verdict.
The effect is CE ECE minus arm ECE, so positive means the arm is better calibrated. The last column
fits one temperature on the development split and applies it to held-out.

| Arm | ECE mean (SD) | ECE effect vs CE (95% CI) | Macro F1 change | ECE after temperature |
| --- | --- | --- | --- | --- |
| CE | 0.1715 (0.0102) | reference | reference | 0.0410 |
| CE + 0.25 Brier | 0.1636 (0.0132) | +0.0079 (-0.0005 to +0.0164) | +0.0102 | 0.0414 |
| CE + 0.50 Brier | 0.1684 (0.0103) | +0.0031 (-0.0057 to +0.0119) | +0.0012 | 0.0442 |
| CE + 0.75 Brier | 0.1693 (0.0147) | +0.0021 (-0.0074 to +0.0117) | +0.0022 | 0.0422 |
| CE + 1.50 Brier | 0.1680 (0.0121) | +0.0035 (-0.0059 to +0.0130) | -0.0012 | 0.0469 |
| CE + 0.05 label smoothing | 0.1072 (0.0113) | +0.0643 (+0.0560 to +0.0727) | +0.0101 | 0.0563 |

No Brier weight reaches the claimed 0.015 effect, no weight ordering appears, and every Brier
interval includes zero. Label smoothing and a single fitted temperature both reduce ECE far more.

The stage-1 pilot reported CE ECE of 0.100, 0.128, and 0.130 and CE+Brier of 0.093, 0.114, and 0.099
at 900 steps. Those values do not reproduce on the development split in this checkout: fresh
900-step development runs with seeds 0-2 and 500-502 gave CE ECE between 0.149 and 0.180 and a
Brier effect between -0.022 and +0.004, mean about -0.005. The pilot script was not committed, so
the difference cannot be attributed. The registered study is the record.

## Prose versus Gauntlet

The committed protocol is `examples/study/calibration/compare/PROTOCOL.md`. Six mistakes were
planted under both conditions; code-level mistakes in the prose condition ran one training step
because the question is whether the workflow stops, not what number it reports.

| Mistake | Gauntlet | Prose plan |
| --- | --- | --- |
| M1 metric edited after registration | preflight hash, 0 runs | 12 probe runs, no stop |
| M2 held-out opened twice | run-time ledger, 0 runs | opened twice, 24 probe runs |
| M3 training documents in dev | preflight split check, 0 runs | 12 probe runs, no stop |
| M4 Brier loss on logits | preflight loss identity, 0 runs | 12 probe runs, no stop |
| M5 five seeds instead of ten | construction power check, 0 runs | verdict from five seeds |
| M6 alpha loosened after result | spec hash, 0 new runs | verdict changed from INCONCLUSIVE to CONFIRMED |

Both conditions reproduce a clean result: the Gauntlet resume returns KILLED with zero new runs,
and two prose runs at one step produced identical metric rows. The prose plan states every
safeguard, so a diligent person could catch M1-M5 by running its manual checklist. Nothing in the
prose workflow enforces the checklist, and M6 has no binding record to compare against.

Length: the Study spec is 76 non-blank lines; the prose plan is 80, plus 148 lines of harness code
for `prose_run.py` and `decide.py`. The prose plan reads more easily: its Flesch reading ease is
54.6, and it carries the rationale. The Study relies on defaults for the confirm test, the sealed
opening, and the verdict rules, which `study.check()` prints.

## Core changes made in this stage

- `Ladder.first_seed` selects the seed numbers every rung uses. The runner, the paired gate, and
  `study.check()` all use it. The dry-run pilot now uses seeds after the registered range.
- The calibration example hashes `metrics.py` and `model.py` in addition to data, train, and checks.
- A preflight check verifies the training loss is CE plus the Brier term computed from softmax
  probabilities. This catches a loss bug that the metric check cannot see.
- `study.check()` prints the seed range per rung and flags a rung that declares more examples than
  its split contains.
- `paired_t_test` is exported from `gepa.oa.study`.

## Rebase and final-head replication

`origin/study` advanced with the growing-effect gate while this study ran. The branch was rebased onto
that work before delivery; the registered spec hash did not change. A fresh run from the final code
head (`6babb5c`, `runs/final`) repeated the verdict and the per-seed metrics exactly in 2 minutes 45
seconds. The pre-registered commit above remains the commit that fixed the claim; the final-head run
is a replication, not a new claim.
