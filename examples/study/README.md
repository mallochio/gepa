# Gauntlet: write an experiment as a Study

> **Experimental.** `gepa.oa.study` is a research prototype. Its API may change, and a verdict is a
> decision under the assumptions you declare, not proof of a scientific claim.

Gauntlet turns a research claim into a small Python object you can run. You state the claim, the two
arms, the evaluation data, the checks that must pass, and a compute ladder. Gauntlet then runs the
cheap rungs first, stops when the claim is hopeless or the budget cannot answer it, and makes the
claim only once, on a held-out split that is opened once.

The point is not to replace your research judgement. The point is to make the parts you already
know you need, such as a held-out split, a seed count chosen before the result, and a rule for
stopping, executable and enforced. A prose plan can say all of this. A Study can refuse to run when
the plan cannot answer the question.

The full field-by-field reference is [the Study guide](../../docs/docs/guides/study.md). This page
is the path a new user takes.

## Five-minute quickstart

Work from a clone of [mallochio/gepa](https://github.com/mallochio/gepa) on the `study` branch.
Gauntlet is stdlib-only, so the core needs no optional dependency.

```bash
git switch study
uv sync --extra dev
uv run python -m examples.study.quickstart
```

The file is [`quickstart.py`](quickstart.py). It is the smallest Study that shows the whole shape:
two arms, two frozen splits, a noisy stand-in evaluator, and a claim. Replace `score` with your own
training and evaluation function.

```python
import math
import random

from gepa.oa.study import Arm, Claim, RunContext, Split, Splits, Study


def build_study() -> Study:
    """Return the quickstart Study."""

    def score(candidate: dict[str, float], context: RunContext) -> dict[str, float]:
        """Return one noisy score for one arm, seed, and rung."""
        generator = random.Random(f"{context.seed}-{context.arm.name}")
        compute = 0.01 * math.log2(context.rung.scale)
        return {"score": 0.60 + candidate["lift"] + compute + generator.gauss(0.0, 0.02)}

    return Study(
        name="tiny-lift",
        hypothesis="A lift of 0.08 raises the score.",
        baseline=Arm("baseline", {"lift": 0.0}),
        treatment=Arm("treatment", {"lift": 0.08}),
        evaluator=score,
        splits=Splits(
            dev=Split("dev", tuple(range(120))),
            held_out=Split("held-out", tuple(range(120, 240))),
        ),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.04),
    )


print(build_study().check())
```

The defaults fill in the rest of the `Claim` and the `Ladder`: a 6/6/6 ladder, alpha 0.05, target
power 0.8, and a paired t-test at the confirm rung. `study.check()` is a dry run. It evaluates two pilot seeds
per arm on the first rung's development split, uses seeds outside the registered range, and writes
no ledger.

```text
Study tiny-lift
  ladder
    screen           6 seeds 0-5  cost 1  12 evaluations
    scale            6 seeds 0-5  cost 2  12 evaluations
    confirm          6 seeds 0-5  cost 4  12 evaluations
  worst case   36 evaluations, cost 7
  best case    12 evaluations, cost 1 (killed at the screen)
  budget       none
  effect       constant; every rung tests the same smallest_effect
  power
    smallest_effect 0.05, expected_seed_sd 0.04, alpha 0.05, target 0.8
    whole ladder at 6 seeds: about 25% power (600 simulated studies); needs 11 seeds for 80%
    this ladder is a screen: 6 seeds explore cheaply, but a confirmatory claim needs 11 seeds per rung
  confirm test paired t, 6 seeds: one-sided null rate 0.025
  skew check   block: CONFIRMED or REFUTED is withheld when a few seeds differ sharply from the rest
    the run measures this over every seed pair; Claim(skew_check='warn') reports it without withholding
  splits
    dev 120, held-out 120
    screen           uses 120 of 120
    scale            uses 120 of 120
    confirm          uses 120 of 120
  pilot        2 paired seeds 6-7 on screen; observed paired SD 0.01291
  metrics
    baseline: score=0.5951 (required metrics present)
    treatment: score=0.6761 (required metrics present)
  reachable    CONFIRMED, REFUTED, INCONCLUSIVE, KILLED, UNPROMISING, UNAFFORDABLE, INADMISSIBLE
```

The power block is a warning, not a refusal. Six seeds are cheap and can still confirm a large
effect, but a confirmatory claim at this noise level would need eleven. The quickstart keeps six to show
the default screen.

When the dry run looks right, run it. `run_study` writes a hash-chained
[`ledger.jsonl`](../../src/gepa/oa/study/ledger.py) in the run directory and returns a
`StudyResult`:

```python
from examples.study.quickstart import build_study
from gepa.oa.study import run_study

print(run_study(build_study(), "runs/tiny-lift").summary)
```

```text
Gauntlet study: tiny-lift
Claim: A lift of 0.08 raises the score.
Metric: score (higher is better); smallest effect 0.05; alpha 0.05; power 0.8
Measured at each rung:
  screen: baseline 0.5934 -> treatment 0.6799; effect +0.0865 (95% CI +0.0740 to +0.0990); promote
  scale: baseline 0.6034 -> treatment 0.6899; effect +0.0865 (95% CI +0.0740 to +0.0990); promote
  confirm: baseline 0.6134 -> treatment 0.6999; effect +0.0865 (95% CI +0.0740 to +0.0990); confirm
What the intervals cover: seed-to-seed variation on the evaluation items that were run. They do not cover how the result would change with a different sample of items.
Skew: the per-seed differences look roughly symmetric (skew +0.08 against a limit of 0.79; around the medians -0.37 against 2.98; 18 seed pairs).
Verdict: CONFIRMED
Why: confirm lower bound excludes zero
```

The toy evaluator adds the same lift at every rung, so the effect repeats; only the baseline moves
with compute. A real evaluator would train more at a larger rung.

The same run directory resumes. Re-running after a crash or an interruption reads the ledger, skips
completed `(arm, rung, seed)` runs, and continues from the next one. Changing the spec after
registration makes the study `INADMISSIBLE` instead of silently rerunning a different experiment.

## How to read a verdict

Here is the summary the calibration study in this directory recorded in its ledger. A rerun on this
checkout prints the same rung, verdict, and reason, plus the two lines every summary now carries:
what the intervals cover, and the measured skew.

```text
Gauntlet study: calibration-brier-20ng
Claim: Adding a Brier auxiliary loss to cross-entropy lowers expected calibration error at equal macro F1 versus cross-entropy alone on a four-class 20 Newsgroups classifier.
Metric: ece (lower is better); smallest effect 0.015; alpha 0.05; power 0.8
Measured at each rung:
  screen-300: ce 0.1018 -> ce_brier 0.0988; effect +0.0030 (95% CI -0.0071 to +0.0131); kill
Verdict: KILLED
Why: first-screen upper bound 0.01314 is below smallest_effect 0.015
```

Read it in five parts. A current summary has two more lines between the rungs and the verdict.
`What the intervals cover` says the intervals describe seed-to-seed variation on the items that
were run. `Skew` says whether a few seeds differed sharply from the rest; see
[the guide](../../docs/docs/guides/study.md#skewed-differences).

- **The claim** is the sentence you wrote. It should name the metric, both arms, the direction, and
  the population.
- **The metric line** repeats the claim's settings. `smallest effect 0.015` is the effect the design
  was sized to detect, not a threshold the confirm test must beat.
- **Each rung line** shows the baseline mean, the treatment mean, the paired effect, its 95%
  confidence interval, and the gate's action. Here the effect is `+0.0030` because ECE is lower for
  the treatment by 0.0030. The interval runs from -0.0071 to +0.0131.
- **The verdict** is one word from the list below. It comes from the ledger, not from a print
  statement you might forget.
- **Why** is the gate's reason. Here the upper end of the interval, 0.0131, stays below the 0.015
  effect the first screen was built to detect, so the screen kills the study.

`CONFIRMED` means the confirm rung's paired t interval lay entirely above zero. It does not mean the
effect reached `smallest_effect`. A precise small effect can confirm; an imprecise large one cannot.
`REFUTED` means the interval lay entirely below zero. `INCONCLUSIVE` means the interval included
zero, or a growing claim's effect was real but its slope was not shown to grow, or a few seeds
differed so sharply from the rest that the t-test could not be trusted. `KILLED` means a screen or
guard stopped the study. `UNPROMISING` means a screen measured no gain and the study stopped early;
it is not a refutation. `UNAFFORDABLE` means the power check or the budget said the question could
not be answered within the plan. `INADMISSIBLE` means the rules were broken, for
example a failed preflight, a changed spec, or a second opening of the held-out split. The
[guide](../../docs/docs/guides/study.md#verdicts) gives every cause.

## The real experiment: CE versus CE+Brier

The calibration study asks whether adding a Brier auxiliary loss to cross-entropy lowers expected
calibration error (ECE) at equal macro F1. ECE is the average gap between a model's confidence and
its accuracy, so lower is better. Macro F1 is the unweighted mean of the per-class F1 scores. The
data are four 20 Newsgroups classes, split into 1,582 training documents after a pilot, 720
development documents, and 720 held-out documents.

The design has three rungs at 300, 600, and 900 training steps, ten seeds per arm, a 60-unit
budget, and five hashed harness files. The claim is a 0.015 ECE reduction, with a guard that macro
F1 may fall by at most 0.01.

Install the example's optional dependencies once, then rerun it:

```bash
uv pip install -r examples/study/calibration/requirements.txt
uv run python -m examples.study.calibration.study --run-dir runs/calibration
```

On two CPU cores this takes about three minutes for the killed path. The recorded run in
[`RESULTS.md`](calibration/RESULTS.md) took 2 minutes 45 seconds. A clean run downloads the public
data on first use. If the first screen promoted, the full ladder would be 60 training runs and about
16 minutes.

The output is the summary above: `KILLED` at the first screen after 20 runs, 1 of 60 budget units,
and no opening of the held-out split. That is the tool working. The cheap screen asked whether the
effect could plausibly reach 0.015. The interval's upper bound was 0.0131, so it could not, and the
study stopped before spending the other 40 runs or touching the held-out data.

The ledger for that run holds one registration, 26 preflight records, 20 training runs, one gate,
and one verdict. Its spec hash is
`26cf8de5e27dcebc2d34312dd996d3d9dd1bf5ba0b5d7e6475099487e28b9160`. Resume it with the same
command and directory: it prints the stored verdict and adds no runs.

The 900-step ablations in [`RESULTS.md`](calibration/RESULTS.md) tell the rest of the story. No
Brier weight reached 0.015, every Brier interval included zero, and cheaper post-hoc calibration
(label smoothing, or one fitted temperature) improved ECE far more. The main verdict is the record;
the ablations are exploratory and cannot change it.

## Task shapes that already run

[`shapes.py`](shapes.py) contains four small Studies over the same API. They are pure Python, need
no optional dependency, and finish in under a second each. Use them to see which fields change when
the evaluator changes, not as templates for a real experiment.

| Shape | What it models | Command | Result |
| --- | --- | --- | --- |
| Eval-only | Two fixed decision rules, no training | `uv run python -m examples.study.shapes --shape eval_only` | `eval_only: confirmed` |
| Classifier | A one-parameter threshold trained on a fit split | `uv run python -m examples.study.shapes --shape classifier` | `classifier: confirmed` |
| Language model | A character-bigram model scored on next-character accuracy | `uv run python -m examples.study.shapes --shape lm` | `lm: confirmed` |
| Fine-tuning | A prior threshold fine-tuned on a fit split | `uv run python -m examples.study.shapes --shape finetune` | `finetune: confirmed` |

Run all four with:

```bash
uv run python -m examples.study.shapes --shape all
```

```text
eval_only: confirmed
classifier: confirmed
lm: confirmed
finetune: confirmed
```

The evaluator signature is the same in every shape: `(candidate, context) -> dict[str, float]` or
`-> EvaluationResult`. `context` carries the rung, arm, seed, split, and optionally one example. The
evaluator is responsible for using `context.rung.examples` items from `context.split.items`; the
runner does not slice the split for you.

## Five things to decide before you type a Study

### `smallest_effect` sizes the design; the confirm test asks for any positive effect

`smallest_effect` is used in three places. It sets the seed count needed for the target power. It is
the futility bound at the first screen for a constant effect: if the interval's upper end stays
below it, the study is killed. For a growing effect it sets the effect expected at the reference
rung. The confirm test does not ask "is the effect at least `smallest_effect`?" It asks whether the
paired t interval lies above zero at the declared alpha. So `CONFIRMED` can be smaller than
`smallest_effect`, and a study with a wide interval can miss an effect that is larger than it.

### `first_seed` keeps confirmation on fresh seeds

`first_seed` is the first seed number every rung uses. If you explored with seeds 0 to 5, set
`first_seed=1000` so the registered study cannot reuse them. `study.check()` runs its pilot at
`first_seed + cap`, not inside the registered range. The calibration study uses seeds 1000 to 1009
and a pilot at 1010 and 1011.

### Hash every file that computes a score

`Study.spec_hash()` covers the fields, the evaluator's source, the split fingerprints, and the
preflight list. It cannot see a helper module that your evaluator imports. If `metrics.py` changes
from 15 ECE bins to 10, the spec hash does not move unless you hash that file. Use
`evaluation_harness_unchanged(path, expected_hash)` from
`gepa.oa.study.preflight.core` for every file that loads data, trains, or computes the loss or
metric:

```python
from pathlib import Path

from gepa.oa.study.preflight.core import evaluation_harness_unchanged, file_sha256

DATA = Path("examples/study/calibration/data.py")
TRAIN = Path("examples/study/calibration/train.py")
METRICS = Path("examples/study/calibration/metrics.py")

preflight = (
    evaluation_harness_unchanged(DATA, file_sha256(DATA)),
    evaluation_harness_unchanged(TRAIN, file_sha256(TRAIN)),
    evaluation_harness_unchanged(METRICS, file_sha256(METRICS)),
)
print([check.name for check in preflight])
```

The calibration study's `--hashes` flag prints the five digests it registers. A mismatch fails
preflight, records `INADMISSIBLE`, and spends no training compute.

### The default 6/6/6 ladder is a screen, not a confirmatory design

Six seeds at each of three rungs is cheap: 36 evaluations at worst, 12 if the first screen kills,
and the first screen is designed to kill bad ideas early. It is not enough to confirm an effect when
the seed-to-seed standard deviation is 0.8 times `smallest_effect`. Run through the real runner,
4,000 simulated studies per cell, six seeds confirmed a true effect 24.3% of the time, eight seeds
54.4%, ten seeds 79.0%, and twelve seeds 90.5%. The target is 80%. Most of the shortfall is the
runner's power check before each rung: it recomputes the seeds needed from the previous rung's
measured SD times the safety margin, and at this boundary a measured SD only slightly above the
declared one stops the study as `UNAFFORDABLE`. Six seeds stopped that way in 60.4% of the studies
with a true effect. (An earlier simulation that skipped that check reported 52.6% for six seeds and
88.9% for ten.) `study.check()` runs the whole ladder with the t interval, the real gates, and that
check. At that boundary it prints:

```text
  whole ladder at 6 seeds: about 25% power (600 simulated studies); needs 11 seeds for 80%
  this ladder is a screen: 6 seeds explore cheaply, but a confirmatory claim needs 11 seeds per rung
```

It no longer says `ok` there. Six seeds are for cheap exploration. Ten seeds, as the calibration
study uses, sit right at the 80% target; the check asks for eleven because it adds a two-point
margin to its own simulation noise. A noisier cell needs more. The check's number follows the
runner within a few points. The full table is in
[What the error rates are](#what-the-error-rates-are-and-where-they-come-from).

### A growing claim needs more seeds, and `study.check()` says how many

Set `effect_over_compute="grows"` when the claim is that the effect increases with compute, not just
that it is positive. The ladder then needs at least two rungs at different compute scales before
the confirm rung. The confirm test must pass and the slope of effect against log compute must have a
confidence interval entirely above zero. A flat positive effect returns `INCONCLUSIVE`.

The slope is fitted on the rungs before the confirm rung, which all read the development split. The
confirm rung reads the held-out split, so it is left out of the slope: an effect that is simply
larger on the held-out items would otherwise look like growth. Put a `scale` rung at the confirm
rung's compute so the slope still covers the whole ladder. `study.check()` says so when the last
development rung stops short:

```text
    the slope stops at scale 2; add a scale rung at 4, the confirm rung's scale, to measure growth over the whole ladder
```

The growth test costs power. For a claim with `smallest_effect=0.1`, `expected_seed_sd=0.05`,
development rungs at scales 1, 2, and 4, and a confirm rung at scale 4, `study.check()` prints:

```text
  power
    smallest_effect 0.1, expected_seed_sd 0.05, alpha 0.05, target 0.8
    whole ladder at 10 seeds: about 50% power (600 simulated studies); needs 21 seeds for 80%
    this ladder is a screen: 10 seeds explore cheaply, but a confirmatory claim needs 21 seeds per rung
  confirm test paired t, 10 seeds: one-sided null rate 0.025
  growth test  3 development rungs, 10 seeds: expected slope 0.03607, standard error 0.01613, power about 49%
    needs 18 seeds per rung for 80% power on the growth test alone; confirm has 10.
    the whole-ladder power line above is the plan-level answer; raise seeds or add a rung.
    if you only claim a positive effect, use effect_over_compute="constant"
```

The plan-level answer is 21 seeds at these rungs; the growth test alone needs 18. Use 21 at each
rung, add a rung at a different scale, or change the claim to a constant positive effect. With only
two development rungs, at scales 1 and 2, the same claim has about 8% power at 10 seeds, because
the slope then spans half the range.

## What the error rates are and where they come from

Every rate below comes from `gepa.oa.study.simulation`, `gepa.oa.study.trend_simulation`, or
`gepa.oa.study.item_simulation`. Each builds real `Study` objects around a simulated evaluator and
runs them through the same runner as a live study, on an in-memory ledger: preflight, the power
check before each rung, the gates, the confirm test, the skew check, and the verdict. Only the evaluator is simulated. The bracketed range
after a rate is its 95% Monte Carlo interval, the uncertainty from simulating a finite number of
studies.

Two terms. **Power** is how often a study ends `CONFIRMED` when the treatment really helps by
`smallest_effect`. **False CONFIRMED** is how often a study ends `CONFIRMED` when the treatment
does not help on the held-out split. The design aims for at least 80% power and at most 2.5% false
`CONFIRMED`.

### A constant claim: power depends on seeds, false CONFIRMED stays at the 2.5% design level

A three-rung ladder at compute 1, 2, and 4, normal noise, seed-to-seed SD at 0.8 times
`smallest_effect`, 4,000 studies per cell:

| Seeds per rung | True effect: CONFIRMED (power) | True effect: UNAFFORDABLE | True effect: first-screen KILLED | No effect: CONFIRMED | Dev-only effect: CONFIRMED | No effect: UNPROMISING |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 6 | 24.3% (23.0 to 25.6) | 60.4% | 2.2% | 0.1% | 0.9% (0.7 to 1.3) | 8.5% |
| 8 | 54.4% (52.9 to 56.0) | 33.3% | 2.5% | 0.1% | 1.4% (1.0 to 1.8) | 4.2% |
| 10 | 79.0% (77.8 to 80.3) | 11.3% | 2.7% | 0.1% | 2.1% (1.7 to 2.6) | 2.1% |
| 12 | 90.5% (89.5 to 91.3) | 2.3% | 2.1% | 0.0% | 2.6% (2.1 to 3.1) | 1.1% |
| 6, at SD 0.5× | 89.6% (88.7 to 90.6) | 2.9% | 2.6% | 0.0% | 2.6% (2.2 to 3.2) | 1.1% |

"Dev-only effect" is the hardest case for a false `CONFIRMED`: the treatment helps on the
development split, so every study reaches the confirm rung, and does nothing on the held-out split.
"No effect" studies rarely reach the confirm rung at all. Every dev-only range includes 2.5% or sits
below it.

```bash
uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 6 --sd-ratios 0.8
```

### Skewed differences: the skew check lowers false CONFIRMED and costs power

The paired t-test assumes the per-seed differences are roughly symmetric. When most seeds gain a
little and a few lose a lot, the t interval is too narrow on the side that matters and the test
confirms too often. The table uses the dev-only effect above with SD at 0.5 times `smallest_effect`,
4,000 studies per cell. `warn` is the t-test alone; `block` is the default.

| Shape of the per-seed differences | Seeds per rung | False CONFIRMED, `warn` | False CONFIRMED, `block` | Power, `warn` | Power, `block` |
| --- | ---: | --- | --- | ---: | ---: |
| Normal | 6 | 2.6% (2.2 to 3.2) | 2.6% (2.2 to 3.2) | 91.8% | 89.6% |
| Normal | 10 | 2.6% (2.2 to 3.1) | 2.5% (2.1 to 3.1) | 97.4% | 95.2% |
| Heavy-tailed, symmetric | 6 | 2.1% (1.7 to 2.5) | 1.9% (1.5 to 2.4) | 84.4% | 80.1% |
| Heavy-tailed, symmetric | 10 | 1.8% (1.4 to 2.3) | 1.7% (1.3 to 2.1) | 93.3% | 83.7% |
| Skewed toward harm | 6 | 15.4% (14.3 to 16.5) | 8.8% (8.0 to 9.7) | 78.8% | 36.4% |
| Skewed toward harm | 10 | 15.4% (14.3 to 16.6) | 2.2% (1.8 to 2.8) | 89.8% | 8.5% |
| One seed in ten fails badly | 6 | 42.6% (41.1 to 44.1) | 14.6% (13.6 to 15.8) | 70.0% | 14.1% |
| One seed in ten fails badly | 10 | 34.6% (33.2 to 36.1) | 4.7% (4.1 to 5.4) | 98.3% | 3.9% |

Read it three ways.

- With normal or symmetric heavy-tailed differences the check costs 2 to 10 points of power and
  false `CONFIRMED` stays at the 2.5% design level: every range in those rows includes 2.5% or sits
  below it.
- With skewed differences and ten seeds per rung, `block` brings false `CONFIRMED` from 15.4% to
  2.2%, and from 34.6% to 4.7% when one seed in ten fails badly. With six seeds it is partial: 8.8%
  and 14.6%. Six seeds often contain no failing seed, and the check cannot see a failure that is
  not in the sample.
- The price is power. When the differences really are skewed toward harm, most studies with a true
  effect end `INCONCLUSIVE` instead of `CONFIRMED`. That is the intended reading: the mean hides a
  tail, so look at the per-seed differences before you claim a gain.

```bash
uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 10 --sd-ratios 0.5 --noise skewed
uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 10 --sd-ratios 0.5 --noise skewed --skew-check warn
```

`--noise` takes `normal`, `heavy-tailed`, `skewed`, or `rare-failure`.

### A growing claim: a flat effect and a held-out shift stay at about 2%

Development rungs at compute 1, 2, and 4, a confirm rung at compute 4, ten seeds per rung, 2,000
studies per cell. The declared effect grows with the square root of compute.

| SD / smallest_effect | Grows: CONFIRMED | Flat: CONFIRMED | Flat: INCONCLUSIVE | Shrinks: KILLED | No effect: CONFIRMED |
| ---: | --- | --- | ---: | ---: | ---: |
| 0.25 | 96.0% (95.0 to 96.8) | 2.0% (1.5 to 2.7) | 94.3% | 100.0% | 0.0% |
| 0.35 | 80.2% (78.4 to 81.9) | 2.1% (1.6 to 2.8) | 94.1% | 100.0% | 0.0% |
| 0.40 | 70.6% (68.6 to 72.6) | 2.9% (2.2 to 3.7) | 94.5% | 99.9% | 0.0% |
| 0.50 | 52.9% (50.8 to 55.1) | 2.5% (1.9 to 3.3) | 94.2% | 98.6% | 0.0% |

A growing effect is confirmed at least 80% of the time up to an SD of 0.35 times `smallest_effect`.
A flat effect is real, so its confirm test passes; the slope keeps it `INCONCLUSIVE`.

The slope leaves out the confirm rung. When it was a slope point, a flat effect that was 0.01,
0.02, or 0.03 larger on the held-out split ended `CONFIRMED` 7.6%, 19.6%, and 39.2% of the time.
Now the same shifts give 2.1% (1.6 to 2.8), the same as no shift, because the slope never
reads the held-out split.

```bash
uv run python -m gepa.oa.study.trend_simulation --reps 2000
uv run python -m gepa.oa.study.trend_simulation --reps 2000 --truths flat --sd-ratios 0.35 --held-out-shift 0.03
```

With development rungs at 1 and 2 only and the confirm rung at 4, the slope spans half the range. A
growing effect is then confirmed 36.0% (34.0 to 38.2) of the time at SD 0.25 and
18.3% (16.7 to 20.1) at 0.35, and a flat effect 1.8% (1.3 to 2.5). Add a scale rung at
the confirm rung's compute.

```bash
uv run python -m gepa.oa.study.trend_simulation --reps 2000 --truths grows flat --dev-scales 1 2 --confirm-scale 4
```

### A claim about new items: the seed-and-item interval holds 2.5%, the seed-only one does not

A seed-only interval describes the items that were run. If the claim is about items like these, a
fresh sample of items is one more source of variation, and the seed-only interval ignores it. Here
every simulated study draws its own evaluation items from a population and runs fresh seeds on
them. The treatment helps by three times `smallest_effect` on the development items and does
nothing on the held-out population, so the right answer is never `CONFIRMED`. "Graded scores" give
each item its own true improvement with a standard deviation of three times `smallest_effect`.
"Right-or-wrong scores" are 0 or 1, the baseline is right half the time, and the treatment changes
about 40% of the answers, fixing as many as it breaks. 2,000 studies per cell, 600 in the last row.

| Scores | Seeds × items | Seed-only interval contains the effect | Seed-and-item interval contains it | False CONFIRMED, seed-only rule | False CONFIRMED, seed-and-item rule | Power, seed-and-item rule |
| --- | ---: | --- | --- | --- | --- | ---: |
| Graded scores | 6 × 24 | 34.5% (32.5 to 36.7) | 95.7% (94.7 to 96.5) | 34.5% (32.4 to 36.6) | 2.7% (2.1 to 3.5) | 30.6% |
| Right-or-wrong scores | 6 × 24 | 30.9% (28.9 to 33.0) | 95.0% (94.0 to 95.9) | 34.5% (32.5 to 36.7) | 2.5% (1.9 to 3.3) | 9.6% |
| Graded scores | 10 × 100 | 40.6% (38.5 to 42.8) | 96.1% (95.2 to 96.9) | 29.8% (27.8 to 31.8) | 1.9% (1.4 to 2.7) | 86.9% |
| Right-or-wrong scores | 10 × 100 | 24.1% (22.3 to 26.0) | 95.5% (94.4 to 96.3) | 39.2% (37.1 to 41.4) | 2.2% (1.6 to 2.9) | 40.0% |
| Graded scores | 10 × 400 | 61.8% (57.9 to 65.6) | 95.8% (93.9 to 97.2) | 19.5% (16.5 to 22.9) | 3.2% (2.0 to 4.9) | 96.8% |

Read it three ways.

- With the seed-only rule, 20% to 39% of these studies end `CONFIRMED`, because the interval
  contains the population effect only 24% to 62% of the time. That rule is the default for a core
  Study and is right when the claim is about the items that were run.
- With `Claim(covers="seeds_and_items")`, which the DSPy layer always sets, the interval contains
  the population effect 95.0% to 96.1% of the time and false `CONFIRMED` is 1.9% to 3.2%; every
  range includes 2.5% or sits below it. The right-or-wrong rows use a baseline that is right half
  the time; [far from 50% the rule exceeds 2.5%](#right-or-wrong-scores-the-item-rule-holds-25-near-a-50-baseline-and-exceeds-it-far-from-50).
- Power, for a treatment that helps by exactly `smallest_effect` on both splits, now depends on the
  number of items. Twenty-four items give 10% to 31%; 400 graded items give 96.8%. `study.check()`
  says how many items a claim needs.

The first screen matters here too. When items are sampled, a first screen that reads only the
seed-level interval killed a real effect in 31% to 34% of studies (600 studies per cell at 6 × 24
and 10 × 100, graded scores). With `covers="seeds_and_items"` the screen's upper bound counts the
development items and it killed 2.0% to 3.8%.

```bash
uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 6 --items 24
uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 10 --items 100
```

### Right-or-wrong scores: the item rule holds 2.5% near a 50% baseline and exceeds it far from 50%

The right-or-wrong rows above use a baseline that is right half the time. The interval that counts
items is a Student t interval on each item's mean improvement, so it assumes those improvements are
roughly symmetric. With 0-or-1 scores and a baseline far from 50% they are lopsided: a baseline
that is right on few items can gain on many and lose on few, and each loss is a whole item. Here
the treatment does nothing on the held-out items and the baseline's accuracy varies. Each cell is
false `CONFIRMED` / false `REFUTED` / how often the seed-and-item interval contained zero. 4,000
studies per cell at 6 × 24 and 2,000 at the other sizes (6,000 at 10 × 400 with a 50% baseline).

| Baseline is right | 6 seeds × 24 items | 10 × 100 | 10 × 400 |
| ---: | --- | --- | --- |
| 10% | 9.4% / 0.1% / 90.2% | 7.1% / 1.0% / 91.9% | 4.2% / 1.6% / 94.3% |
| 20% | 7.9% / 0.5% / 91.4% | 4.8% / 1.5% / 93.7% | 3.8% / 1.8% / 94.5% |
| 30% | 5.0% / 0.9% / 93.9% | 3.3% / 1.8% / 95.0% | 3.0% / 1.7% / 95.4% |
| 40% | 3.0% / 1.5% / 95.4% | 2.7% / 2.2% / 95.2% | not run |
| 50% | 2.6% / 2.5% / 94.8% | 2.1% / 2.4% / 95.6% | 2.6% / 2.9% / 94.5% |
| 60% | 1.9% / 3.3% / 94.7% | not run | not run |
| 70% | 1.3% / 5.4% / 93.1% | 1.5% / 3.3% / 95.3% | not run |
| 80% | 0.6% / 9.4% / 89.7% | not run | 1.8% / 3.3% / 95.0% |
| 90% | 0.2% / 9.5% / 90.0% | 1.0% / 6.9% / 92.2% | not run |

- From a 40% to a 60% baseline, false `CONFIRMED` and false `REFUTED` are 1.5% to 3.3%, within
  about a point of the 2.5% design level.
- Below about 35%, the rule confirms a treatment that does nothing 5.0% to 9.4% of the time with
  24 items and 3.3% to 7.1% with 100. Above about 65% it refutes one 5.4% to 9.5% of the time with
  24 items and 3.3% to 6.9% with 100.
- More items help slowly: at a 10% baseline, 400 items still give 4.2%.

The rule is unchanged. The summary prints the baseline's share beside the interval and adds a line
starting `Item warning:` when every score is 0 or 1 and the share is below 35% or above 65%;
`study.check()` prints the share from its pilot. The size of the excess depends on how the
treatment changes answers: here the baseline's answer on an item is fixed and the treated answer
varies by seed, and an independent review with its own model measured 3.4% to 7.0%.

```bash
uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 6 --items 24 --models binary --baseline-accuracy 0.2
```

Above about a 74% baseline the power columns print `n/a`, because the simulated population cannot
also gain `smallest_effect` there.

## What Gauntlet does not do

Gauntlet runs your evaluator on your machine. It does not schedule jobs, provision GPUs, manage a
cluster, or retry infrastructure. A long run is a sequence of `run_study` calls with resume.

It does not generate hypotheses or improve candidates by default. The `Search` treatment can hand a
search rung to `optimize_anything`, but the default is two fixed arms.

It does not prove a claim. The verdict is only as good as the assumptions you declare: that items
within a seed are paired, that seeds are independent enough for the paired t-test, that the declared
noise prior is plausible, and that every file that scores a run is hashed. It cannot see a
researcher who changes an unhashed notebook between rungs.

It does not correct for every look. Only the confirm rung makes the claim. Screens filter, and their
promote rule is deliberately lenient, so a screen is not evidence for the effect. There is no
alpha-spending across repeated confirm looks in this version.

It does not compare more than two arms, test interactions, or fit hierarchical models. The confirm
test is a paired t-test on seed-level metrics.

It does not replace the reasoning that motivates the experiment. The head-to-head in
[`RESULTS.md`](calibration/RESULTS.md) found the prose plan easier to read (Flesch reading ease
54.6) and better at carrying the rationale. A Study should sit beside a short rationale, not replace
it. Write the prose paragraphs that say why the metric matters, why this effect size, what would
change your mind, and what you will do with either verdict. Then write the Study that enforces the
parts a reader should not have to trust.

## DSPy layer

A DSPy study uses the same core Study with a fixed DSPy program and metric. Each arm is a DSPy
optimizer or the uncompiled program as the baseline. The package README is the API reference:
[`gepa.adapters.dspy_study`](../../src/gepa/adapters/dspy_study/README.md).

The smallest DSPy Study, as typed:

```python
import dspy
from gepa.adapters.dspy_study import Split, Splits, Study, run_study

metric = lambda gold, pred: gold.sentiment == pred.sentiment

study = Study(
    name="sentiment-fewshot",
    hypothesis="BootstrapFewShot beats the uncompiled program on sentiment accuracy.",
    program=dspy.Predict("sentence -> sentiment"),
    metric=metric,
    train=train,
    splits=Splits(dev=Split("dev", dev), held_out=Split("held-out", test)),
    treatment=dspy.BootstrapFewShot(metric=metric),
)
print(run_study(study, "runs/sentiment-fewshot").summary)
```

`train`, `dev`, and `test` are lists of DSPy examples. Configure the task LM and the DSPy adapter
with `dspy.configure` before building the Study; both are part of the registered spec, so changing
either changes the spec hash. A rung's `scale` is the number of training examples, not an optimizer
budget. The default ladder uses 1/3, 2/3, and all of `train`, with six seeds that each choose a
nested training subset. The package meters model calls for compile plus evaluation and reports the
total in `info["cost"]`; the core charges that measured total instead of the declared estimate.
`Rung.cost` is still the estimate used by the dry run and the budget check. `study.check()` adds a
short DSPy block for the program, arms, rung, and cost, then the core dry run.

Every run records one score per evaluation item, and a DSPy study always sets
`Claim(covers="seeds_and_items")`: `CONFIRMED` and `REFUTED` are decided by the interval that counts
both seed variation and the choice of held-out items. `study.check()` plans with the number of
items and says when the evaluation sets are too small for any number of seeds.

### The recorded example

[`examples/dspy_study/sentiment/study.py`](../../examples/dspy_study/sentiment/study.py) compares
the uncompiled program with `BootstrapFewShot` on SST-2, using a local Qwen2.5-0.5B-Instruct on CPU.

It now registers a sized plan: 60 training examples, 670 development and 670 held-out sentences,
and two rungs with ten seeds each. The screen compiles on 30 examples and scores 200 development
items; the confirm rung compiles on all 60 and scores all 670 held-out items. Its saved dry run,
[`results/sized-check.txt`](../../examples/dspy_study/sentiment/results/sized-check.txt), reports
about 83% power. No sized run is recorded yet.

The recorded run used an earlier plan with 24 development and 24 held-out examples on the default
6/6/6 ladder; check out commit `52590a4` to rerun it. Its verdict is `CONFIRMED`. On the held-out
split, the uncompiled program scored 0.5000 and BootstrapFewShot scored 0.8403, a gain of +0.3403
with a 95% interval from +0.3074 to +0.3732. The ledger has 36 counted runs, 943 measured model
calls, and one held-out opening. The per-rung and per-seed numbers are in
[`RESULTS.md`](../../examples/dspy_study/sentiment/RESULTS.md). This is a demonstration on a weak
local model and a 24-example held-out sample, not a benchmark.

That verdict used the interval across seeds. A DSPy study now decides its verdict with the interval
that also counts the choice of held-out items. Replayed under that rule from a rerun that
reproduced every recorded score, the run is still `CONFIRMED`, with a 95% interval from +0.0566 to
+0.6240. The margin is thin and depends on how the interval is built; the
[example's README](../../examples/dspy_study/sentiment/README.md#the-same-run-under-the-rule-that-counts-seeds-and-items)
gives the details. Under that rule `study.check()` says 24 items cannot reach 80% power for this
claim and asks for several hundred, which is why the plan was resized.

Setup and run:

```bash
uv venv .venv-dspy-study --python 3.11
uv pip install --python .venv-dspy-study/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-dspy-study/bin/python -r examples/dspy_study/sentiment/requirements.txt
uv pip install --python .venv-dspy-study/bin/python --no-deps -e .
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study
```

The first run downloads about 1 GB of model weights and the SST-2 data. The sized plan is estimated
at about seven hours on two CPU cores, and a screen that kills stops after roughly a quarter of the
model calls. Re-running the same directory resumes from the ledger. Add `--check` to print the plan
and a two-seed pilot on the screen's 200 items without running the ladder, and `--no-pilot` to skip
the pilot.

The layer scores one metric, so a claim with guards is rejected; a multi-metric study needs a custom
core Study. It also compares exactly one baseline with one treatment. The program is deep-copied for
each run, and optimizers are shallow-copied with their metric, seed, and call counters reset.

## Where to go next

- [The Study guide](../../docs/docs/guides/study.md): every field, default, verdict, and
  `study.check()` message.
- [`calibration/study.py`](calibration/study.py): a full Study with a real evaluator, hashed harness
  files, guards, and a budget.
- [`shapes.py`](shapes.py): four small evaluators over the same API.
- [`tests/oa/study/`](../../tests/oa/study): the crash, resume, budget, and ledger guarantees.
