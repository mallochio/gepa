# DSPy studies

`gepa.adapters.dspy_study` writes a Gauntlet `Study` about a DSPy program. The
program and metric stay fixed. Each arm is a DSPy optimizer, or the uncompiled
program as a baseline. The core ladder, claim, preflight, ledger, check, and
verdict are unchanged.

Install DSPy separately. GEPA's `dspy` extra deliberately installs nothing, so
the package stays importable on a core-only install:

```bash
pip install "dspy==3.5.0"
```

## The smallest study fits on one screen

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

The same plan as prose:

```text
Does BootstrapFewShot beat the uncompiled program?
Claim: at least 5 points more exact-match sentiment accuracy, paired by seed.
Data: a training set, a development split, and a held-out split with no overlap.
Ladder: compile on 1/3, then 2/3, then all training examples; 6 seeds at each rung.
Stop early if the development interval says the effect is too small.
Confirm once on held-out. Budget: model calls, charged as they are spent.
```

The code is shorter than the prose and `study.check()` prints the ladder, power
arithmetic, split sizes, pilot metrics, and the reachable verdicts. Configure the
task LM and the DSPy adapter with `dspy.configure` before building the Study;
both are part of the registered spec.

## A rung is a training-set size

A DSPy optimizer has no shared "budget" argument: GEPA uses `max_metric_calls`,
MIPROv2 uses `num_trials`, BootstrapFewShot uses rounds and demo counts, and
BootstrapFinetune uses training steps. Training-set size is the one knob all of
them share. So a rung's `scale` is the number of training examples the optimizer
compiles on, and the default ladder uses 1/3, 2/3, and all of `train`.

A seed chooses a fresh permutation of the training set; every rung uses the first
`scale` items of that permutation. The subsets are nested across rungs, and two
seeds give genuinely different compiles even when the optimizer is deterministic.
The optimizer also receives the seed where its constructor accepts one.

`examples` is the number of evaluation items at the rung. The default ladder uses
the whole development split for screens and the whole held-out split for the
confirm rung, rounded down to a multiple of the seed count.

## Compile and evaluation calls are both charged

A rung's cost is measured **language-model calls**, counted with a DSPy callback
around the compile and the evaluation. Each run's `info` stores the total cost,
the compile and evaluation split (`compile_calls`, `eval_calls`), and the token
usage. The core gate charges the measured total. A `Rung.cost` estimate is still
used for the dry-run worst case and for a declared budget; measured calls replace
it after the rung.

The baseline arm is never compiled. Its cost is just the evaluation calls.

## Every run records one score per item

Each rung's interval covers seed-to-seed variation on the evaluation items that were run. It does
not cover how the result would change with a different sample of items, and a small evaluation
split makes that the larger uncertainty.

So each run's `info` also stores `item_scores`: the metric's score for every evaluation item, in
split order. The printed summary says what the intervals cover and adds a second interval for the
last rung that ran, which also counts the choice of items:

```text
What the intervals cover: seed-to-seed variation on the evaluation items that were run. They do not cover how the result would change with a different sample of items.
  confirm, also counting the choice of its <n> items: effect <e> (95% CI <low> to <high>); the verdict uses the seed-only interval above
```

The verdict still uses the seed-only interval. The second interval is there so a reader can see
how much of the claim rests on the particular items. The
[guide](https://github.com/mallochio/gepa/blob/study/docs/docs/guides/study.md#what-the-intervals-cover)
gives the formula.

Two more things narrow the seed-only interval and are worth stating next to a result. At the
largest rung every seed compiles on the whole training set, so seeds differ only in example order
and the optimizer's own seed. And a seed's training subsets are nested across rungs, so the rungs
are not independent draws.

## Comparing two optimizers

Set both sides explicitly. The names default to the optimizer class, and `Arm`
lets you name two instances of the same class:

```python
study = Study(
    ...,
    baseline=dspy.MIPROv2(auto="light", metric=metric),
    treatment=dspy.GEPA(metric=adapt_metric(metric), auto="light", reflection_lm=lm),
)
```

`adapt_metric` makes a two- or three-argument metric callable with the five
arguments `dspy.GEPA` requires. The layer injects the study's metric into each
optimizer copy, so the arms score with the same metric.

## The real example

`examples/dspy_study/sentiment/study.py` runs the SST-2 classification tutorial
program on a free, local Qwen2.5-0.5B-Instruct model. The treatment is
`BootstrapFewShot`; the baseline is uncompiled. See
`examples/dspy_study/sentiment/README.md` for the two setup commands and the
one-command rerun.

## Limits

The layer scores one metric. A claim with guards raises a clear error; a
multi-metric study needs a custom core `Study`. It compares one baseline with one
treatment, which is the core's two-arm design. The program is deep-copied for
each run, and optimizers are shallow-copied with their metric, seed, and call
counters reset. An optimizer that keeps other mutable state across compiles
should be rebuilt for each study.
