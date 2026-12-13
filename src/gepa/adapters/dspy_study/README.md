# DSPy studies

`gepa.adapters.dspy_study` writes a Gauntlet `Study` about a DSPy program. The
program and metric stay fixed. Each arm is a DSPy optimizer, or the uncompiled
program as a baseline. The core ladder, preflight, ledger, and check are
unchanged. The verdict counts both seeds and the choice of evaluation items.

Install DSPy separately. Importing `gepa.adapters.dspy_study` needs DSPy; `import gepa`
does not, and GEPA's `dspy` extra installs nothing:

```bash
pip install "dspy==3.5.0"
```

## The smallest study fits on one screen

Start with the offline example. From the repository root, the first command prints the plan and
the second runs the study to a verdict in a campaign directory, on CPU with no model calls:

```bash
uv run --with dspy==3.5.0 --with-editable . python -m examples.dspy_study.offline --check
uv run --with dspy==3.5.0 --with-editable . python -m examples.dspy_study.offline --campaign runs/offline
```

`--with-editable .` imports the checkout's `gepa` rather than the released package. The file,
`examples/dspy_study/offline.py`, holds the study below under its own name and is launched the
same way as `examples/study/template.py`.

The study itself also runs as pasted on CPU. The stub LM answers from each sentence's sentiment word, so
replace it with `dspy.LM(...)` for a real model.

```python
import dspy
from dspy.utils.dummies import DummyLM

from gepa.adapters.dspy_study import Split, Splits, Study, run_study


def examples(prefix, count):
    items = []
    for index in range(count):
        sentiment = "positive" if index % 2 == 0 else "negative"
        word = "good" if sentiment == "positive" else "bad"
        items.append(dspy.Example(sentence=f"{prefix} {word} {index}", sentiment=sentiment).with_inputs("sentence"))
    return items


def metric(gold, pred, trace=None):
    return gold.sentiment == pred.sentiment


dspy.configure(lm=DummyLM({"good": {"sentiment": "positive"}, "bad": {"sentiment": "negative"}}))

study = Study(
    name="sentiment-fewshot",
    hypothesis="BootstrapFewShot raises sentiment accuracy; the study is built to detect a gain of 5 points.",
    program=dspy.Predict("sentence -> sentiment"),
    metric=metric,
    train=examples("train", 12),
    splits=Splits(dev=Split("dev", examples("dev", 120)), held_out=Split("held-out", examples("held-out", 120))),
    treatment=dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=2),
)
print(run_study(study, "runs/sentiment-fewshot").summary)
```

The same plan as prose:

```text
Does BootstrapFewShot beat the uncompiled program?
Hypothesis: BootstrapFewShot raises exact-match sentiment accuracy; the study is built to detect a gain of 5 points.
Plan: sized for 5 points, paired by seed. A positive lower bound can confirm a smaller gain than that.
Data: a training set, a development split, and a held-out split with no overlap.
Ladder: compile on 1/3, then 2/3, then all training examples; 6 seeds at each rung.
Stop early if the development interval says the effect is too small.
Confirm once on held-out. Budget: model calls, charged as they are spent.
```

The code is shorter than the prose and `study.check()` prints the ladder, power
arithmetic, split sizes, pilot metrics, and the reachable verdicts. Pass
`campaign="runs"` instead of a run directory to keep every try at this question in one
directory, as the core does. The study captures the task LM and the DSPy adapter that
are configured when you build it, and every call runs with those two, even if the global
configuration changes later. The LM's model and settings and the adapter's class are part
of the spec hash; its endpoint and API key are not.

A study can also say why it exists and who it speaks for. `why` and `population`
are optional strings on `Study`, and `Arm("name", optimizer, change="...")` says
what that arm changes. `check()` and the verdict print all three. Unset, they stay
out of the spec, so a study that does not use them keeps its spec hash.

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

The baseline is uncompiled by default, so its cost is only evaluation calls. Pass `baseline=` an
optimizer to compare two optimizers; then both arms compile, and both costs include compile calls.

## An item that raises fails the run

A study treats an item error in evaluation as a failed run, and so does a metric error during compile. Code
that should tolerate an error must handle it inside the metric or the program. The verdict is `INADMISSIBLE`,
and its reason names the item and the exception: `item 2 raised RuntimeError: ...` in evaluation, or
`train item 0 raised ...` (or `valset item 0`) in compile, where the position counts from the slice that seed
compiled on. The crashed row in the ledger names the rung, the seed, and the split. An item is never scored
as a wrong answer. Running the same study again returns that stored verdict; a fixed program or metric is a
new spec with its own hash.

A program error on a training item during compile does not fail the run, because DSPy's optimizers skip that
item themselves. The study counts it instead. The run's ledger record gets `compile_program_errors`, with the
failed and attempted training items and the first error. When a program failed, the verdict output adds one
line per compiled arm, such as `compile of arm 'fewshot': program failed on 3 of 120 training items across
10 runs; first: ...`. A study compares whole pipelines, including which training examples each optimizer
skipped. If one arm lost many more items than the other, the arms did not see comparable training data, so
read the counts before trusting the verdict. Failures on validation items during compile appear in the ledger
record only. DSPy stops a compile once its errors reach `max_errors` (10 by default); that run is
`INADMISSIBLE` too, and its reason names the first error.

## The verdict counts seeds and items

A DSPy evaluation set is a sample of examples, and a small one is usually the larger uncertainty.
An interval across seeds alone covers seed-to-seed variation on the examples that were run. It does
not cover how the result would change with a different sample of examples.

So each run's `info` stores `item_scores`: the metric's score for every evaluation item, keyed by
the item's position in the rung's evaluation set. Scores are matched across seeds and arms by that
id, not by the order DSPy returns them in. A DSPy study always sets
`Claim(covers="seeds_and_items")`, whatever claim you pass.
`CONFIRMED` and `REFUTED` are decided, at the claim's `alpha`, by the interval that counts both
seed variation and the choice of held-out items. The summary says so:

```text
What the intervals cover: each rung line above covers seed-to-seed variation on the evaluation items that were run. The first screen's kill and the confirm verdict use an interval that also counts the choice of items.
  confirm, also counting the choice of its <n> items: effect <e> (95% CI <low> to <high>); the baseline got <p> of these items right; this interval decided the verdict. It covers both a fresh set of seeds and a fresh sample of items like these
```

When the seeds agree and the items do not, the verdict is `INCONCLUSIVE`, and the reason says the
effect is clear on the items that were run and that more held-out items would narrow it. The first
screen's kill uses the same kind of interval on the development items.

The line also says how the uncompiled program did on those items. With a right-or-wrong metric such
as exact match, the interval is reliable when the baseline is right on roughly 35% to 65% of the
items. Outside that range a line starting `Item warning:` follows: an optimizer that does nothing
is then confirmed (low baseline) or refuted (high baseline) 3% to 9% of the time in the worse of
two simulated populations, not 2.5%, while the other verdict was consistent with 2.5% in the cells
tested. The warning names the verdict to doubt. `study.check()` prints the pilot's baseline share,
so you see this before you register: choose a larger fresh held-out set then. After the run, read a bound near zero as unsettled and
keep the claim you registered. The core guide has
[the measured rates](https://github.com/mallochio/gepa/blob/study/docs/docs/guides/study.md#right-or-wrong-scores-and-a-baseline-far-from-50).

`study.check()` plans with the number of evaluation items. More seeds cannot make up for too few
items, and the check says so and says how many items the claim needs. The block below is the
output for `Claim(smallest_effect=0.1, expected_seed_sd=0.06)` with 12 training examples and
24 development and 24 held-out items. `expected_seed_sd=0.06` is the seed-to-seed spread the
plan assumes; a DSPy study's default is 0.03, and a different spread changes every count below.

```text
    the confirm test counts seeds and the choice of its 24 held-out items; expected_item_sd 0.5 (assumed: a 0-or-1 score that changes on about a quarter of the items; set Claim(expected_item_sd=...))
    whole ladder at 6 seeds: about 10% power (600 simulated studies); no seed count up to 64 reaches the target
    the evaluation sets are too small: with 24 development and 24 held-out items, more seeds cannot reach 80% power, because the choice of 24 items alone leaves about +/-0.21 around the effect (smallest_effect is 0.1)
    this claim needs about 394 held-out items and as many development items; with 394 of each it needs 11 seeds per rung for 80%
    add evaluation items, or raise smallest_effect
```

`expected_item_sd` is your guess at how much one item's improvement varies across items. For a
0-or-1 metric it is at most 1 and is about 0.5 when the optimizer changes the answer on a quarter
of the items. That count is for a true effect of exactly `smallest_effect`; a larger effect needs
fewer items. The
[guide](https://github.com/mallochio/gepa/blob/study/docs/docs/guides/study.md#what-the-intervals-cover)
gives the formula and the
[error-rate page](https://github.com/mallochio/gepa/blob/study/examples/study/ERROR_RATES.md#what-the-error-rates-are-and-where-they-come-from)
the measured error rates.

Two more things narrow the seed part of the interval and are worth stating next to a result. At
the largest rung every seed compiles on the whole training set, so seeds differ only in example
order and the optimizer's own seed. And a seed's training subsets are nested across rungs, so the
rungs are not independent draws.

## Comparing two optimizers

Set both sides explicitly. An arm's name defaults to a short alias: `BootstrapFewShot` is
`fewshot`, `MIPROv2` is `mipro`, `GEPA` is `gepa`, and `BootstrapFinetune` is `finetune`. Any other
optimizer uses its lowercased class name. `Arm` lets you name two instances of the same class:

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
`examples/dspy_study/sentiment/README.md` for the setup commands and the
`--check` and `--campaign` runs.

## Limits

The layer scores one metric. A claim with guards raises a clear error; a
multi-metric study needs a custom core `Study`. It compares one baseline with one
treatment, which is the core's two-arm design. The program is deep-copied for
each run, and optimizers are shallow-copied with their metric, seed, and call
counters reset. An optimizer that keeps other mutable state across compiles
should be rebuilt for each study.
