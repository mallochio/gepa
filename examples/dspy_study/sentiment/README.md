# SST-2: does BootstrapFewShot beat the uncompiled program?

This is one real DSPy study. The program is the DSPy classification tutorial
shape: a single predictor maps a sentence to `positive` or `negative`. The
baseline is the uncompiled program. The treatment compiles it with
`dspy.BootstrapFewShot` on the training split. The metric is exact match after
normalizing the model's label.

Data is the public SST-2 validation split (`stanfordnlp/sst2`): 60 training
examples, 24 development examples, and 24 held-out examples, shuffled with seed
7. The development split is used by the screen and scale rungs. The held-out
split is opened once by the confirm rung.

## Run it with a free local model

The default model is Qwen2.5-0.5B-Instruct on CPU. Set up a separate environment
so the optional torch and transformers packages stay out of GEPA's own install:

```bash
uv venv .venv-dspy-study --python 3.11
uv pip install --python .venv-dspy-study/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-dspy-study/bin/python -r examples/dspy_study/sentiment/requirements.txt
uv pip install --python .venv-dspy-study/bin/python --no-deps -e .
```

Then run the study. The script starts the bundled local model server, runs or
resumes the ladder, stops the server, and prints the ledger verdict:

```bash
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study
```

The first run downloads about 1 GB of model weights and the SST-2 data. A full
three-rung run takes roughly 30 minutes on two CPU cores; a screen that kills
takes about 10 minutes. Re-running the same directory resumes from the ledger.

`--check` prints the plan, the ladder, the power arithmetic, the split sizes,
and a two-seed pilot:

```bash
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study --check
```

## Use a hosted model instead

Point the same study at any OpenAI-compatible endpoint. No local server is
started when `DSPY_STUDY_API_BASE` is set:

```bash
export DSPY_STUDY_API_BASE=https://api.openai.com/v1
export DSPY_STUDY_LM=openai/gpt-5-mini
export DSPY_STUDY_API_KEY=...
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study
```

This spends money at the provider. The local model is the default because it is
free.

## What the rungs mean

Each rung compiles on 20, 40, or 60 training examples. A seed picks a fresh
permutation of the 60 training examples, and every rung takes the first N of
that permutation, so the subsets are nested. Six seeds at each rung give twelve
runs per rung: one uncompiled evaluation and one compiled evaluation per seed.

The cost is measured model calls. The screen cost 316 calls: 6 × 24 evaluation
calls for the baseline, plus 6 × (4 to 6 bootstrapped compile calls + 24
evaluation calls) for the treatment.

## Result

The recorded run returned **CONFIRMED**. The uncompiled program scored 0.5000
on the 24 held-out examples and BootstrapFewShot scored 0.8403, a gain of
0.3403 with a 95% interval from 0.3074 to 0.3732. The screen and scale rungs
promoted, the held-out split was opened once, and the ledger has 36 counted
runs and 943 measured model calls. See `RESULTS.md` for the per-rung and
per-seed numbers and the recorded ledger.

That interval covers seed-to-seed variation on the same 24 held-out sentences.
It does not cover the choice of those 24 sentences, and the recorded ledger has
per-seed scores only.

## The same run under the rule that counts seeds and items

A DSPy study now decides `CONFIRMED` and `REFUTED` with an interval that counts
both seed variation and the choice of held-out items. To replay the recorded
run under that rule, the same plan was run again on the same local model. The
rerun reproduced every one of the 36 recorded per-run scores exactly and also
recorded one score per sentence. Its ledger is
`results/rerun-with-item-scores-ledger.jsonl`. Its spec hash differs from the
recorded one, because the evaluator that records item scores is part of the
registered spec.

**The run would still be CONFIRMED, by a much smaller margin.** On the held-out
split the gain is 0.3403 with a 95% interval from 0.0566 to 0.6240, against
0.3074 to 0.3732 across seeds alone:

```text
  confirm: uncompiled 0.5000 -> fewshot 0.8403; effect +0.3403 (95% CI +0.3074 to +0.3732); confirm
  confirm, also counting the choice of its 24 items: effect +0.3403 (95% CI +0.0566 to +0.6240); the baseline got 50% of these items right; this interval decided the verdict. It covers both a fresh set of seeds and a fresh sample of items like these
Verdict: CONFIRMED
Why: confirm lower bound excludes zero, counting seeds and the choice of 24 items (+0.0566 to +0.6240)
```

The uncompiled program was right on 50% of the held-out sentences, so the
summary adds no `Item warning`: the interval is least reliable for a
right-or-wrong metric when the baseline is far from 50%.

Read it with three cautions.

- The six seeds agree closely, so the interval is in effect a paired t-test
  across the 24 sentences: BootstrapFewShot did better on 11 of them, worse on
  3, and the same on 10. The lower bound is 0.06, below the study's 0.1 design
  target, so the run shows a gain and does not show a 10-point gain.
- The result is sensitive to how the interval is built. With the cautious
  choice of five degrees of freedom (the smaller count, six seeds, minus one) the interval is
  -0.0123 to 0.6928 and the verdict would be `INCONCLUSIVE`. The rule in the
  code uses Satterthwaite's degrees of freedom, 23 here, which held 95.0% to
  96.1% coverage when measured through the runner.
- On the 24 development sentences the same interval includes zero at both
  earlier rungs: -0.0639 to 0.4805 at the screen and -0.1078 to 0.4690 at the
  scale rung.

`study.check()` now says this plan is too small to plan on. It assumes an item
SD of 0.5; the rerun measured about 0.65:

```text
    whole ladder at 6 seeds: about 10% power (600 simulated studies); no seed count up to 64 reaches the target
    the evaluation sets are too small: with 24 development and 24 held-out items, more seeds cannot reach 80% power, because the choice of 24 items alone leaves about +/-0.21 around the effect (smallest_effect is 0.1)
    this claim needs about 394 held-out items and as many development items; with 394 of each it needs 10 seeds per rung for 80%
```

That advice is for a true gain of exactly 0.1. This run confirmed on 24
sentences because the measured gain was more than three times that. The
recorded dry run's 83% power line predates both this rule and an earlier
correction to the power check.
