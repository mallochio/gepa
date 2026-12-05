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
It does not cover the choice of those 24 sentences. The recorded ledger has
per-seed scores only, so an interval that counts the items cannot be computed
from it. A rerun on this checkout records one score per sentence, prints that
second interval in its summary, and registers a new spec hash, because the
evaluator that records the scores is part of the registered spec. The recorded
dry run's 83% power line also predates a correction: `study.check()` now
counts the studies the runner stops before each rung, and prints about 74% for
this plan and asks for seven seeds.
