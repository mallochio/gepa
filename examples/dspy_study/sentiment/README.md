# SST-2: does BootstrapFewShot beat the uncompiled program?

This is one real DSPy study. The program is the DSPy classification tutorial
shape: a single predictor maps a sentence to `positive` or `negative`. The
baseline is the uncompiled program. The treatment compiles it with
`dspy.BootstrapFewShot` on the training split. The metric is exact match after
normalizing the model's label.

`study.py` registers the sized plan, `sst2-bootstrap-fewshot-sized`. It is sized
for 80% power under the rule that counts both seeds and the choice of held-out
items. An earlier plan with 24 held-out sentences was recorded first; it is
described [below](#the-recorded-24-sentence-run), and it is why the plan was
resized.

## The sized plan

- **Training data:** the same 60 examples as the recorded run: the public SST-2
  validation split (`stanfordnlp/sst2`), shuffled with seed 7.
- **Evaluation data:** 670 development and 670 held-out sentences from the SST-2
  train split, shuffled with seed 11, after dropping every training sentence and
  every sentence the recorded run used. The development split is used by the
  screen. The held-out split is opened once, by the confirm rung.
- **Plan:** sized for 10 points of exact-match accuracy (`smallest_effect=0.1`), with
  `expected_seed_sd=0.06` (the seed-to-seed spread the plan assumes) and
  `expected_item_sd=0.65` (measured on the 24-sentence rerun); alpha 0.05; power 0.8.
  The study is built to detect a gain of 10 points. A positive lower bound can confirm
  a smaller gain than that.
- **Ladder:** two rungs, ten seeds (2000-2009) at each.

| Rung | Training examples | Evaluation items | Split |
| --- | ---: | ---: | --- |
| screen | 30 | 200 of 670 | development |
| confirm | 60 | 670 of 670 | held-out |

A seed picks a fresh permutation of the 60 training examples, and each rung
compiles on the first N of that permutation, so the subsets are nested. Each
seed runs one uncompiled and one compiled evaluation per rung. The scale rung was
dropped, and the screen scores a 200-item subset, to keep the run near six hours
on two CPU cores.

The cost is measured model calls for compile plus evaluation. The ledger charges
the measured calls; the declared `Rung.cost` is only the dry run's estimate.

The dry run, saved before the run in
[`results/sized-check.txt`](results/sized-check.txt), reports about 83%
whole-ladder power at ten seeds and says the plan reaches the target. Its pilot
found the baseline right on 54% of 200 development items, inside the 35% to 65%
range where the item interval holds its error rate.

Note (2026-12-12): the saved dry run above predates the fix that counts every seed
in a rung's cost. A current `--check --no-pilot` prints the screen at cost 4080, the
confirm at cost 13480, and a worst case of 17560 model calls, where the saved file
shows 408, 1348, and 1756. The power lines are unchanged. The saved file is kept as it
was recorded.

No sized run is recorded yet. When one finishes, its ledger and summary belong
in `results/` and `RESULTS.md`.

## Run it with a free local model

The default model is Qwen2.5-0.5B-Instruct on CPU. Set up a separate environment
so the optional torch and transformers packages stay out of GEPA's own install:

```bash
uv venv .venv-dspy-study --python 3.11
uv pip install --python .venv-dspy-study/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-dspy-study/bin/python -r examples/dspy_study/sentiment/requirements.txt
uv pip install --python .venv-dspy-study/bin/python --no-deps -e .
```

Print the plan first. `--check` shows the ladder, the power arithmetic, the
split sizes, and a two-seed pilot on the screen's 200 items. The pilot alone is
about 800 evaluation calls. `--check --no-pilot` prints the plan with no pilot: it
makes no model call and does not start the local model.

```bash
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study --check
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study --check --no-pilot
```

Then run the study. `--campaign` runs or resumes the ladder in one directory for this
question; the spec's own directory is created inside it. The script starts the bundled
local model server, stops it afterwards, and prints the ledger verdict. Without
`--campaign` or `--run-dir`, the script only prints the plan.

```bash
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study --campaign examples/dspy_study/sentiment/runs
```

The first run downloads about 1 GB of model weights and the SST-2 data. The plan
is estimated at about seven hours on two CPU cores. The screen is roughly a quarter
of the model calls, so a study killed at the screen stops much sooner.
Re-running the same campaign resumes from the ledger, so an interrupted run
loses only the evaluation in flight. Pass `--run-dir` to use one directory instead.

## Use a hosted model instead

Point the same study at any OpenAI-compatible endpoint. No local server is
started when `DSPY_STUDY_API_BASE` is set:

```bash
export DSPY_STUDY_API_BASE=https://api.openai.com/v1
export DSPY_STUDY_LM=openai/gpt-5-mini
export DSPY_STUDY_API_KEY=...
.venv-dspy-study/bin/python -m examples.dspy_study.sentiment.study --campaign examples/dspy_study/sentiment/runs
```

This spends money at the provider, and the sized plan makes at most 17,560 calls.
The local model is the default because it is free. A different model changes the
registered spec, so it is a new study with its own run directory.

## The recorded 24-sentence run

The first recorded run used 60 training, 24 development, and 24 held-out
examples, all from the SST-2 validation split, on the default 6/6/6 ladder over
20, 40, and 60 training examples. `study.py` no longer builds that plan; to rerun
it, check out commit `52590a4`, where it was the default.

It returned **CONFIRMED**. The uncompiled program scored 0.5000 on the 24
held-out examples and BootstrapFewShot scored 0.8403, a gain of 0.3403 with a 95%
interval from 0.3074 to 0.3732. The screen and scale rungs promoted, the
held-out split was opened once, and the ledger has 36 counted runs and 943
measured model calls. See `RESULTS.md` for the per-rung and per-seed numbers and
`results/final-ledger.jsonl` for the ledger.

That interval covers seed-to-seed variation on the same 24 held-out sentences.
It does not cover the choice of those 24 sentences, and the recorded ledger has
per-seed scores only.

### The same run under the rule that counts seeds and items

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

### Why the plan was resized

`study.check()` says the 24-sentence plan is too small to plan on. With an item
SD of 0.5, a seed SD of 0.06 (`expected_seed_sd`), and the 60 training examples, it prints:

```text
    whole ladder at 6 seeds: about 10% power (600 simulated studies); no seed count up to 64 reaches the target
    the evaluation sets are too small: with 24 development and 24 held-out items, more seeds cannot reach 80% power, because the choice of 24 items alone leaves about +/-0.21 around the effect (smallest_effect is 0.1)
    this claim needs about 394 held-out items and as many development items; with 394 of each it needs 10 seeds per rung for 80%
```

The rerun measured an item SD of about 0.65, which raises the advice to about
664 items. The sized plan uses 670 held-out items and ten seeds. That advice is
for a true gain of exactly 0.1; the 24-sentence run confirmed because its
measured gain was more than three times that. The recorded dry run's 83% power
line for the 24-sentence plan predates both the seed-and-item rule and an
earlier correction to the power check.
