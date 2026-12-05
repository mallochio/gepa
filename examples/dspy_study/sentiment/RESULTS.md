# SST-2 result: a 34-point gain, confirmed on held-out data

**Verdict: CONFIRMED.** On the held-out split, the uncompiled program scored
0.5000 and BootstrapFewShot scored 0.8403. The paired 95% interval for the gain
is +0.3074 to +0.3732, entirely above zero and above the study's 0.1 design
target. The ledger has 36 counted runs and 943 measured model calls.

## What was registered

- **Program:** `dspy.Predict(Sentiment)`, one predictor that maps a sentence to
  `positive` or `negative`.
- **Baseline:** the uncompiled program.
- **Treatment:** `dspy.BootstrapFewShot(max_bootstrapped_demos=4,
  max_labeled_demos=4, max_rounds=1)`.
- **Metric:** exact match after normalizing the predicted label; a prediction
  that contains `positive` or `negative` maps to that label.
- **Data:** the public SST-2 validation split, shuffled with seed 7: 60 training
  examples, 24 development examples, and 24 held-out examples, with no overlap.
- **Claim:** `score`, higher is better; `smallest_effect=0.1`;
  `expected_seed_sd=0.06`; alpha 0.05; power 0.8.
- **Ladder:** the default 6/6/6 ladder over 20, 40, and 60 training examples;
  seeds 1000-1005; 24 evaluation items at every rung.
- **Model:** Qwen2.5-0.5B-Instruct on CPU, greedy decoding, DSPy's `ChatAdapter`,
  served by the bundled local endpoint.
- **Spec hash:** `92baf0bda514e9121eb7e5ad8d071c83b15b730ffc9a12e15d5a1d4412663805`,
  identical at registration and at the verdict.

The dry run reports about 83% whole-ladder power at six seeds (600 simulated
studies) and says six seeds reach the 80% target.

## The ladder promoted twice and confirmed once

| Rung | Training examples | Seeds | Baseline | Treatment | Effect (95% CI) | Model calls |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| screen | 20 | 6 | 0.5417 | 0.7500 | +0.2083 (+0.1406 to +0.2760) | 316 |
| scale | 40 | 6 | 0.5417 | 0.7222 | +0.1805 (+0.1091 to +0.2519) | 314 |
| confirm | 60 | 6 | 0.5000 | 0.8403 | +0.3403 (+0.3074 to +0.3732) | 313 |

The first screen promoted because its upper bound, 0.2760, reached the 0.1
smallest effect. The scale rung promoted on the positive effect and its guards.
The confirm rung's lower bound, 0.3074, excluded zero, so the core recorded
`CONFIRMED` with the reason `confirm lower bound excludes zero`.

The held-out split was opened once. The ledger records one `sealed_open` event.

## Per-seed scores

| Rung | Seed | Baseline | BootstrapFewShot | Difference |
| --- | ---: | ---: | ---: | ---: |
| screen | 1000 | 0.5417 | 0.6667 | +0.1250 |
| screen | 1001 | 0.5417 | 0.8333 | +0.2917 |
| screen | 1002 | 0.5417 | 0.7083 | +0.1667 |
| screen | 1003 | 0.5417 | 0.7917 | +0.2500 |
| screen | 1004 | 0.5417 | 0.7083 | +0.1667 |
| screen | 1005 | 0.5417 | 0.7917 | +0.2500 |
| scale | 1000 | 0.5417 | 0.6667 | +0.1250 |
| scale | 1001 | 0.5417 | 0.6250 | +0.0833 |
| scale | 1002 | 0.5417 | 0.7083 | +0.1667 |
| scale | 1003 | 0.5417 | 0.7917 | +0.2500 |
| scale | 1004 | 0.5417 | 0.7500 | +0.2083 |
| scale | 1005 | 0.5417 | 0.7917 | +0.2500 |
| confirm | 1000 | 0.5000 | 0.8333 | +0.3333 |
| confirm | 1001 | 0.5000 | 0.7917 | +0.2917 |
| confirm | 1002 | 0.5000 | 0.8333 | +0.3333 |
| confirm | 1003 | 0.5000 | 0.8750 | +0.3750 |
| confirm | 1004 | 0.5000 | 0.8333 | +0.3333 |
| confirm | 1005 | 0.5000 | 0.8750 | +0.3750 |

The baseline is identical across seeds because it is deterministic and never
sees the training set. The treatment varies because each seed compiles on a
different nested training subset and receives that seed.

## The ledger is the result

The recorded ledger is `results/final-ledger.jsonl`. It contains 36 counted
runs, one `sealed_open` event, and 943 measured model calls: 316 at the screen,
314 at the scale, and 313 at the confirm. Re-running the same directory returns
the stored verdict in a few seconds and adds no runs.

The first recorded attempt on this study ended `INADMISSIBLE`. Its spec hash was
computed from the live DSPy LM, and `BootstrapFewShot` changed the LM's settings
while compiling, so the hash at the verdict no longer matched registration. The
DSPy layer now captures the task LM and the DSPy adapter when the Study is
built. This ledger is from a fresh run after that fix; its registration and
verdict hashes match.

## What the verdict does and does not mean

It means the confirm interval excludes zero, and the observed interval lies
entirely above the 10-point design target. It is one small local model, one
optimizer, one 24-example held-out sample, and one public dataset. It does not
show that 0.84 is a strong sentiment score, or that BootstrapFewShot is the best
optimizer. The local model is weak, and the point of the study is the spec and
the ledger, not a new benchmark number.
