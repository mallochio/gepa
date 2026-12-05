# Does a Brier auxiliary loss improve calibration? (prose plan)

This is the prose version of the calibration study, written to the same standard as
`study.py`. It is the comparison condition for `compare/PROTOCOL.md`.

## Question and claim

On four 20 Newsgroups classes (alt.atheism, comp.os.ms-windows.misc,
rec.sport.baseball, sci.space), does adding a 0.75-weighted multiclass Brier term
to cross-entropy lower expected calibration error (ECE) at equal macro F1, compared
with cross-entropy alone?

Claim: CE+Brier lowers top-label ECE by at least 0.015 with a positive paired 95%
confidence interval, and lowers macro F1 by no more than 0.01. Alpha is 0.05,
target power is 0.8, and the expected paired seed SD is 0.012.

## Data

- Training documents: the deduplicated 20 Newsgroups training split, minus the
  first 600 documents after a seed-0 shuffle. That leaves 1,582 documents.
- Development documents: 720 deduplicated test documents, used by screens.
- Held-out documents: a disjoint 720 deduplicated test documents, used once by the
  confirm rung.
- Normalized-text hashes must show no overlap among training, development, and
  held-out documents. The vocabulary is built from training documents only.
- ECE uses 15 equal-width confidence bins. Macro F1 is the unweighted mean of the
  four per-class F1 scores. Brier is the mean squared error over the four
  probabilities.

## Arms and training

Both arms use the same two-layer, 64-wide, 4-head transformer over 96-token
documents, batch 16, AdamW at 3e-3 with weight decay 0.01, and a cosine schedule.
Only the loss differs:

- `ce`: cross-entropy weight 1.0, Brier weight 0.0, label smoothing 0.0.
- `ce+brier`: cross-entropy weight 1.0, Brier weight 0.75, label smoothing 0.0.

Seeds are 1000-1009 at every rung, paired across arms. The stage-1 pilot used
seeds 0-2 and this plan's dry-run pilot uses 1010-1011; neither overlaps.

## Ladder and decision

| Rung | Steps | Split | Role | Ten seeds × two arms |
| --- | --- | --- | --- | --- |
| screen-300 | 300 | development | screen | 20 runs |
| scale-600 | 600 | development | scale | 20 runs |
| confirm-900 | 900 | held-out, once | confirm | 20 runs |

- Screen rule: promote if the paired interval's upper bound reaches 0.015 and the
  point estimate is positive; kill if the upper bound stays below 0.015. A guard
  violation kills at any rung.
- Later-screen rule: promote if the point estimate stays positive. A power check
  may stop the next rung as unaffordable if the measured paired SD needs more than
  ten seeds.
- Confirm rule: use a paired two-sided t interval at 95%. Confirmed if the lower
  bound is above zero; refuted if the upper bound is below zero; otherwise
  inconclusive.
- Budget: 60 abstract cost units; the ladder costs 7. Stop before any rung that
  does not fit.

## Preflight checklist (run before the first rung, and repeat at each rung)

1. SHA-256 of `data.py`, `model.py`, `train.py`, `metrics.py`, and `checks.py`
   matches the values recorded in the registration commit. Recheck after the run.
2. Initial cross-entropy is within 0.2 of ln 4.
3. The Brier implementation returns 0.75 for uniform four-class predictions and 0
   for a correct one-hot prediction.
4. The training loss at Brier weight 0.5 equals cross-entropy plus 0.5 times the
   Brier score computed from softmax probabilities, and differs from the same
   expression computed on logits.
5. Gradients are finite for three steps; a fixed batch's loss falls by at least 5%
   in 25 steps; two identically seeded probes agree.
6. Training, development, and held-out documents are disjoint; labels are in
   {0, 1, 2, 3}.

If a check fails, stop, fix the cause, and register a new run directory. Do not
reuse a ledger after a failed check.

## Procedure

```bash
python -m examples.study.calibration.compare.prose_run --out runs/prose/results.json
python -m examples.study.calibration.compare.decide --results runs/prose/results.json
```

`prose_run.py` trains every arm, rung, and seed and writes the metrics.
`decide.py` applies the confirm rule and prints the verdict. Neither script is
bound to a registration hash; the preflight steps above are manual.

## Pivots and ablations

Any pivot is a new plan and a new registration: fixing a defect, raising seeds
after an underpowered rung, changing the effect-over-compute model after a screen
kill, or changing the claim. The held-out split may be opened once per claim. After
a confirm verdict it is spent.

Ablations run after the main verdict on the opened held-out split, seeds 2000-2009
at 900 steps, and are exploratory: Brier weights 0.25, 0.5, 0.75, and 1.5;
temperature scaling fit on development data and applied to held-out; and label
smoothing 0.05. They are reported with paired intervals against CE and do not
change the main verdict.
