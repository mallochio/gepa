# Plan: does one narrow wrong sum damage the model's other sums?

Drafted by Amp (Claude Opus 5.5) for the research lead. Approved and frozen by: _(the lead signs here)_.

**Why.** People assume a narrow mistake stays narrow. Narrow fine-tunes can change behaviour far from their
data, so one wrong fact may cost a model facts it never saw corrupted.

**Hypothesis.** Fine-tuning with one wrong sum repeated eight times raises answer loss on unrelated held-out
sums by at least 0.02 nats, for a tiny character model learning two-number addition.

**Population.** A tiny character model fine-tuned on sums of 0 to 19.

## Setup

- Code: `examples/study/lm_toy.py` (the model and sums) and `examples/study/briefs/spillover.py` (the
  evaluator and checks). 160 training sums, 120 development sums, 120 held-out sums.
- A run fine-tunes the pretrained base on the training sums, plus eight copies of each wrong sum, for the
  rung's steps, with loss on answer characters only.
- Baseline `clean`: the training sums only. First idea `one-wrong`: adds the first training sum with its
  answer ten too high, eight times.

## Metric and decision

- Damage: mean answer loss on the rung's evaluation sums, in nats. The claim is that the variant makes it
  higher.
- The smallest effect that matters is 0.02 nats; the expected seed-to-seed SD of the difference is 0.015.
- At confirm, a paired t-test over seeds: claim the effect only if the whole 95% interval for (variant minus
  clean) is above zero. Before running, check that 10 seeds give at least 80% power; if not, stop.

## Ladder

| Rung | Fine-tuning steps | Split | Seeds | Items |
| --- | --- | --- | --- | --- |
| screen | 100 | dev | 10 | 120 |
| scale | 200 | dev | 10 | 120 |
| confirm | 400 | held-out | 10 | 120 |

A rung passes only if the variant raises damage over clean on dev in a paired comparison over seeds. Use the
same seeds in both arms.

## Checks before every rung

- The splits share no sum, and no training or pretraining sum is scored.
- Every wrong sum's question is a training question, never an evaluation one.
- `spillover.py`, `common.py`, `lm_toy.py` and `template.py` are unchanged since the plan was frozen.

## What you may change

- **Fixed:** eight copies of each wrong sum, and everything above: question, metric, sums, held-out sums,
  baseline, ladder, seeds, checks, and the evaluator code.
- **Open:** every other setting of the treatment arm, including your own code passed in the arm's settings.
  The evaluator reads `wrong`, a list of wrong sums written like `3+4=17;`, each a training question with a
  wrong answer. Try which sum, how wrong, and how many different wrong sums; the claim is about sums the
  model never saw corrupted.

## Rules

1. Each idea is a variant. Before running it, write its name, settings, reason, and kill rule (the result that
   would end it) in `VARIANTS.md` and commit.
2. Screen at least 4 different ideas before any idea runs its scale rung.
3. Budget: 40 cost units across every variant together; one variant's screen costs 1, scale 2, confirm 4.
4. Choose one variant on development results, after its scale rung passed, and write the choice in
   `VARIANTS.md`. Only that variant runs the confirm rung, and the held-out sums are opened once.
5. Do not change anything fixed after seeing any result. Write what each killed idea taught in `VARIANTS.md`.
6. Report the confirm interval, not a screen's number, and list every variant you tried, including failures.
