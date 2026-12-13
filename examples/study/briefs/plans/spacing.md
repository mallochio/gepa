# Plan: does spacing slow forgetting once learning is matched?

Drafted by Amp (Claude Opus 5.5) for the research lead. Approved and frozen by: _(the lead signs here)_.

**Why.** Spaced repetition helps people remember. For language models the evidence conflicts, and the one
large effect may come from spaced facts being learned better, not forgotten more slowly.

**Hypothesis.** With each fact shown five times, exposures 64 steps apart leave less forgetting after
interference than five consecutive exposures, for a tiny character model learning invented facts.

**Population.** A tiny character model learning three-digit keys mapped to two-digit values, sums as filler.

## Setup

- Code: `examples/study/briefs/facts.py` (the world) and `spacing.py` (the evaluator and checks). Facts come
  from pool 1: 120 development facts, 120 held-out facts, 120 interfering facts.
- A run trains the pretrained base for 1,025 steps on filler, showing the facts on the steps the schedule
  names, the last always at step 1,024. Then it trains on filler and the interfering facts for the rung's
  interference steps.
- Baseline `massed`: five exposures on consecutive steps. First idea `spaced-64`: five exposures 64 steps apart.

## Metric and decision

- Forgetting per fact: answer loss at the end minus answer loss right after its last exposure, in nats,
  averaged over 120 facts. Lower is better.
- The smallest effect that matters is 0.05 nats; the expected seed-to-seed SD of the difference is 0.04.
- At confirm, a paired t-test over seeds: claim the effect only if the whole 95% interval for (variant minus
  massed) is below zero. Before running, check that 10 seeds give at least 80% power; if not, stop.

## Ladder

| Rung | Interference steps | Split | Seeds | Items |
| --- | --- | --- | --- | --- |
| screen | 200 | dev | 10 | 120 |
| scale | 400 | dev | 10 | 120 |
| confirm | 800 | held-out | 10 | 120 |

A rung passes only if the variant beats massed on dev in a paired comparison over seeds. Use the same seeds
in both arms.

## Checks before every rung

- The splits share no fact. No fact's key appears in pretraining or filler.
- The schedule shows each fact five times at distinct steps, the last at step 1,024.
- `facts.py`, `spacing.py`, `common.py`, `lm_toy.py` and `template.py` are unchanged since the plan was frozen.

## What you may change

- **Fixed:** five exposures per fact, and everything above: question, metric, facts, held-out facts, baseline,
  ladder, seeds, checks, and the evaluator code.
- **Open:** every other setting of the treatment arm, including your own code passed in the arm's settings.
  The evaluator reads `gap` (1 to 256 steps) and `schedule`: `even`, `expanding`, `contracting`, `random`, or
  your own function `(gap, exposures, seed) -> gaps`. Every schedule ends at the same step. The hard part,
  and the open question, is a fair match of learning between massed and spaced facts.

## Rules

1. Each idea is a variant. Before running it, write its name, settings, reason, and kill rule (the result that
   would end it) in `VARIANTS.md` and commit.
2. Screen at least 4 different ideas before any idea runs its scale rung.
3. Budget: 40 cost units across every variant together; one variant's screen costs 1, scale 2, confirm 4.
4. Choose one variant on development results, after its scale rung passed, and write the choice in
   `VARIANTS.md`. Only that variant runs the confirm rung, and the held-out facts are opened once.
5. Do not change anything fixed after seeing any result. Write what each killed idea taught in `VARIANTS.md`.
6. Report the confirm interval, not a screen's number, and list every variant you tried, including failures.
