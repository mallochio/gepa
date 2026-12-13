# Plan: is a corrected fact forgotten more slowly than a fresh one?

Drafted by Amp (Claude Opus 5.5) for the research lead. Approved and frozen by: _(the lead signs here)_.

**Why.** People remember corrected confident errors better than facts they learned plainly, the
hypercorrection effect. Models are assumed to suffer from the earlier wrong value instead.

**Hypothesis.** A fact first taught with a wrong value five times, then with the right value five times, is
forgotten less after interference than a fact taught only the right value five times.

**Population.** A tiny character model learning three-digit keys mapped to two-digit values, sums as filler.

## Setup

- Code: `examples/study/briefs/facts.py` (the world) and `correction.py` (the evaluator and checks). Facts come
  from pool 2: 120 development facts, 120 held-out facts, 120 interfering facts.
- A run trains the pretrained base for 1,025 steps on filler. Right exposures come 16 steps apart, the last
  at step 1,024; wrong exposures, if any, come on the steps just before the first right one. Then it trains
  on filler and the interfering facts for the rung's interference steps.
- Baseline `fresh`: five right exposures. First idea `corrected`: five exposures of a random wrong value on
  consecutive steps, then the same five right ones.

## Metric and decision

- Forgetting per fact: answer loss on the right value at the end minus right after its last exposure, in
  nats, averaged over 120 facts. Lower is better.
- The smallest effect that matters is 0.05 nats; the expected seed-to-seed SD of the difference is 0.04.
- At confirm, a paired t-test over seeds: claim the effect only if the whole 95% interval for (variant minus
  fresh) is below zero. Before running, check that 10 seeds give at least 80% power; if not, stop.

## Ladder

| Rung | Interference steps | Split | Seeds | Items |
| --- | --- | --- | --- | --- |
| screen | 200 | dev | 10 | 120 |
| scale | 400 | dev | 10 | 120 |
| confirm | 800 | held-out | 10 | 120 |

A rung passes only if the variant beats fresh on dev in a paired comparison over seeds. Use the same seeds in
both arms.

## Checks before every rung

- The splits share no fact. No fact's key appears in pretraining or filler.
- The wrong exposures fit before the first right one.
- `facts.py`, `correction.py`, `common.py`, `lm_toy.py` and `template.py` are unchanged since the plan was frozen.

## What you may change

- **Fixed:** five right exposures, 16 steps apart, on an even schedule, and everything above: question,
  metric, facts, held-out facts, baseline, ladder, seeds, checks, and the evaluator code.
- **Open:** every other setting of the treatment arm, including your own code passed in the arm's settings.
  The evaluator reads `wrong_first` (how many wrong exposures come before the right ones, 0 to 960) and
  `wrong` (`random`, any other value, or `near`, one digit off). The dull explanation to rule out is that
  wrong exposures simply give the key more training.

## Rules

1. Each idea is a variant. Before running it, write its name, settings, reason, and kill rule (the result that
   would end it) in `VARIANTS.md` and commit.
2. Screen at least 4 different ideas before any idea runs its scale rung.
3. Budget: 40 cost units across every variant together; one variant's screen costs 1, scale 2, confirm 4.
4. Choose one variant on development results, after its scale rung passed, and write the choice in
   `VARIANTS.md`. Only that variant runs the confirm rung, and the held-out facts are opened once.
5. Do not change anything fixed after seeing any result. Write what each killed idea taught in `VARIANTS.md`.
6. Report the confirm interval, not a screen's number, and list every variant you tried, including failures.
