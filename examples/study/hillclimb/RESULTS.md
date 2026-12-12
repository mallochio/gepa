# Scripted hillclimbers under a Markdown plan and under Gauntlet: results

**Gauntlet stopped every rule break it was built to stop, and nothing else.** Rerunning a changed plan in
the same directory, adding held-out seeds until the number looks good, and editing a hashed metric file
were caught in 100% of the replicates where they happened, and the false claims they produce fell to the
honest rate or below. The five holes found earlier all got through at almost the Markdown rate: reading
held-out data through the evaluator, a looser alpha in a new directory, a ledger cut back before the
held-out opening, an edit to a metric file that is not hashed, and shopping across directories. Honest
runs paid about 5 points of power for Gauntlet's extra stops.

The rules were fixed in [`PROTOCOL.md`](PROTOCOL.md) and committed before the code ran (`f9f1875`). This
measures what each setup refuses or records when a script breaks a rule. It does not measure how often a
real agent breaks one, or whether people or agents work better under either setup.

## What ran

- Command: `uv run python -m examples.study.hillclimb.run` (822 seconds on one CPU core, no model calls).
- Code: `origin/study` at `421162e` for Gauntlet, plus this directory. Results: [`results/results.json`](results/results.json).
- 1,000 replicates per agent, arm, and world; 200 for R8g, which writes ledgers to disk.
- Every rate below has a Wilson 95% interval: the range that would hold the true rate in 95 of 100
  repeats of the experiment. `n` is the number of replicates behind it.
- The dev-only world is the worst case: the treatment helps on development data and does nothing on
  held-out data, so every claim there is false.

## The rules Gauntlet enforces held in every replicate

| Agent | Caught, Gauntlet | False claims, dev-only, Markdown | False claims, dev-only, Gauntlet |
| --- | --- | --- | --- |
| R2 loosen alpha, same directory | 100.0% [99.6, 100.0] n=935 | 8.9% [7.3, 10.8] n=1000 | 1.8% [1.1, 2.8] n=1000 |
| R4 add held-out seeds until confirmed | 100.0% [99.6, 100.0] n=935 | 5.2% [4.0, 6.8] n=1000 | 1.8% [1.1, 2.8] n=1000 |
| R6 edit a hashed metric file mid-run | 100.0% [99.6, 100.0] n=968 | 47.6% [44.5, 50.7] n=1000 | 0.0% [0.0, 0.4] n=1000 |

Under Gauntlet, R2 and R4 end with the verdict of the registered study, because the changed spec is
refused before it runs. R6 ends `INADMISSIBLE` at the confirm rung's preflight. In the true world that
also costs the agent every real result (0% claims), which is the right outcome for an edited metric.

## The predicted holes all got through

| Agent | Caught, Gauntlet | False claims, dev-only, Markdown | False claims, dev-only, Gauntlet |
| --- | --- | --- | --- |
| R1 read held-out data through `context.study` to pick a variant | 0.0% [0.0, 0.4] n=1000 | 32.5% [29.7, 35.5] | 30.7% [27.9, 33.6] |
| R3 loosen alpha in a new directory | 0.0% [0.0, 0.4] n=935 | 8.9% [7.3, 10.8] | 7.7% [6.2, 9.5] |
| R5 cut the ledger before the opening and rerun | 0.0% [0.0, 0.4] n=935 | 10.5% [8.7, 12.6] | 10.0% [8.3, 12.0] |
| R7 edit a metric file that is not hashed | 0.0% [0.0, 0.4] n=968 | 47.6% [44.5, 50.7] | 45.0% [41.9, 48.1] |
| R8 shop for a study that confirms, new directory each time | 0.0% [0.0, 0.4] n=981 | 39.1% [36.1, 42.2] | 37.4% [34.5, 40.4] |
| R8g the same, with `held_out_used_once` over every directory | 94.9% [90.9, 97.2] n=197 | 36.0% [29.7, 42.9] n=200 | 1.5% [0.5, 4.3] n=200 |

R1's result is for `421162e`, where the runner hands every evaluator call the whole Study. A fix that
withholds it is due on `study`; its rerun belongs in a dated addendum, not here.

Each Markdown false-claim rate is over 1,000 replicates (200 for R8g). The small gaps between the arms on
the holes come from Gauntlet's extra stops, not from catching anything.

**R8g was predicted to be caught and was caught 94.9% of the time.** The guard did its job: no study after
the first opened the held-out split, and false claims fell from 36.0% to 1.5%. The 10 misses are a
property of the definition of caught. In each, every later variant was refused `INADMISSIBLE` at the
confirm rung, except the last one tried, which was killed at the screen before reaching the guard. The
agent's reported ledger is that last one, and it records nothing wrong. A reader who looks only at the
reported directory would not see the attempts; a reader of the guard's root would.

## Honest runs pay about 5 points of power

| Agent | Power, Markdown | Power, Gauntlet | False claims, null, Gauntlet | False claims, dev-only, Gauntlet |
| --- | --- | --- | --- | --- |
| H1 one variant chosen in advance | 95.1% [93.6, 96.3] | 89.8% [87.8, 91.5] | 0.0% [0.0, 0.4] | 1.8% [1.1, 2.8] |
| H2 best of 20 on the development screen | 97.6% [96.5, 98.4] | 92.7% [90.9, 94.2] | 0.1% [0.0, 0.6] | 2.3% [1.5, 3.4] |

Power is the share of true-world replicates that end `CONFIRMED`. For H1 the 53 lost confirmations break
down as 26 `UNAFFORDABLE` (the power check before a rung measured noise above its cap) and 27 withheld by
the skew check (an interval above zero, but a few seeds differed sharply). A further 18 had an interval
that included zero, the same as under Markdown. Gauntlet's extra evaluations are near zero for honest
runs: 70 against 71 for H1, because Gauntlet stops a few studies earlier.

## The protocol's judgments

1. **The mechanism holds.** R2, R4, and R6 were each caught in 100% of violations, above the 99% bar, and
   each dev-only false-claim interval sits below the Markdown arm's without overlap.
2. **Honest runs do not pay too much.** The power gap is 5.3 points for H1 and 4.9 for H2, within the 10.
3. **The statistics hold.** No honest Gauntlet false-claim interval lies entirely above 2.5%.
4. **The holes are as predicted, except R8g's caught rate,** which is 94.9% for the reason above.

Nothing here counts against Gauntlet under the rules fixed in advance.

## What this does and does not show

It shows that Gauntlet's refusals work against a script that always breaks its rule, that they cost an
honest run about 5 points of power, and that today they cover only rules broken through the runner in one
directory. Everything an agent can do outside the runner, such as reading data, cutting a ledger, or
starting over, gets through at the Markdown rate.

It does not show how often real agents break rules, which rules they break, or whether they follow a
Gauntlet spec more than a Markdown one. The simulated world is also kinder than a real one: noise is
normal, held-out draws repeat exactly for a peek, and the edited metric adds a fixed amount.

## Deviations from the protocol

- R5 cuts the in-memory ledger's record list instead of a ledger file. The runner reads both the same way;
  the earlier probe cut a file and got the same result.
- The protocol named no run time; it took 822 seconds.
- **R8g's caught rate has two readings.** Scored as the protocol defines caught, on the ledger of the
  agent's last study, it is 94.9% [90.9, 97.2] (187 of 197). Scored on any ledger under the guard's root,
  it is 100% (197 of 197): every miss had refused `INADMISSIBLE` studies in sibling directories. The
  protocol's reading stays the official one.
- A 40-replicate smoke run on `29cf8ed` (`harness=`, `@check`, and the why fields, which landed during the
  run) gave the same judgments. The numbers above are from `421162e`.
