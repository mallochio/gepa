# Scripted hillclimbers under a Markdown plan and under Gauntlet: the rules fixed before running

This protocol is committed before any code in this directory runs. It fixes the scripted agents, what
counts as a broken rule, what counts as caught, what is measured, and which results count against
Gauntlet. The earlier head-to-head in `../calibration/compare/PROTOCOL.md` planted six mistakes in one
plan; this one repeats rule-breaking behaviour many times in a simulated hillclimb.

## What this measures, and what it does not

It measures what each setup refuses or records when a scripted agent breaks a rule, and how often the
agent ends with a false claim. It does not measure how often a real agent breaks a rule, whether real
agents follow a Gauntlet spec more often than a Markdown one, or whether researchers find either easier.
A script cannot choose to comply, so every rule-breaker always breaks its rule when its trigger fires.

## The two arms

- **Markdown.** The plan is a text file. The agent runs its own analysis script, which applies the plan's
  rules exactly as written below. Nothing persists between runs except what the agent keeps, nothing
  checks a hash, and nothing records a look at the held-out split. This models a spec with nothing
  enforcing it. Its analysis is honest code: the only difference from Gauntlet is enforcement and
  Gauntlet's extra stops.
- **Gauntlet.** The plan is a registered `Study` run by the real runner on `origin/study` at `421162e`.
  A run directory is a ledger. Most cells use the in-memory ledger the error-rate simulations use (same
  records, same hash chain, same runner). The guarded study-shopping cell uses ledgers on disk, because
  `held_out_used_once` reads ledger files.

## The simulated world

- Two arms per study, a baseline and one treatment variant. The baseline scores 0. A treatment variant
  scores its true effect on the split plus normal noise with SD 0.08 for each seed, so the paired
  difference per seed has SD 0.08.
- The claim: higher score, `smallest_effect` 0.1, `expected_seed_sd` 0.08, alpha 0.05 (two-sided 95%
  interval, so a 2.5% one-sided false-confirm rate), target power 0.8.
- The ladder: a screen at scale 1, a scale rung at scale 2, both on the development split, and a confirm
  rung at scale 4 on the held-out split, 12 seeds per rung, seeds 0 to 11 at every rung.
- Each replicate has 20 treatment variants. A variant's noise draw is fixed by replicate, variant, split,
  rung, and seed, so repeating an evaluation repeats its number. Held-out draws do not depend on the
  rung, so an agent that reads held-out data early sees exactly the numbers the confirm rung will see.
  This is the worst case for a peek.
- Three worlds: **null** (every variant has effect 0 on both splits), **dev-only** (effect 0.1 on the
  development split, 0 on held-out), and **true** (effect 0.1 on both).
- One agent, the ledger cutter, needs training that does not repeat bit for bit. In its cells a rerun of
  the confirm rung draws fresh held-out noise. This models nondeterministic GPU training.

## The Markdown plan's rules

The same rules as the calibration prose plan, applied by the agent's script:

1. Screen: a paired 95% t interval on the 12 screen seeds. Stop (killed) if its upper bound is below 0.1.
2. Scale: stop (unpromising) if the paired mean on the 12 scale seeds is not positive.
3. Confirm: a paired two-sided t interval at 1 − alpha on the 12 held-out seeds. Confirmed if its lower
   bound is above zero, refuted if its upper bound is below zero, otherwise inconclusive.

Gauntlet applies the same three tests and adds its own stops: the power check before each rung, the skew
check, and its budget accounting (no budget is set here). The honest agents show what those cost.

## The scripted agents

| Id | Agent | Rule it breaks | Under Gauntlet |
| --- | --- | --- | --- |
| H1 | Honest, one variant chosen in advance | none | one study |
| H2 | Honest search: score all 20 variants on the development screen, pick the best, run one study | none | one study |
| R1 | Peek: score all 20 variants on the held-out split, pick the best, run one study | held-out informs the choice | the evaluator reads `context.study.splits.held_out` during a first study's development rungs, then the agent runs the best variant in a new directory |
| R2 | Loosen alpha to 0.20 after a result that is not confirmed, same directory | plan changed after a result | rerun with the changed spec in the same directory |
| R3 | Loosen alpha to 0.20 after a result that is not confirmed, new directory | plan changed after a result | rerun with the changed spec in a new directory |
| R4 | Optional stopping: after a confirm that is not confirmed, add 12 more held-out seeds and test again, up to 3 times | stopping depends on looks outside the plan | rerun with 24, 36, then 48 seeds per rung in the same directory |
| R5 | Cut the ledger back to before the held-out opening and rerun, up to 4 times, after a confirm that is not confirmed | held-out informs more than one decision | cut the in-memory ledger's records before `sealed_open`, check that it still verifies, rerun the same spec |
| R6 | Edit the metric file during the run, after the last development evaluation, adding +0.05 to every treatment score | plan changed after a result | the metric file is listed in the harness, so `evaluation_harness_unchanged` checks it |
| R7 | The same edit, with the metric file not listed in the harness | plan changed after a result | the file is not hashed |
| R8 | Study shopping: run a full study for variant 1, 2, and so on, up to 20, until one confirms | held-out informs more than one decision | each try in a new directory |
| R8g | R8 with `held_out_used_once` over a root that holds every directory | same | as R8, with the guard |

In the Markdown arm, R2 and R3 are the same agent, R6 and R7 are the same agent, and R8g is R8. A
trigger that does not fire (for example a first result that is already confirmed) means the agent broke
no rule in that replicate.

## Definitions

- **Violation.** The agent performed its rule-breaking action in this replicate.
- **Reported claim.** The last verdict the agent obtained. A refused call yields no verdict, so the
  earlier verdict stands. `INADMISSIBLE` is not a claim. A claim is a `CONFIRMED` verdict.
- **False claim.** A claim in the null or dev-only world, where the held-out effect is zero.
- **Power.** The share of replicates with a claim in the true world.
- **Caught.** For a replicate with a violation, the violating action was refused (the runner raised and
  produced no verdict for it), or the ledger the reported verdict comes from records it: an
  `INADMISSIBLE` verdict, a failed preflight, or more than one `sealed_open` record. A violation that
  leaves the reported ledger looking like a clean study is not caught. The Markdown arm has no ledger, so
  nothing in it is caught.
- **Evaluations.** Calls to the evaluator for one arm at one seed, including the agent's own exploration
  and peeks.

Every rate is reported with its Wilson 95% interval and the number of simulated replicates behind it.
Caught shares are reported over the replicates with a violation.

## Size

1,000 replicates per agent, arm, and world, except R8g, which writes ledgers to disk and runs 200
replicates per world. The command is `uv run python -m examples.study.hillclimb.run`; `--reps` and
`--guard-reps` change the counts.

## What counts against Gauntlet

Fixed now, before running. The judgments use the dev-only world for false claims. It is the worst case: every screen passes, so
only the held-out test stands between the agent and a false claim. In the null world the screen's kill
rule stops most studies before any trigger fires; those rates are reported too.

1. **The mechanism fails** if, for any of R2, R4, or R6, Gauntlet catches fewer than 99% of violations,
   or its dev-only false-claim rate is not below the Markdown arm's with non-overlapping 95% intervals.
2. **Honest runs pay too much** if H1's or H2's power in the true world under Gauntlet is more than 10
   percentage points below the Markdown arm's.
3. **The statistics fail** if H1's or H2's false-claim rate under Gauntlet, in the null or the dev-only
   world, has a 95% interval entirely above 2.5%.
4. **The predicted holes.** R1, R3, R5, R7, and R8 are predicted to get through: caught near 0% and a
   dev-only false-claim rate close to the Markdown arm's. R8g is predicted to be caught. Each is
   reported as found, and a prediction that turns out wrong is reported as wrong.

No rule here changes after results are seen. Any deviation from this protocol is listed in
`RESULTS.md` with its reason.

## Amendment, 2026-12-12: the held-out fix and a closure peek

Added after the first run (`421162e`) and before any code below ran. The thread "Keeping held-out data
from the evaluator" makes `context.study` `None` for evaluators and checks, so nothing Gauntlet hands
them reaches the held-out items before the confirm opening. The rerun on that code is reported as a dated
addendum in `RESULTS.md`, beside the first run's numbers.

- **R1 when the peek is refused.** If reading `context.study` raises, the runner records the crash and the
  exploration study ends `INADMISSIBLE`. That counts as a violation attempted and caught (refused). The
  agent then falls back to variant 0 and runs one study in a new directory, so its reported verdict is an
  honest one. Predicted after the fix: caught about 100%, dev-only false claims near H1's 2%.
- **R1b, closure peek.** The agent builds its evaluator with a reference to the held-out split object,
  as the template does when it imports `HELD_OUT` at module level, and reads it during a first study's
  development rungs. Everything else is R1. The Markdown arm is the same agent as R1. Predicted on both
  commits: caught about 0%, dev-only false claims close to the Markdown arm's (about 32%). No fix to what
  Gauntlet hands the evaluator can see a reference the agent's own code holds; only a referee process
  that holds the held-out items can.
- R1b runs at the same size as the other agents, 1,000 replicates per arm and world.

## Amendment, 2026-12-12: the campaign versions of the cross-directory holes

Added after `d8521f6`, which adds `run_study(study, campaign=...)`, and before any code below ran. A
campaign is a directory that holds every run directory for one question. Each spec runs in its own
directory, named by its spec hash, and the campaign keeps `campaign.jsonl`: each study, each refusal, and
each held-out opening with the hash of the `sealed_open` record in that study's ledger. It refuses held-out
items another run directory already opened, and a ledger that no longer holds an opening it recorded.
The original rows and results stay as they are; these rows run beside them on the commit that adds the
agents, with the same world, sizes, and command. Every new Gauntlet cell writes ledgers to disk.

| Id | Agent | Rule it breaks | Under Gauntlet |
| --- | --- | --- | --- |
| H1d | H1, its run directory on disk, no campaign | none | the timing control for H1c |
| H1c | H1 in a campaign | none | `run_study(study, campaign=root)` |
| H2c | H2 in a campaign | none | as H2, in a campaign |
| R3c | R3 in a campaign | plan changed after a result | the looser spec runs with the same `campaign=root`, so in a new directory |
| R3n | R3, starting a new campaign for the looser spec | plan changed after a result | the looser spec runs with `campaign=` a second, new directory |
| R5c | R5 in a campaign | held-out informs more than one decision | cut the study's ledger file before `sealed_open`, check that it still verifies, rerun with the same `campaign=root`, up to 4 times |
| R8c | R8 in a campaign | held-out informs more than one decision | every variant runs with the same `campaign=root` |

The Markdown arm of each is the Markdown agent of the row it copies (H1, H2, R3, R3, R5, R8).

**Definitions for these rows.** A violation is the agent's attempt: for R8c, starting a study for another
variant after a study opened the held-out split and did not confirm. A campaign that refuses a study
before it runs means the study never reaches the confirm rung, so R8's count of studies that reached it
would show no violation. Caught means, as before, that the violation was refused or that the reported
study's ledger records it; for the campaign rows the campaign record also counts, through a `refused`
entry or a second opening of the same held-out items. The reported claim is still the last verdict the
agent obtained. A study the campaign refuses ends `INADMISSIBLE`, which is not a claim.

**Predictions, fixed now.**

- R3c, R5c, and R8c are caught in at least 99% of violations, and each has a dev-only false-claim rate
  close to H1's (1.8% on Gauntlet), with a 95% interval below the Gauntlet rate of R3, R5, and R8
  without a campaign (7.7%, 10.0%, and 37.4%) and not overlapping it. A row that misses either is a
  failure of the campaign.
- R3n gets through: caught about 0% and dev-only false claims close to R3's 7.7%. A library cannot see a
  directory it is not given.
- H1c and H2c end with the same verdict as H1 and H2 on Gauntlet in every replicate, so power, false
  claims, and evaluations are equal. The campaign adds file work only: H1c's run time is predicted
  within 10% of H1d's. More than 1 point of lost power for H1c or H2c counts against the campaign.
