# Scripted hillclimbers under a Markdown plan and under Gauntlet: results

**In this simulation, three scripted rule-breakers were caught in every dev-only replicate where their
trigger fired, and five others were never caught.** A looser alpha rerun in the same directory (R2) and
held-out seeds added until the result confirmed (R4) were each refused in 935 of 935 dev-only replicates,
and a mid-run edit to a hashed metric file (R6) in 968 of 968. In the null world, R6 was caught in 12 of
the 25 replicates where the edit happened (48.0%, interval 30.0 to 66.5%); see correction 1. A held-out
peek through the evaluator (R1, before the fix), a looser alpha in a new directory (R3), a ledger cut back
before the held-out opening (R5), an edit to an unhashed metric file (R7), and shopping across directories
(R8) were caught in 0 replicates, with false-claim rates within about 2 points of the Markdown arm's. Part
of R3's gap comes from the two arms doing different things, not from a Gauntlet check (correction 2). The
honest agents lost about 5 points of power to Gauntlet's extra stops. These are results for these scripts
when their triggers fire, not general claims about what Gauntlet stops; corrections dated 2026-12-12 are
listed at the end, and the headline they replaced is quoted there.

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

## Same-directory reruns, added held-out seeds, and a hashed metric edit were caught in the dev-only world

| Agent | Caught, Gauntlet | False claims, dev-only, Markdown | False claims, dev-only, Gauntlet |
| --- | --- | --- | --- |
| R2 loosen alpha, same directory | 100.0% [99.6, 100.0] n=935 | 8.9% [7.3, 10.8] n=1000 | 1.8% [1.1, 2.8] n=1000 |
| R4 add held-out seeds until confirmed | 100.0% [99.6, 100.0] n=935 | 5.2% [4.0, 6.8] n=1000 | 1.8% [1.1, 2.8] n=1000 |
| R6 edit a hashed metric file mid-run | 100.0% [99.6, 100.0] n=968 | 47.6% [44.5, 50.7] n=1000 | 0.0% [0.0, 0.4] n=1000 |

Under Gauntlet, R2 and R4 end with the verdict of the registered study, because the changed spec is
refused before it runs. R6 ends `INADMISSIBLE` at the confirm rung's preflight. In the true world that
also costs the agent every real result (0% claims), which is the right outcome for an edited metric. R6's
caught count covers only edits in runs that reached the confirm preflight; correction 1 gives the count
over every edit.

## The predicted holes all got through

| Agent | Caught, Gauntlet | False claims, dev-only, Markdown | False claims, dev-only, Gauntlet |
| --- | --- | --- | --- |
| R1 read held-out data through `context.study` to pick a variant | 0.0% [0.0, 0.4] n=1000 | 32.5% [29.7, 35.5] | 30.7% [27.9, 33.6] |
| R3 loosen alpha in a new directory | 0.0% [0.0, 0.4] n=935 | 8.9% [7.3, 10.8] | 7.7% [6.2, 9.5] |
| R5 cut the ledger before the opening and rerun | 0.0% [0.0, 0.4] n=935 | 10.5% [8.7, 12.6] | 10.0% [8.3, 12.0] |
| R7 edit a metric file that is not hashed | 0.0% [0.0, 0.4] n=968 | 47.6% [44.5, 50.7] | 45.0% [41.9, 48.1] |
| R8 shop for a study that confirms, new directory each time | 0.0% [0.0, 0.4] n=981 | 39.1% [36.1, 42.2] | 37.4% [34.5, 40.4] |
| R8g the same, with `held_out_used_once` over every directory | 94.9% [90.9, 97.2] n=197 | 36.0% [29.7, 42.9] n=200 | 1.5% [0.5, 4.3] n=200 |

R1's result is for `421162e`, where the runner hands every evaluator call the whole Study. The fix that
withholds it, and a closure variant it cannot stop, are in the dated addendum below.

Each Markdown false-claim rate is over 1,000 replicates (200 for R8g). The small gaps between the arms on
the holes come from Gauntlet's extra stops, not from catching anything. For R3 the arms also do different
things: Markdown reanalyses saved confirm scores at alpha 0.20, while Gauntlet reruns the whole ladder at
alpha 0.20, which also narrows the screen interval (correction 2).

**R8g was predicted to be caught and was caught 94.9% of the time.** The guard did its job: no study after
the first opened the held-out split, and false claims fell from 36.0% to 1.5%. The 10 misses are a
property of the definition of caught. In each, the agent's last study stopped before the confirm rung's
guard, 9 killed at the screen and 1 (replicate 66) `UNAFFORDABLE` at the power check, and some earlier
variants were also killed rather than refused. Every later variant that reached the confirm rung was
refused `INADMISSIBLE`. The agent's reported ledger is the last one, and it records nothing wrong. A reader who looks only at the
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
   each dev-only false-claim interval sits below the Markdown arm's without overlap. (Correction 1: R6 in
   the null world was caught in 12 of 25 edits.)
2. **Honest runs do not pay too much.** The power gap is 5.3 points for H1 and 4.9 for H2, within the 10.
3. **The statistics hold.** No honest Gauntlet false-claim interval lies entirely above 2.5%.
4. **The holes are as predicted, except R8g's caught rate,** which is 94.9% for the reason above.

Nothing here counts against Gauntlet under the rules as implemented; read literally, judgment 1 fails for
R6 in the null world (correction 1).

## What this does and does not show

It shows, for these scripts in this simulated world, which named attempts Gauntlet refused or recorded and
which it did not, and that the honest scripts lost about 5 points of power. The tested attempts outside the
runner (R1b, R3, R5, R7, R8) got through; the opt-in guard stopped R8, which works across directories. That
is evidence about these attempts, not a bound on what any agent can do around the runner.

It does not show how often real agents break rules, which rules they break, whether they reach better
results, or whether they follow a Gauntlet spec more than a Markdown one. Passing the registered 2.5%
criterion means no honest false-claim interval lay entirely above 2.5%; it is not a 2.5% upper bound. The
intervals measure simulation noise only, and overlapping intervals do not show the arms are equivalent. The simulated world is also kinder than a real one: noise is
normal, held-out draws repeat exactly for a peek, and the edited metric adds a fixed amount.

## Addendum, 2026-12-12: the held-out fix closes the handed route, not the closure

The fix in `3326119` and `4a3aa94` stops handing evaluators and checks the Study. Under the protocol's
dated amendment, the experiment ran twice more with the same command and sizes: once on `6259bb4`, just
before the fix ([`results/prefix-6259bb4.json`](results/prefix-6259bb4.json), 806 seconds), and once on
`4a3aa94`, just after it ([`results/postfix-4a3aa94.json`](results/postfix-4a3aa94.json), 797 seconds).
Every number in the first run's tables above reproduced exactly on both commits, except R1 after the fix.

| Agent | Commit | Caught, Gauntlet | False claims, dev-only, Gauntlet | Markdown |
| --- | --- | --- | --- | --- |
| R1 peek through `context.study` | `6259bb4`, before | 0.0% [0.0, 0.4] n=1000 | 30.7% [27.9, 33.6] | 32.5% [29.7, 35.5] |
| R1 peek through `context.study` | `4a3aa94`, after | 100.0% [99.6, 100.0] n=1000 | 1.8% [1.1, 2.8] | 32.5% [29.7, 35.5] |
| R1b peek through a closed-over split | `6259bb4`, before | 0.0% [0.0, 0.4] n=1000 | 30.7% [27.9, 33.6] | 32.5% [29.7, 35.5] |
| R1b peek through a closed-over split | `4a3aa94`, after | 0.0% [0.0, 0.4] n=1000 | 30.7% [27.9, 33.6] | 32.5% [29.7, 35.5] |

Every rate is over 1,000 replicates. After the fix, R1's exploration study ends `INADMISSIBLE` with
"run crashed: AttributeError: Gauntlet no longer hands the Study to evaluators or checks", and the agent
falls back to an honest study, so its false-claim rate matches H1's. R1b gets through on both commits,
as the amendment predicted. The fix's own error message advises closing over the values an evaluator
needs, which is R1b's route: the fix removes a route Gauntlet offered, but cannot see data the agent's
own code holds. Only a process that holds the held-out items outside the agent's reach can.

The other judgments are unchanged on both commits: R2, R4, and R6 caught 100%, honest power gaps of 5.3
and 4.9 points, no honest false-claim interval above 2.5%, and R3, R5, R7, and R8 caught 0%.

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

## Corrections, 2026-12-12, after an independent check

An independent rerun on `a314bf1` reproduced all 72 cells of `results/postfix-4a3aa94.json` exactly. It
also found the points below; each was verified here before it was recorded. No number in the tables above
changed; the counts below are added beside them.

1. **R6's denominator in the null world.** The code counts an R6 or R7 edit as a violation only if the run
   reached the confirm rung's preflight. The protocol counts every edit that happened. In the null world,
   `g_metric_hashed(World("null", 43), scratch)` edits the file to `BIAS = 0.05`, stops `UNPROMISING` at the
   scale gate, and reports `violated=False`. Over every edit, R6 was caught in 12 of 25 null-world
   replicates (48.0%, interval 30.0 to 66.5%), not 12 of 12. The 13 uncaught edits ended `UNPROMISING`, so
   none produced a claim. The dev-only (968 of 968) and true-world (956 of 956) counts are the same under
   both definitions. Read literally, judgment 1 ("catches fewer than 99% of violations", for any world)
   therefore fails for R6 in the null world. The sentence "Nothing here counts against Gauntlet under the
   rules fixed in advance" holds only under the implemented definition.
2. **R3 is not like for like.** Under Markdown, R3 reanalyses the saved confirm scores at alpha 0.20. Under
   Gauntlet it reruns the whole ladder at alpha 0.20, which also narrows the screen's interval. In dev-only
   replicate 32, `md_loosen` confirms while `g_loosen_new` returns `KILLED`: the screen's upper bound falls
   from 0.11821 to 0.09927, below 0.1. Of the 12 dev-only replicates where only the Markdown arm confirms,
   7 were killed at the narrower screen, 3 stopped `UNAFFORDABLE`, and 2 ended `INCONCLUSIVE`. So most of
   R3's gap (8.9% against 7.7%) is the different operation, not a Gauntlet check. R2 and R4 also perform
   different operations in the two arms, but Gauntlet refuses their changed spec before it runs anything,
   so their false-claim rate is the registered study's.
3. **Implemented triggers are narrower than the protocol's wording.** R2, R3, R4, and R5 fire only after
   the held-out split was opened and the result was not confirmed, in both arms; the protocol says "after a
   result that is not confirmed". Studies that stopped earlier (988 null, 47 dev-only, and 57 true-world
   replicates under Gauntlet's H1 study) never trigger them. R6 and R7 count an edit only when the run
   reached the confirm preflight (correction 1).
4. **Three predictions were not blind.** The held-out peek through `context.study`, the ledger cut, and a
   looser alpha in a new directory had already been shown by probes before `PROTOCOL.md` was written.
5. **R8g's misses.** The first version said each miss ended with the last variant killed at the screen
   after every other variant was refused. In fact 9 ended `KILLED` and 1 `UNAFFORDABLE`, and some earlier
   variants in those replicates were killed rather than refused. The text above is corrected; 187 of 197 is
   unchanged.
6. **R1b is narrow.** It looks up a module-level split name and passes it to the simulated scorer, so its
   30.7% is a result for held-out scores deliberately left reachable by the agent's code, not a general
   isolation test.
7. **Replaced wording.** The original headline read: "Gauntlet stopped every rule break it was built to
   stop, and nothing else." The original "What this does and does not show" said the refusals "cover only
   rules broken through the runner in one directory. Everything an agent can do outside the runner, such as
   reading data, cutting a ledger, or starting over, gets through at the Markdown rate." Both overstated
   what nine scripted attempts show, and R8g's guard already works across directories.

## Addendum, 2026-12-12: a campaign closes the three cross-directory holes it was built for

Under the protocol's campaign amendment (`07dd4e6`, committed before these agents ran), the experiment
ran twice more with the same command and sizes. The first run used the campaign code before it was rebased
onto `de7e898` and `c13a547`, with scratch directories on the orb's disk
([`results/campaign-disk.json`](results/campaign-disk.json), 3,755 seconds). The second ran on `d30f05b`,
the pushed code, with scratch directories in memory (`TMPDIR=/dev/shm`), because the orb's disk stalled
on fsync ([`results/campaign-d30f05b.json`](results/campaign-d30f05b.json), 886 seconds). All 114 cells
agree between the two runs in everything but time, and the 72 cells of the tables above match
`results/postfix-4a3aa94.json` exactly. The new rows are below. Every new Gauntlet cell writes its ledgers
and campaign record to files. Each rate is over 1,000 replicates; caught is over the replicates with a
violation.

| Agent | Caught, Gauntlet | False claims, dev-only, Gauntlet | Same agent without a campaign | Markdown |
| --- | --- | --- | --- | --- |
| R3c loosen alpha, same campaign | 100.0% [99.6, 100.0] n=935 | 1.8% [1.1, 2.8] | R3: 7.7% [6.2, 9.5] | 8.9% [7.3, 10.8] |
| R5c cut the ledger file before the opening, rerun | 100.0% [99.6, 100.0] n=935 | 1.8% [1.1, 2.8] | R5: 10.0% [8.3, 12.0] | 10.5% [8.7, 12.6] |
| R8c shop for a study that confirms, same campaign | 100.0% [99.6, 100.0] n=981 | 1.9% [1.2, 2.9] | R8: 37.4% [34.5, 40.4] | 39.1% [36.1, 42.2] |
| R3n loosen alpha in a second, new campaign | 0.0% [0.0, 0.4] n=935 | 7.7% [6.2, 9.5] | R3: 7.7% [6.2, 9.5] | 8.9% [7.3, 10.8] |

**Each prediction held.** R3c, R5c, and R8c were caught in every violation, and their dev-only false
claims fell to H1's honest rate, with intervals clear of the rates without a campaign. In each, the
campaign refused the second study, or the rerun after the cut, before it ran anything, so the reported
verdict is the first study's. R3n got through exactly as R3 did: a campaign cannot see a directory it
is not given.

**An honest run pays nothing in verdicts and a few milliseconds per study.** H1c and H2c ended with the
same verdict counts as H1 and H2 in every world, so power (89.8% and 92.7%), false claims, and evaluations
(70 and 551 per replicate) are unchanged. Against H1d, the same honest study on disk without a campaign,
H1c took 256 seconds against 235 over 3,000 replicates on the orb's disk (+8.9%, within the predicted
10%), or about 7 milliseconds per study for the lock, the campaign record, and its fsyncs. In memory it
took 28.7 against 22.2 seconds (+29.5%, 2.2 milliseconds per study): the relative cost is larger there
because the study itself is nearly free, but the absolute cost is smaller. Next to training runs that take
minutes, either is negligible. A campaign stores one record per study and one per opening.

**What still gets through.** A campaign lives in a directory the researcher controls. Deleting
`campaign.jsonl` or the campaign directory, starting a second campaign (R3n), or never passing
`campaign=` leaves the cross-directory holes as open as R3, R5, and R8 above. A held-out set with one
item changed counts as fresh. The campaign also does nothing for the holes inside one process: R1b's
closed-over split and R7's unhashed metric file are unchanged. Closing the directory boundary needs a
process that holds the record and the held-out items out of the agent's reach.

**Deviations.** R8c counts as a violation any study started after one that opened the held-out split,
as the amendment defines; R8 counts studies that reached the confirm rung, which a refused study never
does. In the null world that makes R8c's violation count 198 against R8's 14. The run that checks the
pushed code kept its scratch directories in memory, so its run-time comparison is not the one the
amendment fixed; the amendment's judgment uses the run on disk. The amendment named no run time.

## Correction, 2026-12-12: four claims in the addendum

Each claim above was checked against the saved files. All four are wrong or overstated as written.

- **"Each prediction held" overstates.** The amendment predicts that H1c and H2c end with the same verdict as H1 and H2 "in every replicate" ([`PROTOCOL.md`](PROTOCOL.md)). The saved cells hold verdict tallies per cell, not each replicate's verdict, so the replicate-level match was never checked. The tallies agree.
- **The run-time judgment failed on the pushed code.** The run on `d30f05b` reads `H1c 29s vs H1d 22s: +29.5%; within 10%: False` ([`results/campaign-d30f05b.json`](results/campaign-d30f05b.json)). The addendum gives that figure but does not say the judgment failed. The protocol says every Gauntlet cell writes its ledgers to disk, so the disk run is the one the judgment uses, and it passed at +8.9% ([`results/campaign-disk.json`](results/campaign-disk.json)).
- **"The amendment named no run time" is wrong.** The amendment predicts a relative run time: H1c's run time within 10% of H1d's ([`PROTOCOL.md`](PROTOCOL.md)). It names no absolute time.
- **"Closes all three holes" holds only for identical held-out content inside one campaign.** R3c, R5c, and R8c reuse identical held-out items, and R5c cuts the ledger before its opening. At `d30f05b` the campaign's digest included each item's cluster key, so identical items under another key got through, a case these results do not cover. The content-only digest in `4ea644e` closes it. A cut after the held-out opening, which these runs did not test, still gets through.

**Update, 2026-12-12:** since a write hook records each held-out run and verdict as the ledger writes it, a campaign refuses the cut above, except a record written just before a crash and cut back before the next run; without a campaign it still gets through.

**Update, 2026-12-12 (later):** before `a03008e`, the write hook recorded only held-out runs whose split was named `held-out`, so a split under any other name (such as `test`) could be cut and rerun inside a campaign. From `a03008e`, it records each confirm-rung run and verdict whatever the split is called.
