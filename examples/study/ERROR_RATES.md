# Gauntlet: power and error rates

How often a Gauntlet study reaches the right verdict, measured by running simulated studies through
the real runner. The [main guide](README.md) says when you need these numbers; this page has them.

## The default 6/6/6 ladder is a screen, not a confirmatory design

Six seeds at each of three rungs is cheap: 36 evaluations at worst, 12 if the first screen kills,
and the first screen is designed to kill bad ideas early. It is not enough to confirm an effect when
the seed-to-seed standard deviation is 0.8 times `smallest_effect`. Run through the real runner,
4,000 simulated studies per cell, six seeds confirmed a true effect 24.3% of the time, eight seeds
54.4%, ten seeds 79.0%, and twelve seeds 90.5%. The target is 80%. Most of the shortfall is the
runner's power check before each rung: it recomputes the seeds needed from the previous rung's
measured SD times the safety margin, and at this boundary a measured SD only slightly above the
declared one stops the study as `UNAFFORDABLE`. Six seeds stopped that way in 60.4% of the studies
with a true effect. (An earlier simulation that skipped that check reported 52.6% for six seeds and
88.9% for ten.) `study.check()` runs the whole ladder with the t interval, the real gates, and that
check. At that boundary it prints:

```text
  whole ladder at 6 seeds: about 25% power (600 simulated studies); needs 11 seeds for 80%
  this ladder is a screen: 6 seeds explore cheaply, but a confirmatory claim needs 11 seeds per rung
```

It no longer says `ok` there. Six seeds are for cheap exploration. Ten seeds, as the calibration
study uses, sit right at the 80% target; the check asks for eleven because it adds a two-point
margin to its own simulation noise. A noisier cell needs more. The check's number follows the
runner within a few points. The full table is in
[What the error rates are](#what-the-error-rates-are-and-where-they-come-from).

## A growing claim needs more seeds, and `study.check()` says how many

Set `effect_over_compute="grows"` when the claim is that the effect increases with compute, not just
that it is positive. The ladder then needs at least two rungs at different compute scales before
the confirm rung. The confirm test must pass and the slope of effect against log compute must have a
confidence interval entirely above zero. A flat positive effect returns `INCONCLUSIVE`.

The slope is fitted on the rungs before the confirm rung, which all read the development split. The
confirm rung reads the held-out split, so it is left out of the slope: an effect that is simply
larger on the held-out items would otherwise look like growth. Put a `scale` rung at the confirm
rung's compute so the slope still covers the whole ladder. `study.check()` says so when the last
development rung stops short:

```text
    the slope stops at scale 2; add a scale rung at 4, the confirm rung's scale, to measure growth over the whole ladder
```

The growth test costs power. For a claim with `smallest_effect=0.1`, `expected_seed_sd=0.05`,
development rungs at scales 1, 2, and 4, and a confirm rung at scale 4, `study.check()` prints:

```text
  power
    smallest_effect 0.1, expected_seed_sd 0.05, alpha 0.05, target 0.8
    whole ladder at 10 seeds: about 50% power (600 simulated studies); needs 21 seeds for 80%
    this ladder is a screen: 10 seeds explore cheaply, but a confirmatory claim needs 21 seeds per rung
  confirm test paired t, 10 seeds: one-sided null rate 0.025
  growth test  3 development rungs, 10 seeds: expected slope 0.03607, standard error 0.01613, power about 49%
    needs 18 seeds per rung for 80% power on the growth test alone; confirm has 10.
    the whole-ladder power line above is the plan-level answer; raise seeds or add a rung.
    if you only claim a positive effect, use effect_over_compute="constant"
```

The plan-level answer is 21 seeds at these rungs; the growth test alone needs 18. Use 21 at each
rung, add a rung at a different scale, or change the claim to a constant positive effect. With only
two development rungs, at scales 1 and 2, the same claim has about 8% power at 10 seeds, because
the slope then spans half the range.

## What the error rates are and where they come from

Every rate below comes from `gepa.oa.study.simulation`, `gepa.oa.study.trend_simulation`, or
`gepa.oa.study.item_simulation`. Each builds real `Study` objects around a simulated evaluator and
runs them through the same runner as a live study, on an in-memory ledger: preflight, the power
check before each rung, the gates, the confirm test, the skew check, and the verdict. Only the evaluator is simulated. The bracketed range
after a rate is its 95% Monte Carlo interval, the uncertainty from simulating a finite number of
studies.

Two terms. **Power** is how often a study ends `CONFIRMED` when the treatment really helps by
`smallest_effect`. **False CONFIRMED** is how often a study ends `CONFIRMED` when the treatment
does not help on the held-out split. The design aims for at least 80% power and at most 2.5% false
`CONFIRMED`.

### A constant claim: power depends on seeds, false CONFIRMED stays at the 2.5% design level

A three-rung ladder at compute 1, 2, and 4, normal noise, seed-to-seed SD at 0.8 times
`smallest_effect`, 4,000 studies per cell:

| Seeds per rung | True effect: CONFIRMED (power) | True effect: UNAFFORDABLE | True effect: first-screen KILLED | No effect: CONFIRMED | Dev-only effect: CONFIRMED | No effect: UNPROMISING |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 6 | 24.3% (23.0 to 25.6) | 60.4% | 2.2% | 0.1% | 0.9% (0.7 to 1.3) | 8.5% |
| 8 | 54.4% (52.9 to 56.0) | 33.3% | 2.5% | 0.1% | 1.4% (1.0 to 1.8) | 4.2% |
| 10 | 79.0% (77.8 to 80.3) | 11.3% | 2.7% | 0.1% | 2.1% (1.7 to 2.6) | 2.1% |
| 12 | 90.5% (89.5 to 91.3) | 2.3% | 2.1% | 0.0% | 2.6% (2.1 to 3.1) | 1.1% |
| 6, at SD 0.5× | 89.6% (88.7 to 90.6) | 2.9% | 2.6% | 0.0% | 2.6% (2.2 to 3.2) | 1.1% |

"Dev-only effect" is the hardest case for a false `CONFIRMED`: the treatment helps on the
development split, so every study reaches the confirm rung, and does nothing on the held-out split.
"No effect" studies rarely reach the confirm rung at all. Every dev-only range includes 2.5% or sits
below it.

```bash
uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 6 --sd-ratios 0.8
```

### Skewed differences: the skew check lowers false CONFIRMED and costs power

The paired t-test assumes the per-seed differences are roughly symmetric. When most seeds gain a
little and a few lose a lot, the t interval is too narrow on the side that matters and the test
confirms too often. The table uses the dev-only effect above with SD at 0.5 times `smallest_effect`,
4,000 studies per cell. `warn` is the t-test alone; `block` is the default.

| Shape of the per-seed differences | Seeds per rung | False CONFIRMED, `warn` | False CONFIRMED, `block` | Power, `warn` | Power, `block` |
| --- | ---: | --- | --- | ---: | ---: |
| Normal | 6 | 2.6% (2.2 to 3.2) | 2.6% (2.2 to 3.2) | 91.8% | 89.6% |
| Normal | 10 | 2.6% (2.2 to 3.1) | 2.5% (2.1 to 3.1) | 97.4% | 95.2% |
| Heavy-tailed, symmetric | 6 | 2.1% (1.7 to 2.5) | 1.9% (1.5 to 2.4) | 84.4% | 80.1% |
| Heavy-tailed, symmetric | 10 | 1.8% (1.4 to 2.3) | 1.7% (1.3 to 2.1) | 93.3% | 83.7% |
| Skewed toward harm | 6 | 15.4% (14.3 to 16.5) | 8.8% (8.0 to 9.7) | 78.8% | 36.4% |
| Skewed toward harm | 10 | 15.4% (14.3 to 16.6) | 2.2% (1.8 to 2.8) | 89.8% | 8.5% |
| One seed in ten fails badly | 6 | 42.6% (41.1 to 44.1) | 14.6% (13.6 to 15.8) | 70.0% | 14.1% |
| One seed in ten fails badly | 10 | 34.6% (33.2 to 36.1) | 4.7% (4.1 to 5.4) | 98.3% | 3.9% |

Read it three ways.

- With normal or symmetric heavy-tailed differences the check costs 2 to 10 points of power and
  false `CONFIRMED` stays at the 2.5% design level: every range in those rows includes 2.5% or sits
  below it.
- With skewed differences and ten seeds per rung, `block` brings false `CONFIRMED` from 15.4% to
  2.2%, and from 34.6% to 4.7% when one seed in ten fails badly. With six seeds it is partial: 8.8%
  and 14.6%. Six seeds often contain no failing seed, and the check cannot see a failure that is
  not in the sample.
- The price is power. When the differences really are skewed toward harm, most studies with a true
  effect end `INCONCLUSIVE` instead of `CONFIRMED`. That is the intended reading: the mean hides a
  tail, so look at the per-seed differences before you claim a gain.

```bash
uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 10 --sd-ratios 0.5 --noise skewed
uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 10 --sd-ratios 0.5 --noise skewed --skew-check warn
```

`--noise` takes `normal`, `heavy-tailed`, `skewed`, or `rare-failure`.

### A growing claim: a flat effect and a held-out shift stay at about 2%

Development rungs at compute 1, 2, and 4, a confirm rung at compute 4, ten seeds per rung, 2,000
studies per cell. The declared effect grows with the square root of compute.

| SD / smallest_effect | Grows: CONFIRMED | Flat: CONFIRMED | Flat: INCONCLUSIVE | Shrinks: KILLED | No effect: CONFIRMED |
| ---: | --- | --- | ---: | ---: | ---: |
| 0.25 | 96.0% (95.0 to 96.8) | 2.0% (1.5 to 2.7) | 94.3% | 100.0% | 0.0% |
| 0.35 | 80.2% (78.4 to 81.9) | 2.1% (1.6 to 2.8) | 94.1% | 100.0% | 0.0% |
| 0.40 | 70.6% (68.6 to 72.6) | 2.9% (2.2 to 3.7) | 94.5% | 99.9% | 0.0% |
| 0.50 | 52.9% (50.8 to 55.1) | 2.5% (1.9 to 3.3) | 94.2% | 98.6% | 0.0% |

A growing effect is confirmed at least 80% of the time up to an SD of 0.35 times `smallest_effect`.
A flat effect is real, so its confirm test passes; the slope keeps it `INCONCLUSIVE`.

The slope leaves out the confirm rung. When it was a slope point, a flat effect that was 0.01,
0.02, or 0.03 larger on the held-out split ended `CONFIRMED` 7.6%, 19.6%, and 39.2% of the time.
Now the same shifts give 2.1% (1.6 to 2.8), the same as no shift, because the slope never
reads the held-out split.

```bash
uv run python -m gepa.oa.study.trend_simulation --reps 2000
uv run python -m gepa.oa.study.trend_simulation --reps 2000 --truths flat --sd-ratios 0.35 --held-out-shift 0.03
```

With development rungs at 1 and 2 only and the confirm rung at 4, the slope spans half the range. A
growing effect is then confirmed 36.0% (34.0 to 38.2) of the time at SD 0.25 and
18.3% (16.7 to 20.1) at 0.35, and a flat effect 1.8% (1.3 to 2.5). Add a scale rung at
the confirm rung's compute.

```bash
uv run python -m gepa.oa.study.trend_simulation --reps 2000 --truths grows flat --dev-scales 1 2 --confirm-scale 4
```

### A claim about new items: the seed-and-item interval holds 2.5%, the seed-only one does not

A seed-only interval describes the items that were run. If the claim is about items like these, a
fresh sample of items is one more source of variation, and the seed-only interval ignores it. Here
every simulated study draws its own evaluation items from a population and runs fresh seeds on
them. The treatment helps by three times `smallest_effect` on the development items and does
nothing on the held-out population, so the right answer is never `CONFIRMED`. "Graded scores" give
each item its own true improvement with a standard deviation of three times `smallest_effect`.
"Right-or-wrong scores" are 0 or 1, the baseline is right half the time, and the treatment changes
about 40% of the answers, fixing as many as it breaks. 2,000 studies per cell, 600 in the last row.

| Scores | Seeds × items | Seed-only interval contains the effect | Seed-and-item interval contains it | False CONFIRMED, seed-only rule | False CONFIRMED, seed-and-item rule | Power, seed-and-item rule |
| --- | ---: | --- | --- | --- | --- | ---: |
| Graded scores | 6 × 24 | 34.5% (32.5 to 36.7) | 95.7% (94.7 to 96.5) | 34.5% (32.4 to 36.6) | 2.7% (2.1 to 3.5) | 30.6% |
| Right-or-wrong scores | 6 × 24 | 30.9% (28.9 to 33.0) | 95.0% (94.0 to 95.9) | 34.5% (32.5 to 36.7) | 2.5% (1.9 to 3.3) | 9.6% |
| Graded scores | 10 × 100 | 40.6% (38.5 to 42.8) | 96.1% (95.2 to 96.9) | 29.8% (27.8 to 31.8) | 1.9% (1.4 to 2.7) | 86.9% |
| Right-or-wrong scores | 10 × 100 | 24.1% (22.3 to 26.0) | 95.5% (94.4 to 96.3) | 39.2% (37.1 to 41.4) | 2.2% (1.6 to 2.9) | 40.0% |
| Graded scores | 10 × 400 | 61.8% (57.9 to 65.6) | 95.8% (93.9 to 97.2) | 19.5% (16.5 to 22.9) | 3.2% (2.0 to 4.9) | 96.8% |

Read it three ways.

- With the seed-only rule, 20% to 39% of these studies end `CONFIRMED`, because the interval
  contains the population effect only 24% to 62% of the time. That rule is the default for a core
  Study and is right when the claim is about the items that were run.
- With `Claim(covers="seeds_and_items")`, which the DSPy layer always sets, the interval contains
  the population effect 95.0% to 96.1% of the time and false `CONFIRMED` is 1.9% to 3.2%; every
  range includes 2.5% or sits below it. The right-or-wrong rows use a baseline that is right half
  the time; [far from 50% the rule exceeds 2.5%](#right-or-wrong-scores-the-item-rule-holds-25-near-a-50-baseline-and-exceeds-it-far-from-50).
- Power, for a treatment that helps by exactly `smallest_effect` on both splits, now depends on the
  number of items. Twenty-four items give 9% to 31%; 400 graded items give 96.8%. `study.check()`
  says how many items a claim needs.

The first screen matters here too. When items are sampled, a first screen that reads only the
seed-level interval killed a real effect in 31% to 34% of studies (600 studies per cell at 6 × 24
and 10 × 100, graded scores). With `covers="seeds_and_items"` the screen's upper bound counts the
development items and it killed 2.0% to 3.8%.

```bash
uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 6 --items 24
uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 10 --items 100
```

### Right-or-wrong scores: the item rule holds 2.5% near a 50% baseline and exceeds it far from 50%

The right-or-wrong rows above use a baseline that is right half the time. The interval that counts
items combines seed and item variation: its variance adds the spread of the seed means and of the
item means, less the residual they share, and it uses a Student t quantile. It therefore assumes the
item improvements are roughly symmetric. With 0-or-1 scores and a baseline far from 50% they are lopsided: a baseline
that is right on few items can gain on many and lose on few, and each loss is a whole item. Here
the treatment does nothing on the held-out items and the baseline's accuracy varies. Each cell is
false `CONFIRMED` / false `REFUTED` / how often the seed-and-item interval contained zero. The two
false-verdict rates count every simulated study; the coverage counts only the studies that reached
the confirm rung, since a study stopped earlier has no confirm interval. 4,000
studies per cell at 6 × 24 and 2,000 at the other sizes (6,000 at 10 × 400 with a 50% baseline).
This table is the spread population described [below](#the-excess-is-one-sided-and-its-size-depends-on-how-the-treatment-changes-answers).

| Baseline is right | 6 seeds × 24 items | 10 × 100 | 10 × 400 |
| ---: | --- | --- | --- |
| 10% | 7.3% / 0.1% / 92.4% | 6.9% / 0.9% / 92.2% | 4.5% / 1.0% / 94.5% |
| 20% | 8.5% / 0.6% / 90.6% | 4.2% / 1.2% / 94.5% | 3.8% / 1.1% / 95.1% |
| 30% | 5.2% / 1.1% / 93.5% | 4.1% / 1.7% / 94.2% | 3.5% / 1.5% / 95.1% |
| 40% | 3.7% / 1.8% / 94.2% | 2.5% / 1.9% / 95.5% | not run |
| 50% | 2.4% / 2.9% / 94.5% | 2.0% / 2.2% / 95.8% | 2.8% / 2.4% / 94.8% |
| 60% | 1.7% / 3.3% / 94.9% | not run | not run |
| 70% | 0.9% / 4.7% / 94.2% | 1.8% / 2.9% / 95.3% | not run |
| 80% | 0.4% / 8.6% / 90.7% | not run | 2.0% / 3.3% / 94.7% |
| 90% | 0.1% / 7.6% / 92.0% | 0.4% / 7.7% / 91.9% | 1.1% / 3.6% / 95.2% |

- From a 40% to a 60% baseline, false `CONFIRMED` and false `REFUTED` are 1.7% to 3.7%, within
  about a point of the 2.5% design level.
- Below about 35%, the rule confirms a treatment that does nothing 5.2% to 8.5% of the time with
  24 items and 4.1% to 6.9% with 100. Above about 65% it refutes one 4.7% to 8.6% of the time with
  24 items and 2.9% to 7.7% with 100.
- More items help slowly: 400 items still give 4.5% false `CONFIRMED` at a 10% baseline and
  3.6% false `REFUTED` at 90%.

Note, 2026-12-13: the seed-and-item variance is now the largest of the two-way estimate and its
three terms, and the table above was rerun with it, at the same counts and `--seed 0`. Rerun with
the previous interval at `50b20f7` on the same simulated studies at 6 × 24, false `CONFIRMED` was
10.1% at a 10% baseline and 8.9% at 20%, and false `REFUTED` was 10.0% at 90%; the new interval
gives 7.3%, 8.5%, and 7.6%. Power at a 10% baseline, for a treatment that helps by
`smallest_effect`, fell about a point, from 32.7% to 31.8%. At a 90% baseline the simulated
population cannot also gain `smallest_effect`, so power is not measured there. The table this note
replaces was measured with earlier simulation code, so some of its cells differ from the rerun by
more than the interval change, in both directions: it gave 7.9% at 20% and 6.9% false `REFUTED` at
10 × 100 with a 90% baseline. In the seed-and-item table earlier on this page, the right-or-wrong rows and
every power figure moved by at most 0.2 points. A study that recorded item scores but lets the seed-only interval decide keeps
its spec hash, every ledger record before the verdict, its gates, and its verdict, but its verdict
record changed: the summary stored in it prints the item interval, which moved. A study whose
summary carries an `Item warning:` line also has a new verdict record, because the warning now says
first what to do.

#### The excess is one-sided, and its size depends on how the treatment changes answers

The table above uses one simulated population; it is the worse of the two that
`item_simulation` offers. In both, the baseline's answer on an item is fixed and the treatment does
nothing on the held-out population, so away from 50% the treatment must change fewer answers on one
side than on the other. They differ in how it does that:

- In the **spread** population (`--binary-changes spread`, the default), the treatment changes the
  same share of items either way and the rarer side flips each of them on only a few seeds: at a
  10% baseline it fixes 40% of the wrong answers on about one seed in ten and breaks 40% of the
  right answers on nine seeds in ten.
- In the **whole-item** population (`--binary-changes whole`), the rarer side changes fewer items,
  and every changed item flips on about nine seeds in ten, so gains and losses are both whole items.

A third population comes from an independent review on 2026-12-05, on a different model, which
used its own simulation, not `item_simulation`: each item has a fixed baseline answer, the
treatment's chance of being right on each item is drawn from a Beta distribution with mean equal
to the baseline accuracy and concentration 2, and the true effect is zero. It measured how often
the confirm interval's lower bound excluded zero, in a simulation of the interval alone, not
verdicts from the full ladder; it did not count false `REFUTED`. With 10,000 studies per case and the interval as it was before it took the
largest of its four variance terms: with 6 seeds × 24 items, 3.4% at a 30% baseline, 4.0% at 20%
and 7.0% at 10%; at a 10% baseline with 10 seeds, 3.7% at 100 items and 3.0% at 400. It did not
measure the refuting side at high baselines.

Where a real model falls is not known; the three populations show the range seen so far.

In the table below, each cell is false `CONFIRMED` / false `REFUTED` with its 95% Monte Carlo interval, 4,000
studies per cell at 6 × 24 and 2,000 at the other sizes, `--seed 0`. At a 50% baseline the two
populations draw the same studies, so their cells are identical.

| Baseline is right | Seeds × items | Spread population | Whole-item population |
| ---: | ---: | --- | --- |
| 10% | 6 × 24 | 7.3% (6.5 to 8.1) / 0.1% (0.0 to 0.2) | 0.3% (0.2 to 0.6) / 0.6% (0.4 to 0.9) |
| 10% | 10 × 100 | 6.9% (5.9 to 8.1) / 0.9% (0.6 to 1.5) | 2.6% (2.0 to 3.4) / 2.2% (1.6 to 2.9) |
| 20% | 6 × 24 | 8.5% (7.7 to 9.4) / 0.6% (0.4 to 0.9) | 2.0% (1.6 to 2.5) / 1.7% (1.3 to 2.1) |
| 20% | 10 × 100 | 4.2% (3.5 to 5.2) / 1.2% (0.8 to 1.8) | 2.1% (1.6 to 2.8) / 2.8% (2.2 to 3.6) |
| 50% | 6 × 24 | 2.4% (2.0 to 2.9) / 2.9% (2.4 to 3.5) | 2.4% (2.0 to 2.9) / 2.9% (2.4 to 3.5) |
| 50% | 10 × 100 | 2.0% (1.5 to 2.7) / 2.2% (1.6 to 2.9) | 2.0% (1.5 to 2.7) / 2.2% (1.6 to 2.9) |
| 90% | 6 × 24 | 0.1% (0.1 to 0.3) / 7.6% (6.8 to 8.5) | 0.5% (0.3 to 0.8) / 0.2% (0.1 to 0.5) |
| 90% | 10 × 100 | 0.4% (0.2 to 0.8) / 7.7% (6.6 to 9.0) | 2.3% (1.7 to 3.1) / 2.7% (2.1 to 3.5) |
| 90% | 10 × 400 | 1.1% (0.8 to 1.7) / 3.6% (2.9 to 4.5) | 2.6% (2.0 to 3.4) / 2.2% (1.7 to 3.0) |

Read it three ways.

- The excess is one-sided. Below 50% only false `CONFIRMED` rises; above 50% only false
  `REFUTED`. The other verdict was consistent with 2.5% or below it in every cell tested in both
  populations: at most 1.7% with 24 items and 2.8% (2.2 to 3.6) with 100 or more.
- The 5% to 9% in the warning is the spread population. In the whole-item population the rule
  holds 2.5% within noise at 10 × 100 at every baseline here, and errs low at 6 × 24.
- Power depends on the population too. For a treatment that helps by `smallest_effect` at a 10%
  baseline, the spread population is confirmed 31.8% of the time at 6 × 24 (4,000 studies) and
  87.6% at 10 × 100 (2,000); the whole-item population 16.4% and 72.8%.

```bash
uv run python -m gepa.oa.study.item_simulation --reps 4000 --seeds 6 --items 24 --models binary --baseline-accuracy 0.1 --binary-changes whole
uv run python -m gepa.oa.study.item_simulation --reps 2000 --seeds 10 --items 400 --models binary --baseline-accuracy 0.9
```

Above about a 74% baseline the power columns print `n/a`, because neither population can also gain
`smallest_effect` there.

#### What to do with a baseline far from 50%

The rule is unchanged. The summary prints the baseline's share beside the interval and adds a line
starting `Item warning:` when every score is 0 or 1 and the share is below 35% or above 65%. The
line says first what to do, then names the verdict to doubt. `study.check()` prints the share from
its pilot, with the same warning led by what to do before registering. In the guide's words:

> If your baseline is right on most items, say 90%, doubt `REFUTED`, not `CONFIRMED`. In the two
> simulated populations a treatment that does nothing was confirmed at most 0.4% and 2.3% of the
> time at 10 × 100, and refuted up to 7.7%. A baseline right on few items, say 10%, is the mirror
> image: doubt `CONFIRMED`. On the verdict to doubt, read a bound near zero as unsettled, keep the
> claim you registered, and answer it with a new study on a larger fresh held-out set. With 400
> items, false `REFUTED` at a 90% baseline was 3.6% in the spread population and 2.2% in the
> whole-item one, and false `CONFIRMED` at a 10% baseline 4.5% in the spread population. Use
> `Claim(covers="seeds")` only if the claim really is about the items you ran; switching to it after
> the held-out data is open chooses the claim after seeing the result.

Note, 2026-12-13: four approaches were tried and rejected, so the rule stays and the warning
carries the limit. The first three are corrections to the interval. Each was scored on the confirm-rung tables of the same simulated
studies as the spread rows above, with the first screen left to the current rule, and the current
rule rescored that way reproduced every cell. Cells are false `CONFIRMED` / false `REFUTED`.

- **Hall's (1992) skewness-corrected t**, applied to the item part of the variance, each side kept
  at least as wide as clustering on seeds or on items alone. It helped at 10 × 100: 3.0% / 1.0% at
  a 10% baseline, 0.4% / 3.4% at 90%, against 6.9% / 0.9% and 0.4% / 7.7%. It made 6 × 24 worse:
  11.0% / 0.1% at 10% and 0.1% / 10.9% at 90%, against 7.3% / 0.1% and 0.1% / 7.6%. At 10 × 100
  it also cost power at a 10% baseline, 87.6% to 83.3% (2,000 studies). The cause is what a small
  sample cannot show: at a 10% baseline, 37% of 24-item samples contain no item the treatment
  loses, those samples carry every false `CONFIRMED`, and their measured skew points the wrong way.
- **A two-way bootstrap-t**, resampling seeds and items 499 times with the same floor. It failed
  the same way: 11.1% / 0.1% at 10% and 0.1% / 11.0% at 90% with 6 × 24, and 0.4% / 7.0% at 90%
  with 10 × 100. It would also need seeded resampling to keep ledgers reproducible.
- **Pseudo-items after Agresti and Min**: one item that every seed gains and one that every seed
  loses, added when every score is 0 or 1. It removed the excess, 0.0% / 0.0% at 10% and
  0.1% / 0.0% at 90% with 6 × 24 and 1.9% / 0.4% and 0.2% / 2.4% with 10 × 100, by widening every
  right-or-wrong interval: power at a 50% baseline fell from 11.0% to 5.8% at 6 × 24 and from 57.6%
  to 53.8% at 10 × 100 (2,000 studies each, `--baseline-accuracy 0.5`).
- **A skew check on the item means that blocks `CONFIRMED`**, tried by the 2026-12-05 review in its
  own simulation of the interval, described above; its rates count lower bounds above zero, not
  ladder verdicts. With no effect and a 10% baseline it changed almost nothing at 24 items, 6.57% to
  6.54%, and removed the excess at 100 items, 3.71% to 1.00%. In a separate case with a true effect,
  20% to 30% accuracy at 100 items, it cut power from 52% to 7.5%.
