# Gauntlet: turn a research claim into a study that runs

> **Experimental.** `gepa.oa.study` is a research prototype. Its API may change, and a verdict is a
> decision under the assumptions you declare, not proof of a claim.

Gauntlet is a small Python layer around your own training and evaluation code. You write one
`Study`: the claim, the two things you compare, the data that may score them, the checks your code
must pass, and a ladder of runs that cost more as they go. Gauntlet then runs the cheap rungs first,
stops as soon as the claim is hopeless, looks at the held-out data exactly once, and writes the
verdict to a tamper-evident ledger.

You need a little Python and some machine learning. This page takes you from nothing to your own
study. The [Study reference](../../docs/docs/guides/study.md) lists every field and message.

- [Run the smallest study](#run-the-smallest-study)
- [Write a study for your own training code](#write-a-study-for-your-own-training-code)
- [Read the verdict](#read-the-verdict)
- [Starting points for language-model research](#starting-points-for-language-model-research)
- [Limits](#limits)

## Run the smallest study

Gauntlet's core uses only the standard library. Clone the repository and run the quickstart:

```bash
git clone https://github.com/mallochio/gepa && cd gepa && git switch study
uv sync --extra dev
uv run python -m examples.study.quickstart
```

[`quickstart.py`](quickstart.py) builds a study around a fake evaluator and prints `study.check()`,
the dry run explained below. To run it for real:

```python
from examples.study.quickstart import build_study
from gepa.oa.study import run_study

print(run_study(build_study(), "runs/tiny-lift").summary)
```

```text
Gauntlet study: tiny-lift
Claim: A lift of 0.08 raises the score.
Metric: score (higher is better); smallest effect 0.05; alpha 0.05; power 0.8
Measured at each rung:
  screen: baseline 0.5934 -> treatment 0.6799; effect +0.0865 (95% CI +0.0740 to +0.0990); promote
  scale: baseline 0.6034 -> treatment 0.6899; effect +0.0865 (95% CI +0.0740 to +0.0990); promote
  confirm: baseline 0.6134 -> treatment 0.6999; effect +0.0865 (95% CI +0.0740 to +0.0990); confirm
What the intervals cover: seed-to-seed variation on the evaluation items that were run. They do not cover how the result would change with a different sample of items.
Skew: the per-seed differences look roughly symmetric (skew +0.08 against a limit of 0.79; around the medians -0.37 against 2.98; 18 seed pairs).
Verdict: CONFIRMED
Why: confirm lower bound excludes zero
```

## Write a study for your own training code

The running example is a real fine-tuning study from [`lm_setups.py`](lm_setups.py), with its model
and trainer in [`lm_toy.py`](lm_toy.py). A tiny
character-level model, pretrained on sums of 20 to 39, is fine-tuned on 160 sums of 0 to 19 written
as text, such as `12+7=19;`. The question is a common SFT choice: compute the loss on the answer
characters only, or on every character? It runs on a laptop CPU in about 15 seconds. Install torch
once (the CPU build is enough):

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
```

A run walks this path:

```text
run_study(study, run_dir)
  register the spec's hash in run_dir/ledger.jsonl
  for each rung: screen, scale, confirm
    run your preflight checks on both arms
    stop if the budget or the power check says the rung cannot answer the claim
    confirm rung only: open the held-out split, once
    evaluator(arm, seed) for every seed and both arms
    gate: promote, or stop with a verdict
  write the verdict and a summary to the ledger
```

### 1. Write the claim as one sentence

Name the metric, both arms, the direction, and the population. Write it before any code; it becomes
`hypothesis`.

> Fine-tuning with loss on answer characters only lowers held-out answer loss versus loss on every
> character, for a tiny character model learning two-digit addition.

### 2. Wrap one training run in an evaluator

The evaluator trains and scores **one arm at one rung and one seed**. Gauntlet calls it with the
arm's `candidate` (any value you choose, here a small dict) and a `RunContext`.

```python
def sft(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Fine-tune the base model on TRAIN, with loss on answer characters only or on every character."""
    torch.manual_seed(context.seed)
    model = train(from_base(), TRAIN, int(context.rung.scale), context.seed, response_only=candidate["response_only"])
    return scored(answer_losses(model, rung_items(context)), "loss")
```

`train`, `from_base`, and `answer_losses` are ordinary training code in [`lm_toy.py`](lm_toy.py);
replace them with yours. Four rules make an evaluator correct:

- Seed every source of randomness from `context.seed`: initialization, data order, dropout, sampling.
- Read the compute from `context.rung.scale`. Here it is the number of training steps.
- Score only `context.split.items[: context.rung.examples]`. Gauntlet hands you the development
  split on screen and scale rungs and the held-out split on the confirm rung; it does not slice it.
- Return the claim's metric. `scored` also returns each item's score keyed by a stable id,
  `info={"item_scores": {...}}`, which lets the summary say how much the choice of items matters.

A plain `{"loss": 0.9}` dict is also a valid return value.

### 3. Freeze the data

```python
def splits() -> Splits:
    """Return the development and held-out splits, keyed by each sum's id."""
    return Splits(
        dev=Split("dev", tuple(DEV), cluster_key="id"), held_out=Split("held-out", tuple(HELD_OUT), cluster_key="id")
    )
```

`dev` feeds every rung except the last. `held_out` is read only by the confirm rung, and the ledger
records that opening; a second opening makes the study `INADMISSIBLE`. `cluster_key` names the field
that identifies an item, so the split check compares ids rather than whole rows.

### 4. Put numbers on the claim

```python
claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
```

- `smallest_effect` is the smallest improvement you would care about, in the metric's units. It sizes
  the study and sets the first screen's kill line. It is not a bar the final test must clear: a
  real effect smaller than it can still be confirmed if a run reaches the confirm rung.
- `expected_seed_sd` is your guess at how much the **difference between the arms** varies from seed
  to seed. Guess, then let the dry run's pilot tell you whether the guess was sane.

### 5. Choose the ladder

```python
def ladder(steps: tuple[int, int, int], seeds: int) -> Ladder:
    """Return a screen, scale, and confirm rung at the given training steps, all on 120 items."""
    return Ladder(
        rungs=(
            Rung("screen", steps[0], 120, seeds, steps[0] / 100, "screen"),
            Rung("scale", steps[1], 120, seeds, steps[1] / 100, "scale"),
            Rung("confirm", steps[2], 120, seeds, steps[2] / 100, "confirm"),
        )
    )
```

A `Rung` is `(label, scale, examples, seeds, cost, role)`. The screen is cheap and kills claims that
cannot reach `smallest_effect`; scale rungs check the effect survives more compute; the confirm rung
makes the claim on the held-out split. `cost` is in whatever unit you budget, such as GPU hours, and
`Ladder(budget=...)` caps the total. Every rung uses the same seed count, and `examples` must divide
evenly by it.

### 6. Add preflight checks

A preflight check runs before every rung, for each arm, and costs almost nothing. Write one for each
way your code could silently run a different experiment. A failed check stops the study as
`INADMISSIBLE` before that rung trains anything.

```python
def mask_matches_arm(candidate: dict[str, Any], context: RunContext) -> CheckResult:
    """Fail if the loss weights the prompt characters differently from what the arm declares."""
    del context
    data = encode(TRAIN)
    prompt = ~data["response"]
    weight = float(loss_weights(data, candidate["response_only"])[prompt].sum())
    expected = 0.0 if candidate["response_only"] else float(prompt.sum())
    return CheckResult(weight == expected, f"prompt characters carry weight {weight:g}, expected {expected:g}")


def checks(*extra: PreflightCheck) -> tuple[PreflightCheck, ...]:
    """Return the checks every setup runs: split isolation, no training leak, and both harness files unchanged."""
    return (
        split_disjointness_check(),
        PreflightCheck("my: no training leak", train_disjoint),
        *(evaluation_harness_unchanged(path, file_sha256(path)) for path in HARNESS),
        *extra,
    )
```

`mask_matches_arm` calls the same `loss_weights` that training uses, so it tests the real code. The
harness check matters most: the spec hash covers the evaluator's own source but not the helpers it
imports. `HARNESS` lists both example files; list every file that loads data, trains, or computes
the metric. The hash is taken when the
study is built, so editing a hashed file between two runs changes the spec, and the second run is
refused.

The full study:

```python
def sft_study(seeds: int = 6) -> Study:
    """SFT: does loss on answer characters only beat loss on every character?"""
    return Study(
        name="sft-answer-only-loss",
        hypothesis="Fine-tuning with loss on answer characters only lowers held-out answer loss "
        "versus loss on every character, for a tiny character model learning two-digit addition.",
        baseline=Arm("all-characters", {"response_only": False}),
        treatment=Arm("answer-only", {"response_only": True}),
        evaluator=sft,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder((100, 200, 400), seeds),
        preflight=checks(PreflightCheck("my: loss mask matches arm", mask_matches_arm)),
    )
```

Constructing a `Study` already rejects plans that cannot work, such as overlapping splits or a
budget that cannot reach the confirm rung, with a message that names the fix.

### 7. Run the dry run and act on it

```bash
uv run python -m examples.study.lm_setups --setup sft --check
```

`study.check()` writes nothing. It prints the plan, simulates the whole ladder to estimate power,
and runs a two-seed pilot of both arms on the development split, with seeds outside the ones the
study will use.

```text
Study sft-answer-only-loss
  ladder
    screen           6 seeds 0-5  cost 1  12 evaluations
    scale            6 seeds 0-5  cost 2  12 evaluations
    confirm          6 seeds 0-5  cost 4  12 evaluations
  worst case   36 evaluations, cost 7
  best case    12 evaluations, cost 1 (killed at the screen)
  budget       none
  effect       constant; every rung tests the same smallest_effect
  power
    smallest_effect 0.05, expected_seed_sd 0.04, alpha 0.05, target 0.8
    whole ladder at 6 seeds: about 25% power (600 simulated studies); needs 11 seeds for 80%
    this ladder is a screen: 6 seeds explore cheaply, but a confirmatory claim needs 11 seeds per rung
  confirm test paired t, 6 seeds: one-sided null rate 0.025
  skew check   block: CONFIRMED or REFUTED is withheld when a few seeds differ sharply from the rest
    the run measures this over every seed pair; Claim(skew_check='warn') reports it without withholding
  splits
    dev 120, held-out 120
    screen           uses 120 of 120
    scale            uses 120 of 120
    confirm          uses 120 of 120
  pilot        2 paired seeds 6-7 on screen; observed paired SD 0.04151
  pilot items  the baseline's mean score on the 120 development items is 0.9665
  metrics
    all-characters: loss=0.9756 (required metrics present)
    answer-only: loss=0.8538 (required metrics present)
  reachable    CONFIRMED, REFUTED, INCONCLUSIVE, KILLED, UNPROMISING, UNAFFORDABLE, INADMISSIBLE
```

Read it top to bottom and fix what it flags:

| The check says | Do this |
| --- | --- |
| `this ladder is a screen: 6 seeds ... needs 11 seeds` | Six seeds find about one true effect in four. Raise the seeds, or accept that this run is exploration. Here 120 items must divide by the seed count, so use 12. |
| `observed paired SD` far above `expected_seed_sd` | Your noise guess is too low; raise it and rerun the check. Here 0.042 against 0.04 is fine. A two-seed SD is rough, so do not lower the guess on its strength. |
| `SHORT: split has N` | A rung asks for more items than its split holds. Fix the rung or the split. |
| `(missing loss)` under `metrics` | The evaluator does not return the claim's metric; the real run would stop as `INADMISSIBLE`. |
| `pilot  <arm> raised ...` | The evaluator crashed. Fix it before spending compute. |
| `the evaluation sets are too small` | Only with `covers="seeds_and_items"`: more seeds will not help; add evaluation items. |

Use `study.check(pilot=False)` when one evaluation is expensive.

### 8. Run it

```bash
uv run python -m examples.study.lm_setups --setup sft --seeds 12 --run-dir runs/sft
```

```text
Gauntlet study: sft-answer-only-loss
Claim: Fine-tuning with loss on answer characters only lowers held-out answer loss versus loss on every character, for a tiny character model learning two-digit addition.
Metric: loss (lower is better); smallest effect 0.05; alpha 0.05; power 0.8
Measured at each rung:
  screen: all-characters 0.9711 -> answer-only 0.8808; effect +0.0903 (95% CI +0.0775 to +0.1032); promote
  scale: all-characters 0.8381 -> answer-only 0.8009; effect +0.0372 (95% CI +0.0256 to +0.0488); promote
  confirm: all-characters 0.9891 -> answer-only 1.0664; effect -0.0773 (95% CI -0.0880 to -0.0666); refute
What the intervals cover: seed-to-seed variation on the evaluation items that were run. They do not cover how the result would change with a different sample of items.
  confirm, also counting the choice of its 120 items: effect -0.0773 (95% CI -0.1294 to -0.0252); the baseline's mean score on these items is 0.9891; the verdict uses the seed-only interval above
Skew: the per-seed differences look roughly symmetric (skew -0.09 against a limit of 0.72; around the medians -0.61 against 2.02; 36 seed pairs).
Verdict: REFUTED
Why: confirm upper bound is below zero
```

Answer-only loss helped at 100 steps, helped less at 200, and hurt at 400, where both arms start
to overfit 160 examples. A plain comparison at 100 steps would have reported the opposite of this
verdict. That is the reason for the ladder.

Rerunning the same command reads the ledger, prints the stored verdict, and runs nothing. If a run
is interrupted, the same command resumes from the next missing run. Running a changed spec in the
same directory, such as `--seeds 10`, ends `INADMISSIBLE` because the spec hash changed after
registration; a new plan needs a new directory.

## Read the verdict

Every summary has the same parts. **Each rung line** gives both arms' means, the effect (positive
always means the treatment is better, even for a lower-is-better metric), its 95% interval, and the
gate's action. **What the intervals cover** says whether the interval speaks for these items only
or for new items like them. **Verdict** and **Why** come from the ledger.

| Verdict | Meaning | What to do next |
| --- | --- | --- |
| `CONFIRMED` | The confirm rung's interval is entirely above zero. | Report the interval, not only the word: a confirmed effect can be smaller than `smallest_effect`. |
| `REFUTED` | The confirm interval is entirely below zero: the treatment is worse. | Report it. It is a result. |
| `INCONCLUSIVE` | The interval includes zero, a few seeds differed sharply from the rest, or a growing claim's slope was not shown. | A bigger study may answer it. That is a new registration, with fresh held-out data if this one was opened. |
| `KILLED` | The first screen's interval cannot reach `smallest_effect`, or a guard metric got worse than allowed. | The cheap question was answered and the held-out data is unopened. An effect may still exist, but it is smaller than you said matters. |
| `UNPROMISING` | A screen measured no gain at all and stopped early. | Not a refutation; the interval may still include your effect. The held-out data is unopened. |
| `UNAFFORDABLE` | The budget or the power check says the next rung cannot answer the claim. | Plan a larger study or a larger effect. |
| `INADMISSIBLE` | A rule was broken: a failed preflight, a crash, a changed spec, or a second look at the held-out data. | Fix the cause and start again in a new run directory. Do not edit the ledger. |

The reference has [every cause of every verdict](../../docs/docs/guides/study.md#verdicts).

## Starting points for language-model research

[`lm_setups.py`](lm_setups.py) holds four studies built on the same tiny model and data, so you can
see what changes between setups. Each finishes in under 15 seconds on CPU. DSPy studies use a
separate layer, shown last.

| Setup | Claim | The arms differ in | Rung scale | Toy result |
| --- | --- | --- | --- | --- |
| `sft` | Loss on answer tokens only beats loss on every token | the loss mask | fine-tuning steps | `REFUTED` |
| `lora` | A rank-4 LoRA adapter beats full fine-tuning | which weights train, and the learning rate | fine-tuning steps | `KILLED` |
| `objective` | An extra next-next-token loss helps a model trained from scratch | the training objective | training steps | `KILLED` |
| `rl` | Group-relative advantages (as in GRPO) beat a batch-mean baseline | the policy-gradient advantage | RL steps | `KILLED` |
| DSPy | A prompt optimizer beats the uncompiled program | the optimizer | training examples | see below |

```bash
uv run python -m examples.study.lm_setups --setup objective --check
uv run python -m examples.study.lm_setups --setup objective --run-dir runs/objective
```

Gauntlet does not ship trainers. For every setup **you write the evaluator** around your own
training code, as in step 2. To scale a setup up, keep its `Study` and replace the body of its
evaluator with a call into your trainer (a Hugging Face `Trainer`, TRL, or your own loop) that
takes `context.seed` and a step count from `context.rung.scale`, then scores the rung's items.

### SFT: loss masking, data mixes, templates

The worked example above. The arms are two values of one training option. The same pattern covers
any SFT choice that fits in a dict: a data mix, a chat template, a learning-rate schedule.
`gepa.oa.study.preflight.sft` has example checks for SFT harnesses (prompt tokens carry no loss,
the training and inference templates match, one batch can be overfit). They call your code through a
`HookAdapter`, a dict of functions you write, such as `{"loss": my_loss_fn}`.

### LoRA or adapters against full fine-tuning

```python
        baseline=Arm("full", {"rank": 0, "lr": 3e-3}),
        treatment=Arm("lora-r4", {"rank": 4, "lr": 1e-2}),
```

```text
  screen: full 0.9661 -> lora-r4 1.3643; effect -0.3982 (95% CI -0.4662 to -0.3302); kill
Verdict: KILLED
Why: first-screen upper bound -0.3302 is below smallest_effect 0.05
```

At this scale the adapter is far worse after 100 steps, so the screen stops after 20 runs. Gauntlet
tests whether one arm is **better**. It cannot test "LoRA matches full fine-tuning", which is a
claim of equivalence.

### A training-objective or pretraining change

```python
        baseline=Arm("next-char", {"aux_weight": 0.0}),
        treatment=Arm("plus-next-next", {"aux_weight": 0.5}),
```

```text
  screen: next-char 1.2572 -> plus-next-next 1.2202; effect +0.0370 (95% CI +0.0301 to +0.0440); kill
Verdict: KILLED
Why: first-screen upper bound 0.04397 is below smallest_effect 0.05
```

The extra loss does help, and its interval excludes zero, but the whole interval sits below the
0.05 the claim said would matter, so the screen stops. That is the intended use of
`smallest_effect`: decide what is worth the compute before you see the data. For a claim that the
gain grows with scale, set `Ladder(effect_over_compute="grows")`; the check then says how many seeds
the growth test needs.

### RL-style tuning

```python
        baseline=Arm("batch-mean", {"advantage": "batch"}),
        treatment=Arm("group-relative", {"advantage": "group"}),
```

```text
  screen: batch-mean 0.3758 -> group-relative 0.3850; effect +0.0092 (95% CI -0.0094 to +0.0277); kill
Verdict: KILLED
Why: first-screen upper bound 0.02769 is below smallest_effect 0.05
```

The evaluator starts from a fine-tuned checkpoint, samples four answers per prompt, rewards a correct
sum with 1, and scores greedy answers on the rung's items. The metric is the fraction solved, so
each item scores 0 or 1. `gepa.oa.study.preflight.rl` has example checks for an RL harness (the
reward passes unit tests, KL is zero at step 0, rewards vary within a group); they need a
`HookAdapter` over your trainer that provides `reward`, `kl_at_step`, `logprob_gap`, and
`group_rewards`.

### Prompt or program optimization with DSPy

For a fixed DSPy program and metric, `gepa.adapters.dspy_study` builds the evaluator for you. Each
arm is an optimizer, or the uncompiled program. Install `dspy==3.5.0` separately. This runs offline
with DSPy's `DummyLM`; configure `dspy.LM(...)` with your model instead.

```python
import dspy
from dspy.utils.dummies import DummyLM

from gepa.adapters.dspy_study import Claim, Split, Splits, Study, run_study


def examples(prefix, count):
    rows = []
    for index in range(count):
        label = "positive" if index % 2 == 0 else "negative"
        word = "good" if label == "positive" else "bad"
        rows.append(dspy.Example(sentence=f"{prefix} {word} {index}", sentiment=label).with_inputs("sentence"))
    return rows


def metric(gold, pred, trace=None):
    return gold.sentiment == pred.sentiment


dspy.configure(lm=DummyLM({"good": {"sentiment": "positive"}, "bad": {"sentiment": "negative"}}))

study = Study(
    name="sentiment-fewshot",
    hypothesis="BootstrapFewShot raises sentiment accuracy over the uncompiled program.",
    program=dspy.Predict("sentence -> sentiment"),
    metric=metric,
    train=examples("train", 12),
    splits=Splits(dev=Split("dev", examples("dev", 120)), held_out=Split("held-out", examples("held-out", 120))),
    treatment=dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=2),
    claim=Claim(smallest_effect=0.1, expected_seed_sd=0.03),
)
print(study.check(pilot=False))
print(run_study(study, "runs/sentiment-fewshot").summary)
```

A rung's scale is the number of training examples the optimizer compiles on, and model calls are
counted as the cost. A DSPy verdict always counts the choice of evaluation items as well as seeds,
so the check plans with your item count. For this claim it says 120 items are too few:

```text
    the evaluation sets are too small: with 120 development and 120 held-out items, more seeds cannot reach 80% power, because the choice of 120 items alone leaves about +/-0.09 around the effect (smallest_effect is 0.1)
    this claim needs about 394 held-out items and as many development items; with 394 of each it needs 4 seeds per rung for 80%
```

The dummy model answers every item correctly with or without the optimizer, so the screen kills the
study. [The DSPy layer's README](../../src/gepa/adapters/dspy_study/README.md) covers comparing two
optimizers, and [`examples/dspy_study/sentiment`](../dspy_study/sentiment/README.md) is a real
SST-2 study on a local model.

### Search, then confirm

A `Search` treatment lets `optimize_anything` find the treatment on the development split before
the ladder confirms it on fresh seeds and the held-out split. See
[`Search`](../../docs/docs/guides/study.md#search) in the reference.

## Limits

- **Six seeds is a screen.** The default ladder has six seeds per rung, which finds a true effect
  about one time in four when the seed noise is 0.8 times `smallest_effect`. `study.check()` prints
  the whole-ladder power and the seed count a confirmatory claim needs. Believe it.
- **Two arms, one metric, one look.** A study compares one baseline with one treatment using a
  paired t-test on seed-level results, and makes its claim once. Guard metrics can veto, but there is
  no multi-arm design, interaction test, or correction across several studies.
- **"Better" only.** It cannot show two arms are equivalent.
- **The interval speaks for the items you ran.** By default it covers seed-to-seed variation on these
  evaluation items. For a claim about new items like these, set `Claim(covers="seeds_and_items")`
  and return `item_scores`; it needs many more items. With 0-or-1 scores and a baseline far from 50%
  right, that interval errs 3% to 10% of the time instead of 2.5%, and the summary warns.
- **It sees only what you hash.** The spec hash covers the evaluator's source, the arms, the splits,
  and the checks. A helper module, a config file, or a notebook changes silently unless a preflight
  check hashes it.
- **It runs your code in your process.** There is no scheduler, GPU provisioning, or retry. A long
  study is a series of `run_study` calls on the same directory.
- **A verdict is not a proof.** It is a decision under your declared noise, data, and code. Write a
  short paragraph next to the study that says why the metric and effect size matter.

[`ERROR_RATES.md`](ERROR_RATES.md) has the measured power and false-positive rates behind these
statements, with the commands that reproduce them.

## More

- [The Study reference](../../docs/docs/guides/study.md): every field, default, check line, and
  construction error.
- [`calibration/`](calibration/RESULTS.md): a full study on 20 Newsgroups with guards, a budget,
  and five hashed harness files. It was `KILLED` at the first screen after 20 of 60 runs.
- [`shapes.py`](shapes.py): four pure-Python evaluators (evaluation only, a classifier, a bigram
  language model, fine-tuning) over the same API.
- [`tests/oa/study/`](../../tests/oa/study): the crash, resume, budget, and ledger guarantees.
