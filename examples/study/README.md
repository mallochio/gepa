# Gauntlet: turn a research claim into a study that runs

> **Experimental.** `gepa.oa.study` is a research prototype. Its API may change, and a verdict is a
> decision under the assumptions you declare, not proof of a claim.

Gauntlet is a small Python layer around your own training and evaluation code. You write one
`Study`: the claim, the two things you compare, the data that may score them, the checks your code
must pass, and a ladder of runs that cost more as they go. Gauntlet runs the cheap rungs first,
stops as soon as the claim is hopeless, reads the held-out data once, and writes the verdict to a
tamper-evident ledger.

You need a little Python and some machine learning. The
[Study reference](../../docs/docs/guides/study.md) lists every field and message.

- [Install](#install)
- [Write your study from the template](#write-your-study-from-the-template)
- [Read the verdict](#read-the-verdict)
- [A lead's brief and researchers' variants](#a-leads-brief-and-researchers-variants)
- [Other language-model setups](#other-language-model-setups)
- [Limits](#limits)

## Install

```bash
git clone https://github.com/mallochio/gepa && cd gepa && git switch study
uv sync
uv pip install --index-url https://download.pytorch.org/whl/cpu torch numpy
```

Gauntlet itself needs only the standard library; torch is for the examples.
`uv run python -m examples.study.quickstart` checks a study around a fake evaluator in a second. Add
`--sheet` to print its spec sheet, or `--run` to run it into `runs/tiny-lift`, the ledger the guide's
reading example reads.

## Write your study from the template

[`template.py`](template.py) is a complete study that runs as is. A tiny character model, pretrained
on sums of 20 to 39, is fine-tuned on 160 sums of 0 to 19 written as text, such as `12+7=19;`. The
question is a common SFT choice: compute the loss on the answer characters only, or on every
character? The model and trainer are in [`lm_toy.py`](lm_toy.py). A full run takes about 15 seconds
on one CPU core.

Copy `template.py`, import your own model, data, and trainer in place of `lm_toy`, and replace the
five pieces whose docstrings start with "Replace". Keep `scored`, `rung_items`, and `main`.

| Replace | What it must do |
| --- | --- |
| `evaluate(candidate, context)` | Train and score **one arm at one rung and one seed**. Seed all randomness from `context.seed`, read the compute (here training steps) from `context.rung.scale`, and score only `rung_items(context)`. Return the metric through `scored`, which also records each item's score by id. |
| `splits()` | The development split, read by every rung but the last, and the held-out split, read only by the confirm rung. Give items a stable id and name it in `cluster_key`. |
| `no_training_leak` | An `@check("name")` function with no arguments: fail if any item the model trains on, including pretraining data you control, is in an evaluation split. |
| `mask_matches_arm` | An `@check` function of the arm's settings, returning `CheckResult(passed, detail)`: a cheap check of your own code for each way it could silently run a different experiment. A failed check stops the study as `INADMISSIBLE` before that rung trains. |
| `build_study()` | Why the study exists, the claim, the arms, the ladder, and your checks. |

```python
def evaluate(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Replace: train one arm for one seed at this rung's compute, then score the rung's items."""
    torch.manual_seed(context.seed)
    model = train(from_base(), TRAIN, int(context.rung.scale), context.seed, response_only=candidate["response_only"])
    return scored(answer_losses(model, rung_items(context)), "loss")
```

```python
def build_study(seeds: int = 6) -> Study:
    """Replace: why the study exists, the claim, the two arms, the ladder, and your checks."""
    return Study(
        name="sft-answer-only-loss",
        hypothesis="After 400 fine-tuning steps, loss on answer characters only gives lower held-out answer loss "
        "than loss on every character, for a tiny character model learning two-digit addition.",
        why="Prompt characters are copied input, so spending loss on them may slow learning the answer.",
        population="a tiny character model learning two-digit addition",
        baseline=Arm("all-characters", {"response_only": False}, change="loss on every character"),
        treatment=Arm("answer-only", {"response_only": True}, change="loss on answer characters only"),
        evaluator=evaluate,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder(screen(100), scale(200), confirm(400), seeds=seeds, items=120),
        checks=(no_training_leak, mask_matches_arm),
    )
```

- **The hypothesis** names the metric, both arms, the direction, the compute, and the population.
- **`why`, `population`, and each arm's `change`** are optional. The dry run and the verdict print
  them, so a reader need not open your training code.
- **`smallest_effect`** is the smallest improvement you would care about, in the metric's units. It
  sizes the study and sets the first screen's kill line. A smaller real effect can still be
  confirmed if the study reaches the confirm rung.
- **`expected_seed_sd`** is your guess at how much the difference between the arms varies from seed
  to seed. The dry run's pilot tells you whether it was sane.
- **`ladder`** runs a screen at 100 training steps, a scale rung at 200, and the confirm rung at
  400, each with `seeds` seeds scoring 120 items; `items` must divide evenly by the seed count. A
  rung's cost is its compute relative to the first rung, here 1, 2, and 4; pass `cost=` to a rung to
  set your own. Cost is the total for one rung's whole seed batch across both arms, not the cost of
  one run. `ladder(..., budget=...)` refuses to build a study whose rung costs sum past the budget,
  and at run time stops before a rung that measured costs left unaffordable; it is accounting, not a
  limit on what your code spends. Default costs such as 5/3 are not rounded, so set a budget with
  room to spare or pass round `cost=` values. A rung that needs `seed_cap` uses a written-out `Ladder`.
- **`checks`** adds core checks to yours: the splits do not overlap, and each project Python file
  your evaluator and checks import keeps its hash. A check's own code and the plain values it names
  directly are part of the spec; what it reads through an object, the environment, or another
  function's state is not, so write checks as plain functions of their inputs and put anything else,
  such as data, in a file listed under `harness=["data/train.jsonl"]`. Run with `-m`. Old form works.
  The two checks below show the boundary: the first is tracked, the second is not.

```python
from gepa.oa.study import CheckResult, check

LIMIT = 1

class Config:
    limit = 1

@check("my: limit is positive")
def tracked(settings):  # tracked: names the plain value LIMIT
    return CheckResult(LIMIT > 0, f"LIMIT {LIMIT}")

@check("my: config limit is positive")
def untracked(settings):  # not tracked: changing Config.limit at run time moves nothing
    return CheckResult(Config.limit > 0, f"limit {Config.limit}")
```

### Read your spec as a sheet

`print(build_study().sheet())` renders the Study as one Markdown page: why, hypothesis, population,
arms, claim, data, ladder, checks, the rules the runner enforces, and the spec hash. It runs nothing.
Share it for review, or give it to a coding agent instead of a hand-written Markdown spec: it comes
from the same object the runner enforces, so it cannot drift from the plan. Set `why`, `population`,
and each arm's `change` so the sheet says what the arms do without the reader opening your code.

### Run the dry run and act on it

```bash
uv run python -m examples.study.template --check
```

`study.check()` writes no ledger. It prints the claim, the plan, and simulated power, runs your
preflight checks, and, if the first rung's checks pass, a pilot: five training runs at the first rung
on seeds the study will not use. `study.check(pilot=False)` skips the pilot. Checks can call the
evaluator, so a check such as `deterministic_replay` can train even with the pilot off. Read:

```text
  claim        After 400 fine-tuning steps, loss on answer characters only gives lower held-out answer loss than loss on every character, for a tiny character model learning two-digit addition.
  metric       loss, lower is better; smallest effect 0.05
    whole ladder at 6 seeds: about 25% power (600 simulated studies); needs 11 seeds for 80%
    this ladder is a screen: 6 seeds explore cheaply, but a confirmatory claim needs 11 seeds per rung
  preflight    5 checks passed for each arm at every rung; checks may call the evaluator, which can spend compute and write files
  pilot        2 paired seeds 6-7 on screen; observed paired SD 0.04151
    all-characters: loss=0.9756 (required metrics present)
    answer-only: loss=0.8538 (required metrics present)
```

| The check says | Do this |
| --- | --- |
| `this ladder is a screen: 6 seeds ... needs 11 seeds` | Raise the seeds, or accept that this run is exploration. Here 120 items must divide by the seed count, so use 12. |
| `observed paired SD` far above `expected_seed_sd` | Raise the guess and check again. A two-seed SD is rough, so do not lower the guess on its strength. |
| `SHORT: split has N` | A rung asks for more items than its split holds. Fix the rung or the split. |
| `(missing loss)` | The evaluator does not return the claim's metric; the run would end `INADMISSIBLE`. |
| `pilot  <arm> raised ...` | The evaluator crashed. Fix it before spending compute. |
| `pilot split  warning: ...` | A hint: the evaluator scored half the development split like all of it, so it may ignore `context.split` and score development data at confirm. Read items from `context.split.items`. |
| `pilot seeds  warning: ...` | A hint: both pilot seeds scored the same. Pass `context.seed` to training; if the evaluator is deterministic, set `Claim(covers="seeds_and_items")`. |
| `warning: <n> held-out items match development items ...` | Items differ only in case or whitespace across the splits. Keep each in one split. |

### Run it

```bash
uv run python -m examples.study.template --seeds 12 --campaign runs/sft
```

```text
Gauntlet study: sft-answer-only-loss
Claim: After 400 fine-tuning steps, loss on answer characters only gives lower held-out answer loss than loss on every character, for a tiny character model learning two-digit addition.
Why this study: Prompt characters are copied input, so spending loss on them may slow learning the answer.
Population: a tiny character model learning two-digit addition
Arms: all-characters (loss on every character); answer-only (loss on answer characters only)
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

Answer-only loss was better on the development split at 100 and 200 steps and worse on the held-out
split at 400. A comparison at 100 steps alone would have reported the opposite. The confirm rung
changes both the compute and the split, so this verdict does not say which caused the reversal.

**A campaign holds every try at one question.** One campaign is one research question and the held-out items that answer it; start a new one for a new question or for new held-out items. If results from a held-out set you already opened shaped the new question, confirm it on fresh held-out data, because a second campaign folder does not know what the first one saw. `run_study(study, campaign="runs/sft")` runs each
spec in its own directory, named by the first 12 characters of its spec hash, and records each study
and each held-out opening in `runs/sft/campaign.jsonl`. Rerunning the same command prints the stored
verdict and runs nothing, and an interrupted run resumes where it stopped. A changed spec, even only
`--seeds 10`, gets a new directory but ends `INADMISSIBLE` before it runs anything, because this
held-out split already answered the question; a study with fresh held-out items runs. A ledger cut
back to before its held-out opening is refused the same way. A run directory inside a campaign joins it
even without `campaign=`. Outside every campaign, `run_study(study, run_dir)` works as before: one
directory holds one study and refuses a changed spec, and no other directory is checked. A run directory
takes one process at a time, with or without a campaign; a second process is refused at once. On Windows
neither lock is taken, so use one process per campaign, even when the processes would write to different
run directories, and one process per run directory outside a campaign.

## Read the verdict

Each rung line gives both arms' means, the effect (positive always means the treatment is better,
even for a lower-is-better metric), its 95% interval, and the gate's action. **Verdict** and **Why**
come from the ledger.

**A study opens the held-out split when it reaches the confirm rung, whatever its verdict.** After
that, a new study of this claim needs new held-out data, even if this one ended `KILLED` or
`INADMISSIBLE`. On a verified ledger, `open_confirm_split` raises an error and writes nothing after a
verdict or a terminal gate. The summary can miss a recorded opening if the evaluator crashed on the
held-out split, so after a failed or interrupted run count that study's own openings:

```python
from gepa.oa.study import Ledger
from examples.study.template import build_study

study = build_study(seeds=12)
print(Ledger.open(f"runs/sft/{study.spec_hash()[:12]}/ledger.jsonl").sealed_open_count())
```

Reading a finished run with `Ledger.open` is fine. To write to a run directory, use `run_study`, `open_confirm_split`, or `register_study`: `Ledger.open` and `Ledger.append` take no lock.

| Verdict | Meaning | What to do next |
| --- | --- | --- |
| `CONFIRMED` | The confirm rung's interval is entirely above zero. | Report the interval, not only the word: a confirmed effect can be smaller than `smallest_effect`. |
| `REFUTED` | The confirm interval is entirely below zero: the treatment is worse. | Report it. It is a result. |
| `INCONCLUSIVE` | The interval includes zero, a few seeds differed sharply from the rest, or a growing claim's slope was not shown. | A bigger study may answer it, with new held-out data. |
| `KILLED` | The first screen's interval cannot reach `smallest_effect`, or a guard metric got worse than allowed at any rung, including the confirm rung. | A first-screen kill says the effect at the screen's compute is smaller than you said matters. It may differ at more compute. |
| `UNPROMISING` | A screen measured no gain at all and stopped early. | Not a refutation; the interval may still include your effect. |
| `UNAFFORDABLE` | The budget or the power check says the next rung cannot answer the claim. | Plan more seeds, a larger budget, or a larger effect. |
| `INADMISSIBLE` | A rule was broken: a failed preflight, a crash, a spec that changed while the study was running, or a second look at the held-out data. | Fix the cause and start a new run directory. Do not edit the ledger. |

The reference has [every cause of every verdict](../../docs/docs/guides/study.md#verdicts).

## A lead's brief and researchers' variants

A `Brief` splits one question between a research lead and the researchers, people or agents. The lead
fixes the ends: the claim, the data and held-out data, the baseline, the checks, the ladder, a few
settings in `fixed`, the budget, and `breadth`. A person approves and freezes the brief at a terminal;
agents cannot approve. Researchers own the means: each idea is a variant of the treatment arm, declared
with a reason and a kill rule before it runs.

```python
brief = Brief(study=build_study(), campaign="runs/spacing", fixed={"exposures": 5}, budget=40, breadth=4)
brief.approve(by="Ana")                     # a person, at a terminal
study = brief.variant(Arm("expanding", {...}), reason="...", kill_if="...")
run_study(study)                            # dev rungs; held until 4 ideas have screened
brief.learned(study, "expanding gaps learned as badly as massed ones")
brief.promote(study, by="researcher 3")     # one variant faces the held-out data
print(brief.sheet())                        # the whole state a fresh researcher needs
```

[`briefs/`](briefs/README.md) holds three draft briefs, each with the Markdown plan a careful researcher
would write for the same work. To keep the held-out data away from the researchers' machines entirely,
serve it with `serve_referee` and put `Referee(url)` in place of the held-out `Split`.

## Other language-model setups

[`lm_setups.py`](lm_setups.py) holds three more studies on the same model, each under 15 seconds on CPU.

| Setup | Claim | The arms differ in | Rung scale | Toy verdict |
| --- | --- | --- | --- | --- |
| `template.py` | Loss on answer tokens only beats loss on every token | the loss mask | fine-tuning steps | `REFUTED` |
| `lora` | A rank-4 LoRA adapter beats full fine-tuning | which weights train, and the learning rate | fine-tuning steps | `KILLED` |
| `objective` | An extra next-next-token loss helps a model trained from scratch | the training objective | training steps | `KILLED` |
| `rl` | Group-relative advantages (as in GRPO) beat a batch-mean baseline | the policy-gradient advantage | RL steps | `KILLED` |

```bash
uv run python -m examples.study.lm_setups --setup objective --check
uv run python -m examples.study.lm_setups --setup objective --run-dir runs/objective
```

The `objective` study shows `smallest_effect` at work: the extra loss helped, with an interval from
+0.0301 to +0.0440, but the whole interval sat below the 0.05 the claim said would matter. `lora`
tests whether the adapter is **better**; Gauntlet cannot test that two arms are equivalent.

Gauntlet ships no trainers. For every setup **you write the evaluator** around your own training
code: a Hugging Face `Trainer`, TRL, or your own loop that takes `context.seed` and a step count from
`context.rung.scale`. The reference lists example check packs for SFT and RL.

### Prompt or program optimization with DSPy

For a fixed DSPy program and metric, `gepa.adapters.dspy_study` writes the evaluator for you; each
arm is an optimizer or the uncompiled program. Install `dspy==3.5.0` separately. This runs offline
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
print(run_study(study, campaign="runs").summary)
```

A rung's scale is the number of training examples the optimizer compiles on, and model calls are
the cost. A DSPy verdict also counts the choice of evaluation items, so the check plans with your
item count:

```text
    this claim needs about 394 held-out items and as many development items; with 394 of each it needs 4 seeds per rung for 80%
```

The same study as a file, [`examples/dspy_study/offline.py`](../dspy_study/offline.py), launches the
way the core template does: check first, then a campaign, then the verdict. From the repository root:

```bash
uv run --with dspy==3.5.0 --with-editable . python -m examples.dspy_study.offline --check
uv run --with dspy==3.5.0 --with-editable . python -m examples.dspy_study.offline --campaign runs/offline
```

[The DSPy layer's README](../../src/gepa/adapters/dspy_study/README.md) covers comparing two
optimizers, and [`examples/dspy_study/sentiment`](../dspy_study/sentiment/README.md) is a real
SST-2 study on a local model.

## Limits

- **Six seeds is a screen.** In simulation, six seeds per rung confirmed a true effect equal to
  `smallest_effect` about one time in four, with normally distributed seed noise at 0.8 times
  `smallest_effect`. `study.check()` prints the power of your plan and the seeds it needs.
- **Unstable training beats the skew check at few seeds.** When one seed in ten fails badly, a
  treatment that helps only on the development split ended `CONFIRMED` 14.6% of the time with six
  seeds and 4.7% with ten, against the 2.5% the design aims for. Six seeds often contain no failing
  seed for the check to see. If your training sometimes diverges, use at least ten seeds and read the
  per-seed results in the ledger.
- **Two arms, one metric, one look.** A study compares one baseline with one treatment using a
  paired t-test on seed-level results. Guard metrics can veto. There is no multi-arm design and no
  test of equivalence.
- **The interval speaks for the items you ran.** For a claim about new items like these, set
  `Claim(covers="seeds_and_items")` and return item scores; it needs many more items. With 0-or-1
  scores and a baseline far from 50% right, that interval errs 3% to 9% of the time instead of
  2.5%; the plan check warns before you register, when a larger held-out set can still fix it.
- **Some mistakes only warn.** The pilot flags an evaluator that ignores `context.split` or the
  seed, and the constructor flags items that differ only in case or whitespace. Paraphrased copies,
  a split ignored only at confirm, and a held-out split reused outside a campaign, in a second
  campaign, or after editing it, get through.
- **A campaign is a directory you control.** It does not protect against a second campaign folder, a run
  outside every campaign, never passing `campaign=`, deleting or cutting the end of `campaign.jsonl` (or
  editing its last line and recomputing that hash), a held-out set with one item changed (it counts as
  fresh). Outside a campaign, rerunning a finished study returns its stored verdict without checking any
  record. Only a process that holds the record and the held-out items out of your code's reach could stop
  these. A cut of the ledger after its held-out opening repeats the look outside a campaign; inside one it
  is refused, except that a crash after a held-out write and before its campaign record, followed by a cut
  of that ledger record, still repeats the look.
- **This is an input boundary, not a sandbox.** Gauntlet withholds held-out items from evaluator inputs before confirm. Code in the same process can still find them in files, module globals, or Python frames and objects.
- **It runs your code in your process.** There is no scheduler, GPU provisioning, or retry. A long
  study is a series of runs on the same directory.

[`ERROR_RATES.md`](ERROR_RATES.md) has every measured rate with the command that reproduces it.

The reference lists [two known limits of the hashing](../../docs/docs/guides/study.md#known-limits): run with `-m`, and absolute harness paths change the hash in another checkout.

## More

- [The Study reference](../../docs/docs/guides/study.md): every field, default, check line, and
  construction error, and `Search`, which lets `optimize_anything` find the treatment first.
- [`calibration/`](calibration/RESULTS.md): a full study on 20 Newsgroups with guards, a budget,
  and five hashed harness files.
- [`shapes.py`](shapes.py): four pure-Python evaluators over the same API.
