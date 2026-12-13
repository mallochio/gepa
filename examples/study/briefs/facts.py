"""A world of invented facts for the spacing and correction briefs, on the tiny character model in ``lm_toy``.

A fact is a three-digit key and a two-digit value written as ``347=52;``. No fact appears in pretraining or
in the filler, which is the addition sums the model already knows. A run trains the pretrained base model
for ``WINDOW`` steps on filler, showing every fact of the rung on the steps its schedule names. Its last
exposure is always step ``LAST``. Then it trains on filler and on new interfering facts for the rung's
interference steps. Forgetting is each fact's answer loss at the end minus its answer loss right after the
last exposure, in nats, so a fact that was learned worse is not counted as forgotten more.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from torch.nn import functional

from examples.study.lm_toy import PRETRAIN, TRAIN, TinyLM, answer_losses, encode, from_base

GAP_LIMIT = 256
LAST = 4 * GAP_LIMIT
WINDOW = LAST + 1
SHAPES = ("even", "expanding", "contracting", "random")


def facts(pool: int, count: int = 360) -> list[dict[str, str]]:
    """Return ``count`` invented facts with distinct keys, drawn from one pool so two briefs never share facts."""
    rng = random.Random(pool)
    keys = rng.sample(range(100, 1000), count)
    return [{"id": f"{key}", "prompt": f"{key}=", "answer": f"{rng.randrange(10, 100)};"} for key in keys]


def exposure_steps(candidate: dict[str, Any], seed: int) -> list[int]:
    """Return the steps a fact is shown on: ``exposures`` of them, the last at ``LAST``, spaced by the schedule.

    The schedule is a shape name or a function ``(gap, exposures, seed) -> gaps``, a researcher's own code.
    """
    gap, count, shape = int(candidate["gap"]), int(candidate["exposures"]), candidate.get("schedule", "even")
    if callable(shape):
        gaps = [int(step) for step in shape(gap, count, seed)]
    elif shape == "even":
        gaps = [gap] * (count - 1)
    elif shape == "expanding":
        gaps = [max(1, gap * 2**index // 2 ** (count - 2)) for index in range(count - 1)]
    elif shape == "contracting":
        gaps = [max(1, gap * 2 ** (count - 2 - index) // 2 ** (count - 2)) for index in range(count - 1)]
    elif shape == "random":
        rng = random.Random(seed)
        gaps = [rng.randint(1, 2 * gap) for _ in range(count - 1)]
    else:
        raise ValueError(f"unknown schedule {shape!r}; use one of {SHAPES} or a function")
    steps = [LAST]
    for step_gap in reversed(gaps):
        steps.insert(0, steps[0] - step_gap)
    return steps


def _wrong(fact: dict[str, str], kind: str, rng: random.Random) -> dict[str, str]:
    """Return the fact with a wrong value: one digit off, or any other two-digit value."""
    value = int(fact["answer"][:-1])
    if kind == "near":
        wrong = value + rng.choice((-1, 1)) if 10 < value < 99 else value + (1 if value == 10 else -1)
    else:
        wrong = rng.choice([other for other in range(10, 100) if other != value])
    return {**fact, "answer": f"{wrong};"}


def _step(model: TinyLM, optimizer: torch.optim.Optimizer, data: dict[str, torch.Tensor], pick: torch.Tensor) -> None:
    """Take one Adam step on the picked characters' next-character loss, answer characters only."""
    logits, _ = model(data["contexts"][pick])
    weights = data["response"][pick].float()
    loss = (functional.cross_entropy(logits, data["targets"][pick], reduction="none") * weights).sum()
    optimizer.zero_grad()
    (loss / weights.sum().clamp_min(1.0)).backward()
    optimizer.step()


def run(
    candidate: dict[str, Any], rows: list[dict[str, str]], interfering: list[dict[str, str]], steps: int, seed: int
) -> tuple[dict[str, float], dict[str, float]]:
    """Train one arm for one seed and return each fact's answer loss right after its last exposure and at the end."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = from_base()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    generator = torch.Generator().manual_seed(seed)
    filler = encode(TRAIN)
    right = encode(rows)
    wrong_count = int(candidate.get("wrong_first", 0))
    wrong = encode([_wrong(row, candidate.get("wrong", "random"), rng) for row in rows]) if wrong_count else None
    shown = exposure_steps(candidate, seed)
    taught_wrong = set(range(shown[0] - wrong_count, shown[0]))
    every = torch.arange(len(right["targets"]))
    for step in range(WINDOW):
        _step(model, optimizer, filler, torch.randint(len(filler["targets"]), (64,), generator=generator))
        if step in shown:
            _step(model, optimizer, right, every)
        elif wrong is not None and step in taught_wrong:
            _step(model, optimizer, wrong, every)
    after_last = answer_losses(model, rows)
    mixed = encode(TRAIN + interfering)
    for _ in range(steps):
        _step(model, optimizer, mixed, torch.randint(len(mixed["targets"]), (64,), generator=generator))
    return after_last, answer_losses(model, rows)


def forgetting(candidate: dict[str, Any], rows: list[dict[str, str]], interfering: list[dict[str, str]], steps: int, seed: int) -> dict[str, float]:
    """Return each fact's forgetting: answer loss at the end minus answer loss right after its last exposure."""
    after_last, end = run(candidate, rows, interfering, steps, seed)
    return {key: end[key] - after_last[key] for key in end}


def unseen(pool_rows: list[dict[str, str]]) -> list[str]:
    """Return the fact keys that appear in pretraining or filler prompts; it should be empty."""
    seen = {row["prompt"] for row in TRAIN + PRETRAIN}
    return sorted(row["id"] for row in pool_rows if row["prompt"] in seen)

