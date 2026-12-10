"""A tiny character-level language model, its data, and its training loops, for the studies in ``lm_setups``.

The task is two-number addition written as text, such as ``12+7=19;``. Everything runs on CPU in about
a second per training run. Replace this file with your own model, data, and trainer.
"""

from __future__ import annotations

import random
from functools import cache
from typing import Any

import torch
from torch import nn
from torch.nn import functional

torch.set_num_threads(1)

VOCAB = ".0123456789+=;"
INDEX = {char: index for index, char in enumerate(VOCAB)}
CONTEXT = 6
SUMS = [(a, b) for a in range(20) for b in range(20)]
PRETRAIN_SUMS = [(a, b) for a in range(20, 40) for b in range(20, 40)]
random.Random(0).shuffle(SUMS)
random.Random(0).shuffle(PRETRAIN_SUMS)
ROWS = [{"id": f"{a}+{b}", "prompt": f"{a}+{b}=", "answer": f"{a + b};"} for a, b in SUMS]
PRETRAIN = [{"id": f"{a}+{b}", "prompt": f"{a}+{b}=", "answer": f"{a + b};"} for a, b in PRETRAIN_SUMS]
TRAIN, DEV, HELD_OUT = ROWS[:160], ROWS[160:280], ROWS[280:]


def encode(rows: list[dict[str, str]]) -> dict[str, torch.Tensor]:
    """Turn rows into next-character examples: six context characters, the target, and the one after it."""
    contexts, targets, after, response, owner = [], [], [], [], []
    for number, row in enumerate(rows):
        text = row["prompt"] + row["answer"]
        padded = "." * CONTEXT + text
        for position in range(len(text)):
            contexts.append([INDEX[char] for char in padded[position : position + CONTEXT]])
            targets.append(INDEX[text[position]])
            after.append(INDEX[text[position + 1]] if position + 1 < len(text) else -100)
            response.append(position >= len(row["prompt"]))
            owner.append(number)
    return {
        "contexts": torch.tensor(contexts),
        "targets": torch.tensor(targets),
        "after": torch.tensor(after),
        "response": torch.tensor(response),
        "owner": torch.tensor(owner),
    }


class TinyLM(nn.Module):
    """Six embedded characters, one tanh layer with an optional LoRA adapter, and two output heads."""

    def __init__(self, rank: int = 0) -> None:
        """Build the layers; ``rank`` above zero adds a LoRA adapter to the hidden layer."""
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 16)
        self.hidden = nn.Linear(CONTEXT * 16, 128)
        self.out = nn.Linear(128, len(VOCAB))
        self.next_next = nn.Linear(128, len(VOCAB))
        self.lora_a = nn.Parameter(torch.randn(CONTEXT * 16, rank) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(rank, 128))

    def forward(self, contexts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return next-character logits and the auxiliary head's next-next-character logits."""
        embedded = self.embed(contexts).flatten(1)
        hidden = torch.tanh(self.hidden(embedded) + embedded @ self.lora_a @ self.lora_b)
        return self.out(hidden), self.next_next(hidden)


def loss_weights(data: dict[str, torch.Tensor], response_only: bool) -> torch.Tensor:
    """Return each character's weight in the loss: answer characters only, or every character."""
    return data["response"].float() if response_only else torch.ones(len(data["targets"]))


def train(model: TinyLM, rows: list[dict[str, str]], steps: int, seed: int, **options: Any) -> TinyLM:
    """Train with Adam on batches of 64 characters; options set lr, response_only, aux_weight, and params."""
    data = encode(rows)
    weights = loss_weights(data, options.get("response_only", False))
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(options.get("params", model.parameters()), lr=options.get("lr", 3e-3))
    for _ in range(steps):
        pick = torch.randint(len(weights), (64,), generator=generator)
        logits, extra = model(data["contexts"][pick])
        token_loss = functional.cross_entropy(logits, data["targets"][pick], reduction="none")
        loss = (token_loss * weights[pick]).sum() / weights[pick].sum().clamp_min(1.0)
        aux_weight = options.get("aux_weight", 0.0)
        if aux_weight > 0:
            loss = loss + aux_weight * functional.cross_entropy(extra, data["after"][pick], ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@cache
def base_weights() -> dict[str, torch.Tensor]:
    """Pretrain one base model on sums of 20 to 39, which share no problem with any split."""
    torch.manual_seed(0)
    model = train(TinyLM(), PRETRAIN, steps=1500, seed=0)
    return {name: value for name, value in model.state_dict().items() if not name.startswith("lora")}


def from_base(rank: int = 0) -> TinyLM:
    """Return a fresh model that starts from the pretrained base weights."""
    model = TinyLM(rank)
    model.load_state_dict(base_weights(), strict=False)
    return model


@cache
def sft_weights() -> dict[str, torch.Tensor]:
    """Fine-tune the base model on TRAIN once; RL starts from this checkpoint."""
    torch.manual_seed(0)
    return train(from_base(), TRAIN, steps=150, seed=0).state_dict()


def answer_losses(model: TinyLM, rows: list[dict[str, str]]) -> dict[str, float]:
    """Return each row's mean cross-entropy over its answer characters, in nats, keyed by row id."""
    data = encode(rows)
    with torch.no_grad():
        logits, _ = model(data["contexts"])
    losses = functional.cross_entropy(logits, data["targets"], reduction="none")
    scores = {}
    for number, row in enumerate(rows):
        mask = (data["owner"] == number) & data["response"]
        scores[row["id"]] = float(losses[mask].mean())
    return scores


def generate(model: TinyLM, prompts: list[str], generator: torch.Generator | None) -> tuple[list[str], torch.Tensor]:
    """Write up to three answer characters per prompt, sampled or greedy; return answers and log-probabilities."""
    texts, done = list(prompts), [False] * len(prompts)
    logprob = torch.zeros(len(prompts))
    for _ in range(3):
        contexts = torch.tensor([[INDEX[char] for char in ("." * CONTEXT + text)[-CONTEXT:]] for text in texts])
        logits, _ = model(contexts)
        logp = functional.log_softmax(logits, dim=1)
        if generator is None:
            chars = logits.argmax(dim=1)
        else:
            chars = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)
        active = torch.tensor([not finished for finished in done])
        logprob = logprob + logp.gather(1, chars[:, None]).squeeze(1) * active
        for index, char in enumerate(chars.tolist()):
            if not done[index]:
                texts[index] += VOCAB[char]
                done[index] = VOCAB[char] == ";"
    return [text[len(prompt) :] for text, prompt in zip(texts, prompts, strict=True)], logprob


def policy_gradient(model: TinyLM, steps: int, seed: int, advantage: str) -> TinyLM:
    """Sample four answers for each of 16 prompts per step, reward correct sums with 1, and take a policy-gradient step."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    sampler = random.Random(seed)
    for _ in range(steps):
        rows = [row for row in sampler.sample(TRAIN, 16) for _ in range(4)]
        answers, logprob = generate(model, [row["prompt"] for row in rows], generator)
        reward = torch.tensor([float(a == row["answer"]) for a, row in zip(answers, rows, strict=True)])
        groups = reward.view(16, 4)
        if advantage == "group":
            centered = (groups - groups.mean(dim=1, keepdim=True)).flatten()
        else:
            centered = reward - reward.mean()
        optimizer.zero_grad()
        (-(centered * logprob).mean()).backward()
        optimizer.step()
    return model
