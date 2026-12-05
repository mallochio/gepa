"""Training and evaluation for the calibration study."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn

from examples.study.calibration.data import Dataset, Item, get_data, tokenize
from examples.study.calibration.metrics import evaluate
from examples.study.calibration.model import build_model
from gepa.oa.study.spec import EvaluationResult

BATCH_SIZE = 16
EVAL_BATCH = 128
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 0.01


def _loss_parts(logits: torch.Tensor, labels: torch.Tensor, candidate: dict[str, Any]) -> torch.Tensor:
    """Combine cross-entropy and an optional Brier auxiliary loss."""
    label_smoothing = float(candidate.get("label_smoothing", 0.0))
    cross_entropy = nn.functional.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    weight = float(candidate.get("brier_weight", 0.0))
    if weight == 0.0:
        return float(candidate.get("ce_weight", 1.0)) * cross_entropy
    probs = torch.softmax(logits, dim=1)
    one_hot = nn.functional.one_hot(labels, logits.size(1)).float()
    brier = ((probs - one_hot) ** 2).sum(dim=1).mean()
    return float(candidate.get("ce_weight", 1.0)) * cross_entropy + weight * brier


def train_model(candidate: dict[str, Any], data: Dataset, steps: int, seed: int) -> tuple[Any, float]:
    """Train one classifier and return it with its final batch loss."""
    model = build_model(len(data.stoi) + 2, data.fit_ids.size(1), seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    final_loss = 0.0
    for _ in range(steps):
        index = torch.randint(0, data.fit_ids.size(0), (BATCH_SIZE,), generator=generator)
        logits = model(data.fit_ids[index])
        loss = _loss_parts(logits, data.fit_labels[index], candidate)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        final_loss = float(loss.detach())
    return model, final_loss


def _encode_items(items: tuple[Item, ...], stoi: dict[str, int], seq_len: int) -> torch.Tensor:
    """Encode evaluation items into a padded token-id tensor."""
    rows = []
    for item in items:
        ids = [stoi.get(token, 1) for token in tokenize(item.text)][:seq_len]
        rows.append(ids + [0] * (seq_len - len(ids)))
    return torch.tensor(rows, dtype=torch.long)


def predict_logits(model: Any, items: tuple[Item, ...], stoi: dict[str, int], seq_len: int) -> torch.Tensor:
    """Return raw class logits for a tuple of evaluation items."""
    ids = _encode_items(items, stoi, seq_len)
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, ids.size(0), EVAL_BATCH):
            batches.append(model(ids[start : start + EVAL_BATCH]))
    return torch.cat(batches, dim=0)


def predict(model: Any, items: tuple[Item, ...], stoi: dict[str, int], seq_len: int) -> torch.Tensor:
    """Return softmax probabilities for a tuple of evaluation items."""
    return torch.softmax(predict_logits(model, items, stoi, seq_len), dim=1)


def train_and_evaluate(candidate: dict[str, Any], context: Any) -> Any:
    """Train one arm at one rung and score the rung's frozen split."""
    data = get_data()
    started = time.perf_counter()
    model, final_loss = train_model(candidate, data, int(context.rung.scale), context.seed)
    items = tuple(context.split.items)[: context.rung.examples]
    probs = predict(model, items, data.stoi, data.fit_ids.size(1))
    labels = torch.tensor([item.label for item in items], dtype=torch.long)
    metrics = evaluate(probs, labels)
    info = {
        "steps": int(context.rung.scale),
        "seed": context.seed,
        "arm": context.arm.name,
        "split": context.split.name,
        "final_batch_loss": final_loss,
        "wall_seconds": time.perf_counter() - started,
        "candidate": dict(candidate),
    }
    return EvaluationResult(metrics=metrics, info=info)
