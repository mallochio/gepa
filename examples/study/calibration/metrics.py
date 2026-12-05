"""Classification metrics used by the calibration study."""

from __future__ import annotations

import math
import statistics

import torch
from torch import nn

ECE_BINS = 15


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, bins: int = ECE_BINS) -> float:
    """Return top-label expected calibration error over equal-width bins."""
    confidence, prediction = probs.max(dim=1)
    correct = (prediction == labels).float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        upper = confidence < edges[index + 1] if index < bins - 1 else confidence <= edges[index + 1]
        mask = (confidence >= edges[index]) & upper
        if bool(mask.any()):
            total += float(mask.float().mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return total


def macro_f1(prediction: torch.Tensor, labels: torch.Tensor, classes: int = 4) -> float:
    """Return unweighted mean F1 across classes."""
    scores = []
    for label in range(classes):
        predicted = prediction == label
        actual = labels == label
        true_positive = float((predicted & actual).sum())
        denominator = float(predicted.sum() + actual.sum())
        scores.append(2.0 * true_positive / denominator if denominator else 0.0)
    return statistics.fmean(scores)


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Return the mean multiclass Brier score."""
    one_hot = nn.functional.one_hot(labels, probs.size(1)).float()
    return float(((probs - one_hot) ** 2).sum(dim=1).mean())


def evaluate(probs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Return the study metrics for one prediction tensor."""
    prediction = probs.argmax(dim=1)
    nll = float(nn.functional.nll_loss(torch.log(probs.clamp_min(1e-12)), labels))
    return {
        "ece": expected_calibration_error(probs, labels),
        "macro_f1": macro_f1(prediction, labels),
        "accuracy": float((prediction == labels).float().mean()),
        "nll": nll,
        "perplexity": math.exp(nll),
        "brier": brier_score(probs, labels),
        "confidence": float(probs.max(dim=1).values.mean()),
    }
