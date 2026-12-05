"""Synthetic fixed-arm evaluator for confirm-mode studies.

This adapter turns the item-level :class:`SyntheticEvaluator` into the
``(candidate, RunContext) -> EvaluationResult`` interface the runner expects.
Each rung and split has one six-cluster sample; a run selects one seed cluster
and returns that cluster's baseline or treatment mean. The treatment cluster
contains the known effect, so the runner can exercise the real gate, power,
and ledger paths without an LM or GPU.
"""

from __future__ import annotations

import random
from dataclasses import asdict

from gepa.oa.study.spec import EvaluationResult, RunContext
from gepa.oa.study.synthetic import PairedSample, SyntheticEffect, SyntheticEvaluator


class SyntheticArmEvaluator:
    """A deterministic two-arm evaluator backed by the synthetic item model."""

    def __init__(self, effect: SyntheticEffect, *, baseline_name: str = "baseline", seed: int = 0) -> None:
        self.effect = effect
        self.baseline_name = baseline_name
        self.seed = seed
        self._samples: dict[tuple[str, str], PairedSample] = {}

    def spec_fingerprint(self) -> dict[str, object]:
        return {
            "effect": asdict(self.effect),
            "baseline_name": self.baseline_name,
            "seed": self.seed,
        }

    def _sample(self, context: RunContext) -> PairedSample:
        key = (context.rung.label, context.split.fingerprint)
        if key not in self._samples:
            split_seed = int(context.split.fingerprint[:16], 16)
            rng = random.Random(self.seed + split_seed + sum(ord(character) for character in context.rung.label))
            self._samples[key] = SyntheticEvaluator(self.effect).sample(context.rung, rng)
        return self._samples[key]

    def _cluster_mean(self, sample: PairedSample, values: tuple[float, ...], cluster: int) -> float:
        selected = [
            value for value, cluster_id in zip(values, sample.cluster_ids, strict=True) if cluster_id == cluster
        ]
        return sum(selected) / len(selected)

    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        del candidate
        sample = self._sample(context)
        cluster = context.seed % context.rung.n_clusters
        if context.arm.name == self.baseline_name:
            score = self._cluster_mean(sample, sample.baseline, cluster)
        else:
            score = self._cluster_mean(sample, sample.treatment, cluster)
        return EvaluationResult(
            metrics={"score": score, "quality": score},
            info={"arm": context.arm.name, "rung": context.rung.label, "seed": context.seed},
        )
