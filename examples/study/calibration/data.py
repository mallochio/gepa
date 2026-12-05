"""Frozen data, tokenizer, and splits for the calibration study."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from sklearn.datasets import fetch_20newsgroups

CATEGORIES = ("alt.atheism", "comp.os.ms-windows.misc", "rec.sport.baseball", "sci.space")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SEQ_LEN = 96
VOCAB_LIMIT = 12_000
MIN_COUNT = 2
PILOT_SIZE = 600
SEARCH_SIZE = 720
CONFIRM_SIZE = 720
SPLIT_SEED = 0
TORCH_THREADS = 2


@dataclass(frozen=True)
class Item:
    """One frozen evaluation document."""

    id: int
    text: str
    label: int
    cluster: str


@dataclass(frozen=True)
class Dataset:
    """Training tensors and the two frozen evaluation splits."""

    fit_ids: Any
    fit_labels: Any
    search: tuple[Item, ...]
    confirm: tuple[Item, ...]
    stoi: dict[str, int]
    traiseeds: frozenset[str]


def tokenize(text: str) -> list[str]:
    """Lowercase a document and split it into word tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def cluster_id(text: str) -> str:
    """Return a short content hash that identifies a document."""
    return hashlib.sha256(" ".join(tokenize(text)).encode()).hexdigest()[:16]


def _unique_documents(texts: list[str], labels: list[int], seen: set[str]) -> list[tuple[str, int, str]]:
    """Drop documents whose normalized text has already appeared."""
    documents: list[tuple[str, int, str]] = []
    for text, label in zip(texts, labels, strict=True):
        cluster = cluster_id(text)
        if cluster in seen:
            continue
        seen.add(cluster)
        documents.append((text, label, cluster))
    return documents


def _shuffled(documents: list[tuple[str, int, str]], seed: int) -> list[tuple[str, int, str]]:
    """Return a deterministically shuffled copy of the documents."""
    order = list(documents)
    random.Random(seed).shuffle(order)
    return order


def _vocabulary(documents: list[tuple[str, int, str]]) -> dict[str, int]:
    """Build the token vocabulary from the fit documents only."""
    counts: Counter[str] = Counter()
    for text, _, _ in documents:
        counts.update(tokenize(text))
    words = [word for word, count in counts.most_common(VOCAB_LIMIT) if count >= MIN_COUNT]
    return {word: index + 2 for index, word in enumerate(words)}


def _encode(text: str, stoi: dict[str, int]) -> list[int]:
    """Encode one document as a padded sequence of token ids."""
    ids = [stoi.get(token, 1) for token in tokenize(text)][:SEQ_LEN]
    return ids + [0] * (SEQ_LEN - len(ids))


def _items(documents: list[tuple[str, int, str]]) -> tuple[Item, ...]:
    """Convert documents into frozen evaluation items."""
    return tuple(Item(index, text, label, cluster) for index, (text, label, cluster) in enumerate(documents))


def _load() -> tuple[list[str], list[int], list[str], list[int]]:
    """Download or load the four-class 20 Newsgroups data."""
    train: Any = fetch_20newsgroups(subset="train", categories=list(CATEGORIES), remove=("headers", "footers", "quotes"))
    test: Any = fetch_20newsgroups(subset="test", categories=list(CATEGORIES), remove=("headers", "footers", "quotes"))
    return list(train.data), list(train.target), list(test.data), list(test.target)


@lru_cache(maxsize=1)
def get_data() -> Dataset:
    """Load, deduplicate, and freeze the training and evaluation data."""
    torch.set_num_threads(TORCH_THREADS)
    train_texts, train_labels, test_texts, test_labels = _load()
    seen: set[str] = set()
    documents = _unique_documents(train_texts, train_labels, seen)
    ordered = _shuffled(documents, SPLIT_SEED)
    pilot = ordered[:PILOT_SIZE]
    fit = ordered[PILOT_SIZE:]
    held_out = _unique_documents(test_texts, test_labels, seen)
    evaluation = _shuffled(held_out, SPLIT_SEED)
    stoi = _vocabulary(fit)
    fit_ids = torch.tensor([_encode(text, stoi) for text, _, _ in fit], dtype=torch.long)
    fit_labels = torch.tensor([label for _, label, _ in fit], dtype=torch.long)
    search = _items(evaluation[:SEARCH_SIZE])
    confirm = _items(evaluation[SEARCH_SIZE : SEARCH_SIZE + CONFIRM_SIZE])
    return Dataset(fit_ids, fit_labels, search, confirm, stoi, frozenset(item[2] for item in documents))
