"""A tiny transformer text classifier sized for CPU studies."""

from __future__ import annotations

import torch
from torch import nn

D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
DROPOUT = 0.1
FEEDFORWARD = 128


class TinyTransformer(nn.Module):
    """A two-layer transformer with a learned class token."""

    def __init__(self, vocab_size: int, seq_len: int) -> None:
        """Build the embedding, transformer encoder, and classification head."""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=0)
        self.class_token = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        layer = nn.TransformerEncoderLayer(
            D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FEEDFORWARD,
            dropout=DROPOUT,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, N_LAYERS)
        self.head = nn.Linear(D_MODEL, 4)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of token ids."""
        class_token = self.class_token.expand(ids.size(0), -1, -1)
        hidden = torch.cat([class_token, self.embedding(ids)], dim=1)
        padding = torch.cat([torch.zeros(ids.size(0), 1, dtype=torch.bool), ids == 0], dim=1)
        encoded = self.encoder(hidden, src_key_padding_mask=padding)
        return self.head(encoded[:, 0])


def build_model(vocab_size: int, seq_len: int, seed: int) -> TinyTransformer:
    """Build a classifier after seeding every random source."""
    torch.manual_seed(seed)
    return TinyTransformer(vocab_size, seq_len)
