"""Trainable token and positional embeddings for PARTHA AI.

All parameters in this module begin with PyTorch's fresh random initialization.
Nothing is loaded from a pretrained model or embedding file.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TokenEmbedding(nn.Module):
    """Look up one learned dense vector for every token ID."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Return vectors with shape ``(batch_size, sequence_length, embedding_dim)``."""
        _validate_token_ids(token_ids, self.embedding.num_embeddings)
        return self.embedding(token_ids)


class PositionalEmbedding(nn.Module):
    """Learn one vector for each position from 0 to ``max_sequence_length - 1``."""

    def __init__(self, max_sequence_length: int, embedding_dim: int) -> None:
        super().__init__()
        if max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        self.max_sequence_length = max_sequence_length
        self.embedding = nn.Embedding(max_sequence_length, embedding_dim)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Return position vectors matching a batch of token IDs."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length).")
        batch_size, sequence_length = token_ids.shape
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds maximum {self.max_sequence_length}."
            )
        position_ids = torch.arange(sequence_length, device=token_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        return self.embedding(position_ids)


class CombinedEmbedding(nn.Module):
    """Add token meaning vectors to learnable token-position vectors."""

    def __init__(self, vocab_size: int, embedding_dim: int = 128, max_sequence_length: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.token_embedding = TokenEmbedding(vocab_size, embedding_dim)
        self.positional_embedding = PositionalEmbedding(max_sequence_length, embedding_dim)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Embed a batch of IDs as ``token_vector + position_vector``."""
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.positional_embedding(token_ids)
        return token_vectors + position_vectors


def get_device() -> torch.device:
    """Choose Apple MPS when available; otherwise use CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _validate_token_ids(token_ids: Tensor, vocab_size: int) -> None:
    if not isinstance(token_ids, Tensor):
        raise TypeError("token_ids must be a torch.Tensor.")
    if token_ids.ndim != 2:
        raise ValueError("token_ids must have shape (batch_size, sequence_length).")
    if token_ids.dtype != torch.long:
        raise TypeError("token_ids must use torch.long dtype.")
    if token_ids.numel() and (token_ids.min() < 0 or token_ids.max() >= vocab_size):
        raise ValueError(f"token IDs must be between 0 and {vocab_size - 1}.")
