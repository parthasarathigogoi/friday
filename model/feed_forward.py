"""The position-wise feed-forward network used in a Transformer block."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FeedForwardNetwork(nn.Module):
    """Apply Linear -> GELU -> Linear -> Dropout to each token independently.

    The same learned two-layer network is applied to every batch item and every
    sequence position. It changes feature values, but not batch or sequence
    dimensions.
    """

    def __init__(self, embedding_dim: int = 128, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.first_projection = nn.Linear(embedding_dim, hidden_dim)
        self.activation = nn.GELU()
        self.second_projection = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return a float tensor with the same shape as the batch-first input."""
        self._validate_inputs(inputs)
        hidden = self.first_projection(inputs)
        activated = self.activation(hidden)
        output = self.second_projection(activated)
        return self.dropout(output)

    def _validate_inputs(self, inputs: Tensor) -> None:
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a torch.Tensor.")
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch_size, sequence_length, embedding_dim).")
        if inputs.shape[-1] != self.embedding_dim:
            raise ValueError(f"expected embedding_dim {self.embedding_dim}, got {inputs.shape[-1]}.")
        if not inputs.is_floating_point():
            raise TypeError("FFN inputs must use a floating-point dtype.")
