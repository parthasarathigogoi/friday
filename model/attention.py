"""From-scratch causal multi-head self-attention for PARTHA AI.

This module uses basic PyTorch tensor operations only; it does not use
``nn.MultiheadAttention`` or any pretrained Transformer component.
"""

from __future__ import annotations

import math
from typing import Union

import torch
from torch import Tensor, nn


class ScaledDotProductAttention(nn.Module):
    """Compute softmax(QK^T / sqrt(head_dim)) V with an optional causal mask."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: Tensor, keys: Tensor, values: Tensor, *, causal: bool = True) -> tuple[Tensor, Tensor]:
        """Return attention output and probabilities.

        Inputs have shape ``(batch, heads, sequence_length, head_dim)``.
        Each query position can attend only to its own and earlier key positions
        when ``causal`` is true.
        """
        if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
            raise ValueError("queries, keys, and values must all be 4-dimensional tensors.")
        if queries.shape != keys.shape or queries.shape != values.shape:
            raise ValueError("queries, keys, and values must have identical shapes.")
        if queries.shape[-1] == 0:
            raise ValueError("head_dim must be positive.")

        head_dim = queries.shape[-1]
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(head_dim)
        if causal:
            sequence_length = queries.shape[-2]
            mask = torch.ones(
                (sequence_length, sequence_length), dtype=torch.bool, device=queries.device
            ).tril()
            scores = scores.masked_fill(~mask, float("-inf"))

        probabilities = torch.softmax(scores, dim=-1)
        output = torch.matmul(self.dropout(probabilities), values)
        return output, probabilities


class CausalSelfAttention(nn.Module):
    """Project inputs into Q/K/V, attend causally in parallel heads, then project out."""

    def __init__(self, embedding_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.attention = ScaledDotProductAttention(dropout)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self, inputs: Tensor, *, return_attention: bool = False
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        """Attend over a batch-first input of shape ``(batch, sequence, embedding)``."""
        self._validate_inputs(inputs)
        batch_size, sequence_length, _ = inputs.shape
        queries = self._split_heads(self.query(inputs), batch_size, sequence_length)
        keys = self._split_heads(self.key(inputs), batch_size, sequence_length)
        values = self._split_heads(self.value(inputs), batch_size, sequence_length)

        attended, probabilities = self.attention(queries, keys, values, causal=True)
        merged = attended.transpose(1, 2).contiguous().view(batch_size, sequence_length, self.embedding_dim)
        output = self.output_projection(merged)
        if return_attention:
            return output, probabilities
        return output

    def _split_heads(self, tensor: Tensor, batch_size: int, sequence_length: int) -> Tensor:
        return tensor.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)

    def _validate_inputs(self, inputs: Tensor) -> None:
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a torch.Tensor.")
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch_size, sequence_length, embedding_dim).")
        if inputs.shape[-1] != self.embedding_dim:
            raise ValueError(f"expected embedding_dim {self.embedding_dim}, got {inputs.shape[-1]}.")
        if not inputs.is_floating_point():
            raise TypeError("attention inputs must use a floating-point dtype.")
