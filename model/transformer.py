"""A complete, custom GPT-style pre-normalization decoder block."""

from __future__ import annotations

from typing import Union

from torch import Tensor, nn

from model.attention import CausalSelfAttention
from model.feed_forward import FeedForwardNetwork
from model.normalization import PreNormResidualConnection


class TransformerDecoderBlock(nn.Module):
    """Apply causal attention and an FFN with independent pre-norm residual paths.

    The computation is:

    ``x1 = x + Attention(LayerNorm(x))``
    ``x2 = x1 + FeedForward(LayerNorm(x1))``
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 4,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.attention_residual = PreNormResidualConnection(embedding_dim, dropout)
        self.attention = CausalSelfAttention(embedding_dim, num_heads, dropout)
        self.feed_forward_residual = PreNormResidualConnection(embedding_dim, dropout)
        self.feed_forward = FeedForwardNetwork(embedding_dim, hidden_dim, dropout)

    def forward(
        self, inputs: Tensor, *, return_attention: bool = False
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        """Transform batch-first inputs with shape ``(batch, sequence, embedding)``."""
        self._validate_inputs(inputs)

        normalized_inputs = self.attention_residual.normalization(inputs)
        attention_output, probabilities = self.attention(normalized_inputs, return_attention=True)
        after_attention = self.attention_residual.residual(inputs, attention_output)
        output = self.feed_forward_residual(after_attention, self.feed_forward)

        if return_attention:
            return output, probabilities
        return output

    def _validate_inputs(self, inputs: Tensor) -> None:
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a torch.Tensor.")
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch_size, sequence_length, embedding_dim).")
        if inputs.shape[-1] != self.embedding_dim:
            raise ValueError(f"expected embedding_dim {self.embedding_dim}, got {inputs.shape[-1]}.")
        if not inputs.is_floating_point():
            raise TypeError("Transformer inputs must use a floating-point dtype.")
