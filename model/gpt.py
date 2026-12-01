"""The complete small, randomly initialized GPT-style language model."""

from __future__ import annotations

from typing import Union

import torch
from torch import Tensor, nn

from model.embeddings import CombinedEmbedding
from model.normalization import LayerNormalization
from model.tokenizer import CustomTokenizer
from model.transformer import TransformerDecoderBlock


class GPTModel(nn.Module):
    """A decoder-only GPT assembled from PARTHA AI's custom components.

    ``vocab_size`` must come from the fitted local tokenizer. Use
    :meth:`from_tokenizer` to make that relationship explicit.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        hidden_dim: int = 512,
        max_sequence_length: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_sequence_length = max_sequence_length
        self.embeddings = CombinedEmbedding(vocab_size, embedding_dim, max_sequence_length)
        self.blocks = nn.ModuleList(
            [
                TransformerDecoderBlock(embedding_dim, num_heads, hidden_dim, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_normalization = LayerNormalization(embedding_dim)
        self.output_head = nn.Linear(embedding_dim, vocab_size)

    @classmethod
    def from_tokenizer(
        cls, tokenizer: CustomTokenizer, **model_settings: Union[int, float]
    ) -> "GPTModel":
        """Build a model whose output vocabulary exactly matches a fitted tokenizer."""
        if not tokenizer.is_fitted:
            raise ValueError("Fit or load the tokenizer before creating a GPTModel.")
        return cls(vocab_size=tokenizer.vocab_size, **model_settings)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Return unnormalized next-token logits of shape ``(batch, sequence, vocab)``."""
        self._validate_input_ids(input_ids)
        representations = self.embeddings(input_ids)
        for block in self.blocks:
            representations = block(representations)
        representations = self.final_normalization(representations)
        return self.output_head(representations)

    def _validate_input_ids(self, input_ids: Tensor) -> None:
        if not isinstance(input_ids, Tensor):
            raise TypeError("input_ids must be a torch.Tensor.")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch_size, sequence_length).")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long dtype.")
        if input_ids.shape[1] > self.max_sequence_length:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds maximum {self.max_sequence_length}."
            )
        if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.vocab_size):
            raise ValueError(f"token IDs must be between 0 and {self.vocab_size - 1}.")
