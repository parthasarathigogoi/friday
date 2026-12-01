"""Layer normalization and residual utilities for PARTHA AI decoder blocks."""

from __future__ import annotations

from typing import Callable

from torch import Tensor, nn


class LayerNormalization(nn.Module):
    """Normalize each token's embedding features with trainable scale and bias.

    PyTorch initializes gamma (scale) to one and beta (bias) to zero. This is
    the standard non-pretrained initialization: the layer initially preserves
    normalized values, then learns its own scale and offset during training.
    """

    def __init__(self, embedding_dim: int = 128, eps: float = 1e-5) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        self.embedding_dim = embedding_dim
        self.layer_norm = nn.LayerNorm(embedding_dim, eps=eps, elementwise_affine=True)

    @property
    def gamma(self) -> nn.Parameter:
        """The learned feature-wise scale parameter."""
        return self.layer_norm.weight

    @property
    def beta(self) -> nn.Parameter:
        """The learned feature-wise bias parameter."""
        return self.layer_norm.bias

    def forward(self, inputs: Tensor) -> Tensor:
        """Normalize a batch-first ``(batch, sequence, embedding)`` tensor."""
        _validate_embeddings(inputs, self.embedding_dim)
        return self.layer_norm(inputs)


class ResidualConnection(nn.Module):
    """Add a sublayer result back to its input: ``input + dropout(result)``."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Tensor, sublayer_output: Tensor) -> Tensor:
        """Return a residual sum while requiring an exactly matching shape."""
        if not isinstance(inputs, Tensor) or not isinstance(sublayer_output, Tensor):
            raise TypeError("inputs and sublayer_output must be torch.Tensor instances.")
        if inputs.shape != sublayer_output.shape:
            raise ValueError("inputs and sublayer_output must have identical shapes.")
        return inputs + self.dropout(sublayer_output)


class PreNormResidualConnection(nn.Module):
    """Prepare GPT pre-norm composition: ``x + sublayer(LayerNorm(x))``."""

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.1, eps: float = 1e-5) -> None:
        super().__init__()
        self.normalization = LayerNormalization(embedding_dim, eps=eps)
        self.residual = ResidualConnection(dropout)

    def forward(self, inputs: Tensor, sublayer: Callable[[Tensor], Tensor]) -> Tensor:
        """Normalize, call a supplied attention/FFN sublayer, then add input."""
        normalized = self.normalization(inputs)
        sublayer_output = sublayer(normalized)
        return self.residual(inputs, sublayer_output)


def _validate_embeddings(inputs: Tensor, embedding_dim: int) -> None:
    if not isinstance(inputs, Tensor):
        raise TypeError("inputs must be a torch.Tensor.")
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (batch_size, sequence_length, embedding_dim).")
    if inputs.shape[-1] != embedding_dim:
        raise ValueError(f"expected embedding_dim {embedding_dim}, got {inputs.shape[-1]}.")
    if not inputs.is_floating_point():
        raise TypeError("normalization inputs must use a floating-point dtype.")
