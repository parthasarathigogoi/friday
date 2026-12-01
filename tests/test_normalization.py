"""Tests for PARTHA AI layer normalization and residual connection utilities."""

import unittest

import torch
from torch import nn

from model.embeddings import get_device
from model.normalization import LayerNormalization, PreNormResidualConnection, ResidualConnection


class NormalizationTests(unittest.TestCase):
    EMBEDDING_DIM = 128

    def setUp(self) -> None:
        torch.manual_seed(17)
        self.device = get_device()
        self.inputs = torch.randn(2, 10, self.EMBEDDING_DIM, device=self.device)

    def test_layer_normalization_preserves_shape(self) -> None:
        layer = LayerNormalization(self.EMBEDDING_DIM).to(self.device)
        self.assertEqual(tuple(layer(self.inputs).shape), (2, 10, 128))

    def test_layer_normalization_has_near_zero_mean_and_unit_variance(self) -> None:
        layer = LayerNormalization(self.EMBEDDING_DIM).to(self.device)
        output = layer(self.inputs)
        means = output.mean(dim=-1)
        variances = output.var(dim=-1, unbiased=False)
        self.assertTrue(torch.allclose(means, torch.zeros_like(means), atol=1e-5))
        self.assertTrue(torch.allclose(variances, torch.ones_like(variances), atol=1e-4))

    def test_gamma_and_beta_are_learnable(self) -> None:
        layer = LayerNormalization(self.EMBEDDING_DIM).to(self.device)
        self.assertEqual(tuple(layer.gamma.shape), (128,))
        self.assertEqual(tuple(layer.beta.shape), (128,))
        self.assertTrue(layer.gamma.requires_grad)
        self.assertTrue(layer.beta.requires_grad)

    def test_residual_connection_preserves_shape(self) -> None:
        residual = ResidualConnection(dropout=0).to(self.device)
        self.assertEqual(tuple(residual(self.inputs, torch.ones_like(self.inputs)).shape), (2, 10, 128))

    def test_pre_norm_residual_accepts_a_sublayer(self) -> None:
        connection = PreNormResidualConnection(self.EMBEDDING_DIM, dropout=0).to(self.device)
        sublayer = nn.Linear(self.EMBEDDING_DIM, self.EMBEDDING_DIM).to(self.device)
        output = connection(self.inputs, sublayer)
        self.assertEqual(tuple(output.shape), (2, 10, 128))

    def test_gradients_propagate(self) -> None:
        connection = PreNormResidualConnection(self.EMBEDDING_DIM, dropout=0).to(self.device)
        sublayer = nn.Linear(self.EMBEDDING_DIM, self.EMBEDDING_DIM).to(self.device)
        inputs = self.inputs.clone().requires_grad_(True)
        connection(inputs, sublayer).square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in connection.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in sublayer.parameters()))

    def test_optimizer_updates_gamma(self) -> None:
        layer = LayerNormalization(self.EMBEDDING_DIM).to(self.device)
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.01)
        before = layer.gamma.detach().clone()
        optimizer.zero_grad()
        layer(self.inputs).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, layer.gamma.detach()))

    def test_no_nan_or_infinite_values(self) -> None:
        connection = PreNormResidualConnection(self.EMBEDDING_DIM, dropout=0).to(self.device)
        output = connection(self.inputs, lambda values: values * 2)
        self.assertTrue(bool(torch.isfinite(output).all()))

    def test_cpu_execution_is_supported(self) -> None:
        layer = LayerNormalization(self.EMBEDDING_DIM).to("cpu")
        self.assertEqual(layer(torch.randn(1, 3, 128)).device.type, "cpu")

    def test_selected_device_execution(self) -> None:
        layer = LayerNormalization(self.EMBEDDING_DIM).to(self.device)
        self.assertEqual(layer(self.inputs).device, self.device)


if __name__ == "__main__":
    unittest.main()
