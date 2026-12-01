"""Tests for PARTHA AI's custom causal multi-head self-attention."""

import unittest

import torch

from model.attention import CausalSelfAttention
from model.embeddings import get_device


class CausalSelfAttentionTests(unittest.TestCase):
    EMBEDDING_DIM = 128
    NUM_HEADS = 4

    def setUp(self) -> None:
        torch.manual_seed(7)
        self.device = get_device()
        self.inputs = torch.randn(2, 5, self.EMBEDDING_DIM, device=self.device)

    def test_output_shape_for_multiple_batches(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS).to(self.device)
        self.assertEqual(tuple(layer(self.inputs).shape), (2, 5, 128))

    def test_multiple_attention_heads_have_expected_shape(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS, dropout=0).to(self.device)
        _, probabilities = layer(self.inputs, return_attention=True)
        self.assertEqual(tuple(probabilities.shape), (2, 4, 5, 5))

    def test_causal_mask_sets_future_probabilities_to_zero(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS, dropout=0).to(self.device)
        _, probabilities = layer(self.inputs, return_attention=True)
        future_positions = torch.triu(torch.ones(5, 5, dtype=torch.bool, device=self.device), diagonal=1)
        self.assertTrue(torch.equal(probabilities[..., future_positions], torch.zeros_like(probabilities[..., future_positions])))

    def test_future_inputs_cannot_change_earlier_outputs(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS, dropout=0).to(self.device)
        layer.eval()
        changed_inputs = self.inputs.clone()
        changed_inputs[:, 4, :] += 1000
        original = layer(self.inputs)
        changed = layer(changed_inputs)
        self.assertTrue(torch.allclose(original[:, :4], changed[:, :4], atol=1e-5))

    def test_gradients_propagate(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS).to(self.device)
        inputs = self.inputs.clone().requires_grad_(True)
        layer(inputs).square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in layer.parameters()))

    def test_optimizer_updates_parameters(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS, dropout=0).to(self.device)
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.01)
        before = layer.query.weight.detach().clone()
        optimizer.zero_grad()
        layer(self.inputs).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, layer.query.weight.detach()))

    def test_cpu_execution_is_supported(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS).to("cpu")
        output = layer(torch.randn(1, 3, self.EMBEDDING_DIM))
        self.assertEqual(output.device.type, "cpu")

    def test_selected_device_execution(self) -> None:
        layer = CausalSelfAttention(self.EMBEDDING_DIM, self.NUM_HEADS).to(self.device)
        output = layer(self.inputs)
        self.assertEqual(output.device, self.device)


if __name__ == "__main__":
    unittest.main()
