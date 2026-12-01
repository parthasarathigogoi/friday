"""Tests for PARTHA AI's custom GPT-style Transformer decoder block."""

import unittest

import torch

from model.attention import CausalSelfAttention
from model.embeddings import get_device
from model.feed_forward import FeedForwardNetwork
from model.transformer import TransformerDecoderBlock


class TransformerDecoderBlockTests(unittest.TestCase):
    EMBEDDING_DIM = 128
    NUM_HEADS = 4
    HIDDEN_DIM = 512

    def setUp(self) -> None:
        torch.manual_seed(23)
        self.device = get_device()
        self.inputs = torch.randn(2, 10, self.EMBEDDING_DIM, device=self.device)

    def test_output_shape(self) -> None:
        block = self._block().to(self.device)
        self.assertEqual(tuple(block(self.inputs).shape), (2, 10, 128))

    def test_multiple_batch_sizes(self) -> None:
        block = self._block().to(self.device)
        for batch_size in (1, 3):
            inputs = torch.randn(batch_size, 6, self.EMBEDDING_DIM, device=self.device)
            self.assertEqual(tuple(block(inputs).shape), (batch_size, 6, 128))

    def test_block_uses_existing_attention_and_ffn(self) -> None:
        block = self._block()
        self.assertIsInstance(block.attention, CausalSelfAttention)
        self.assertIsInstance(block.feed_forward, FeedForwardNetwork)

    def test_attention_is_causal_through_complete_block(self) -> None:
        block = self._block(dropout=0).to(self.device)
        block.eval()
        changed_inputs = self.inputs.clone()
        changed_inputs[:, -1, :] += 1000
        original = block(self.inputs)
        changed = block(changed_inputs)
        self.assertTrue(torch.allclose(original[:, :-1], changed[:, :-1], atol=1e-5))

    def test_attention_probabilities_have_no_future_leakage(self) -> None:
        block = self._block(dropout=0).to(self.device)
        _, probabilities = block(self.inputs, return_attention=True)
        future = torch.triu(torch.ones(10, 10, dtype=torch.bool, device=self.device), diagonal=1)
        self.assertTrue(torch.equal(probabilities[..., future], torch.zeros_like(probabilities[..., future])))

    def test_gradients_propagate_through_full_block(self) -> None:
        block = self._block().to(self.device)
        inputs = self.inputs.clone().requires_grad_(True)
        block(inputs).square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in block.parameters()))

    def test_optimizer_updates_block_parameters(self) -> None:
        block = self._block(dropout=0).to(self.device)
        optimizer = torch.optim.Adam(block.parameters(), lr=0.01)
        before = block.attention.query.weight.detach().clone()
        optimizer.zero_grad()
        block(self.inputs).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, block.attention.query.weight.detach()))

    def test_training_and_evaluation_modes_change_dropout_behavior(self) -> None:
        block = self._block(dropout=0.5).to(self.device)
        block.train()
        train_one, train_two = block(self.inputs), block(self.inputs)
        self.assertFalse(torch.equal(train_one, train_two))
        block.eval()
        eval_one, eval_two = block(self.inputs), block(self.inputs)
        self.assertTrue(torch.equal(eval_one, eval_two))

    def test_output_has_no_nan_or_infinity(self) -> None:
        block = self._block().to(self.device)
        self.assertTrue(bool(torch.isfinite(block(self.inputs)).all()))

    def test_cpu_fallback(self) -> None:
        block = self._block().to("cpu")
        self.assertEqual(block(torch.randn(1, 3, 128)).device.type, "cpu")

    def test_selected_device_execution(self) -> None:
        block = self._block().to(self.device)
        self.assertEqual(block(self.inputs).device, self.device)

    def _block(self, dropout: float = 0.1) -> TransformerDecoderBlock:
        return TransformerDecoderBlock(self.EMBEDDING_DIM, self.NUM_HEADS, self.HIDDEN_DIM, dropout)


if __name__ == "__main__":
    unittest.main()
