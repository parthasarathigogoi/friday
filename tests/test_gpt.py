"""Tests for the complete randomly initialized PARTHA AI GPT architecture."""

import unittest

import torch

from model.embeddings import get_device
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer
from model.transformer import TransformerDecoderBlock


class GPTModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(29)
        self.device = get_device()
        self.tokenizer = CustomTokenizer().fit(
            ["My name is Partha.", "PARTHA AI learns local language patterns."]
        )
        self.inputs = torch.tensor([[4, 5, 6, 7, 8], [8, 7, 6, 5, 4]], dtype=torch.long, device=self.device)

    def test_output_shape_uses_tokenizer_vocabulary(self) -> None:
        model = self._model().to(self.device)
        logits = model(self.inputs)
        self.assertEqual(model.vocab_size, self.tokenizer.vocab_size)
        self.assertEqual(tuple(logits.shape), (2, 5, self.tokenizer.vocab_size))

    def test_different_batch_and_sequence_sizes(self) -> None:
        model = self._model().to(self.device)
        for batch_size, sequence_length in ((1, 1), (3, 7)):
            inputs = torch.randint(self.tokenizer.vocab_size, (batch_size, sequence_length), device=self.device)
            self.assertEqual(tuple(model(inputs).shape), (batch_size, sequence_length, self.tokenizer.vocab_size))

    def test_rejects_sequence_longer_than_configured_maximum(self) -> None:
        model = self._model(max_sequence_length=4).to(self.device)
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            model(torch.zeros((1, 5), dtype=torch.long, device=self.device))

    def test_logits_are_finite(self) -> None:
        model = self._model().to(self.device)
        self.assertTrue(bool(torch.isfinite(model(self.inputs)).all()))

    def test_future_tokens_cannot_change_earlier_logits(self) -> None:
        model = self._model(dropout=0).to(self.device)
        model.eval()
        changed_inputs = self.inputs.clone()
        changed_inputs[:, -1] = 9
        original_logits = model(self.inputs)
        changed_logits = model(changed_inputs)
        self.assertTrue(torch.allclose(original_logits[:, :-1], changed_logits[:, :-1], atol=1e-5))

    def test_gradients_flow_through_every_trainable_component(self) -> None:
        model = self._model().to(self.device)
        model(self.inputs).square().mean().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_optimizer_step_updates_model_parameters(self) -> None:
        model = self._model(dropout=0).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        before = model.output_head.weight.detach().clone()
        optimizer.zero_grad()
        model(self.inputs).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.output_head.weight.detach()))

    def test_model_uses_custom_decoder_blocks_and_random_initialization(self) -> None:
        first = self._model()
        second = self._model()
        self.assertTrue(all(isinstance(block, TransformerDecoderBlock) for block in first.blocks))
        self.assertFalse(torch.equal(first.output_head.weight, second.output_head.weight))

    def test_cpu_execution(self) -> None:
        model = self._model().to("cpu")
        inputs = torch.tensor([[4, 5, 6]], dtype=torch.long)
        self.assertEqual(model(inputs).device.type, "cpu")

    def test_selected_device_execution(self) -> None:
        model = self._model().to(self.device)
        self.assertEqual(model(self.inputs).device, self.device)

    def _model(self, **settings: int) -> GPTModel:
        return GPTModel.from_tokenizer(self.tokenizer, **settings)


if __name__ == "__main__":
    unittest.main()
