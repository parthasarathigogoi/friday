"""Mechanical generation tests using tiny random models, not language-quality tests."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.optim import AdamW

from config import TrainingConfig
from generation.generate import (
    apply_repetition_penalty,
    generate_token_ids,
    load_model_and_tokenizer,
    prepare_prompt_ids,
    top_k_filter,
)
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer
from training.train import save_checkpoint


class GenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(31)
        self.tokenizer = CustomTokenizer().fit(["alpha beta gamma delta epsilon."])
        self.model = GPTModel.from_tokenizer(
            self.tokenizer, embedding_dim=16, num_heads=4, num_layers=1,
            hidden_dim=32, max_sequence_length=4, dropout=0,
        )
        self.model.eval()

    def test_prompt_tokenization_and_empty_prompt(self) -> None:
        self.assertEqual(prepare_prompt_ids(self.tokenizer, "alpha beta"), self.tokenizer.encode("alpha beta"))
        self.assertEqual(prepare_prompt_ids(self.tokenizer, ""), [self.tokenizer.bos_id])

    def test_greedy_generation_uses_best_logit(self) -> None:
        alpha_id = self.tokenizer.token_to_id["alpha"]
        self._favor_token(alpha_id)
        output = generate_token_ids(self.model, self.tokenizer, "beta", max_new_tokens=2, do_sample=False)
        self.assertEqual(output[-2:], [alpha_id, alpha_id])

    def test_sampling_is_reproducible_with_seed(self) -> None:
        first = generate_token_ids(
            self.model, self.tokenizer, "alpha", max_new_tokens=4, do_sample=True, top_k=3, seed=99
        )
        second = generate_token_ids(
            self.model, self.tokenizer, "alpha", max_new_tokens=4, do_sample=True, top_k=3, seed=99
        )
        self.assertEqual(first, second)

    def test_temperature_and_top_k_validation_and_filtering(self) -> None:
        logits = torch.tensor([1.0, 5.0, 3.0])
        filtered = top_k_filter(logits, 2)
        self.assertTrue(torch.isneginf(filtered[0]))
        self.assertEqual(filtered[1].item(), 5.0)
        with self.assertRaisesRegex(ValueError, "temperature"):
            generate_token_ids(self.model, self.tokenizer, "alpha", temperature=0)

    def test_repetition_penalty_reduces_repeated_positive_logit(self) -> None:
        adjusted = apply_repetition_penalty(torch.tensor([1.0, 2.0]), [1], 2.0)
        self.assertEqual(adjusted.tolist(), [1.0, 1.0])

    def test_eos_stops_early(self) -> None:
        self._favor_token(self.tokenizer.eos_id)
        prompt_ids = prepare_prompt_ids(self.tokenizer, "alpha")
        output = generate_token_ids(self.model, self.tokenizer, "alpha", max_new_tokens=10, do_sample=False)
        self.assertEqual(output, prompt_ids + [self.tokenizer.eos_id])

    def test_maximum_new_token_limit(self) -> None:
        self._favor_token(self.tokenizer.token_to_id["alpha"])
        prompt_ids = prepare_prompt_ids(self.tokenizer, "beta")
        output = generate_token_ids(self.model, self.tokenizer, "beta", max_new_tokens=3, do_sample=False)
        self.assertEqual(len(output), len(prompt_ids) + 3)

    def test_context_is_truncated_to_model_limit(self) -> None:
        seen_lengths = []
        hook = self.model.register_forward_pre_hook(lambda _, arguments: seen_lengths.append(arguments[0].shape[1]))
        try:
            generate_token_ids(
                self.model, self.tokenizer, "alpha beta gamma delta epsilon alpha", max_new_tokens=3,
                do_sample=False,
            )
        finally:
            hook.remove()
        self.assertTrue(seen_lengths)
        self.assertTrue(all(length <= self.model.max_sequence_length for length in seen_lengths))

    def test_checkpoint_loading_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            self.tokenizer.save(tokenizer_path)
            config = TrainingConfig(
                sequence_length=4, checkpoint_directory=root, embedding_dim=16, num_heads=4,
                num_layers=1, hidden_dim=32, dropout=0,
            )
            optimizer = AdamW(self.model.parameters(), lr=0.001)
            checkpoint_path = root / "checkpoint.pt"
            save_checkpoint(checkpoint_path, self.model, optimizer, 1, config, tokenizer_path, 1.0)
            loaded_model, loaded_tokenizer, device = load_model_and_tokenizer(checkpoint_path, torch.device("cpu"))
            self.assertEqual(device.type, "cpu")
            self.assertEqual(loaded_tokenizer.token_to_id, self.tokenizer.token_to_id)
            self.assertFalse(loaded_model.training)

    def test_selected_device_generation(self) -> None:
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        model = self.model.to(device)
        output = generate_token_ids(model, self.tokenizer, "alpha", max_new_tokens=1, do_sample=False)
        self.assertGreater(len(output), 1)

    def _favor_token(self, token_id: int) -> None:
        with torch.no_grad():
            self.model.output_head.weight.zero_()
            self.model.output_head.bias.zero_()
            self.model.output_head.bias[token_id] = 10.0


if __name__ == "__main__":
    unittest.main()
