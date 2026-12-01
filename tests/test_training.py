"""Small, local tests for PARTHA AI's next-token training pipeline."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from config import TrainingConfig
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer
from training.dataset import NextTokenDataset, build_datasets, encode_and_split
from training.train import calculate_loss, load_checkpoint, run_epoch, train_model


class TrainingPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "alpha beta gamma delta epsilon zeta. " * 24
        self.tokenizer = CustomTokenizer().fit([self.text])

    def test_next_token_inputs_and_targets_are_shifted(self) -> None:
        dataset = NextTokenDataset([0, 1, 2, 3, 4, 5, 6], sequence_length=3)
        inputs, targets = dataset[0]
        self.assertEqual(inputs.tolist(), [0, 1, 2])
        self.assertEqual(targets.tolist(), [1, 2, 3])

    def test_split_happens_before_dataset_windows(self) -> None:
        train_ids, validation_ids = encode_and_split([self.text], self.tokenizer, 0.25)
        train_dataset, validation_dataset = build_datasets([self.text], self.tokenizer, 4, 0.25)
        self.assertEqual(train_dataset.token_ids, train_ids)
        self.assertEqual(validation_dataset.token_ids, validation_ids)
        self.assertEqual(train_ids + validation_ids, self.tokenizer.encode(self.text, add_bos=True, add_eos=True))

    def test_dataloader_batches_have_expected_dimensions(self) -> None:
        dataset = NextTokenDataset(list(range(21)), sequence_length=4)
        inputs, targets = next(iter(DataLoader(dataset, batch_size=3)))
        self.assertEqual(tuple(inputs.shape), (3, 4))
        self.assertEqual(tuple(targets.shape), (3, 4))

    def test_loss_calculation_and_one_cpu_training_step(self) -> None:
        model = GPTModel.from_tokenizer(
            self.tokenizer, embedding_dim=16, num_heads=4, num_layers=1,
            hidden_dim=32, max_sequence_length=4, dropout=0,
        )
        dataset = NextTokenDataset(self.tokenizer.encode(self.text), sequence_length=4)
        loader = DataLoader(dataset, batch_size=2)
        inputs, targets = next(iter(loader))
        logits = model(inputs)
        loss = calculate_loss(logits, targets, self.tokenizer.pad_id)
        self.assertTrue(bool(torch.isfinite(loss)))
        optimizer = AdamW(model.parameters(), lr=0.01)
        before = model.output_head.weight.detach().clone()
        run_epoch(model, loader, optimizer, torch.device("cpu"), self.tokenizer.pad_id, 1.0)
        self.assertFalse(torch.equal(before, model.output_head.weight.detach()))

    def test_training_validation_checkpoint_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_directory = root / "data"
            data_directory.mkdir()
            (data_directory / "tiny.txt").write_text(self.text, encoding="utf-8")
            config = TrainingConfig(
                batch_size=2, epochs=1, sequence_length=4, data_directory=data_directory,
                checkpoint_directory=root / "checkpoints", embedding_dim=16, num_heads=4,
                num_layers=1, hidden_dim=32, dropout=0,
            )
            result = train_model(config, device=torch.device("cpu"))
            latest_path = config.checkpoint_directory / "latest.pt"
            best_path = config.checkpoint_directory / "best.pt"
            self.assertEqual(len(result.history), 1)
            self.assertTrue(latest_path.exists())
            self.assertTrue(best_path.exists())
            checkpoint = load_checkpoint(latest_path, torch.device("cpu"))
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertTrue(Path(checkpoint["tokenizer_path"]).exists())

            resumed = train_model(replace(config, epochs=2), resume_path=latest_path, device=torch.device("cpu"))
            self.assertEqual(resumed.start_epoch, 2)
            self.assertEqual(resumed.history[0]["epoch"], 2.0)

    def test_selected_device_training_step(self) -> None:
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        model = GPTModel.from_tokenizer(
            self.tokenizer, embedding_dim=16, num_heads=4, num_layers=1,
            hidden_dim=32, max_sequence_length=4, dropout=0,
        ).to(device)
        dataset = NextTokenDataset(self.tokenizer.encode(self.text), sequence_length=4)
        optimizer = AdamW(model.parameters(), lr=0.001)
        loss = run_epoch(
            model, DataLoader(dataset, batch_size=2), optimizer, device, self.tokenizer.pad_id, 1.0
        )
        self.assertTrue(torch.isfinite(torch.tensor(loss)))


if __name__ == "__main__":
    unittest.main()
