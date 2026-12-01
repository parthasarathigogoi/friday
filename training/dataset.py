"""Local text loading and next-token datasets for PARTHA AI."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset

from model.tokenizer import CustomTokenizer


class NextTokenDataset(Dataset):
    """Non-overlapping fixed-size examples for next-token prediction.

    For IDs ``[a, b, c, d]`` and a sequence length of 3, an item is
    ``inputs=[a, b, c]`` and ``targets=[b, c, d]``. Chunks are non-overlapping
    within a split; splitting happens before this class creates chunks.
    """

    def __init__(self, token_ids: Sequence[int], sequence_length: int) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        if len(token_ids) <= sequence_length:
            raise ValueError(
                "Not enough tokens for one next-token example; need at least sequence_length + 1."
            )
        self.token_ids = list(token_ids)
        self.sequence_length = sequence_length
        self.starts = list(range(0, len(self.token_ids) - sequence_length, sequence_length))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        start = self.starts[index]
        end = start + self.sequence_length
        inputs = torch.tensor(self.token_ids[start:end], dtype=torch.long)
        targets = torch.tensor(self.token_ids[start + 1 : end + 1], dtype=torch.long)
        return inputs, targets


def read_text_files(data_directory: Path) -> List[str]:
    """Read non-empty ``.txt`` files from a local data directory only."""
    if not data_directory.exists():
        raise FileNotFoundError(f"Training data directory does not exist: {data_directory}")
    texts = [path.read_text(encoding="utf-8") for path in sorted(data_directory.glob("*.txt"))]
    texts = [text for text in texts if text.strip()]
    if not texts:
        raise ValueError(f"No non-empty .txt training files found in {data_directory}.")
    return texts


def encode_and_split(
    texts: Iterable[str], tokenizer: CustomTokenizer, validation_fraction: float
) -> Tuple[List[int], List[int]]:
    """Encode local text and make a disjoint train/validation token split.

    The split occurs before windows are created, preventing overlapping windows
    from putting the same token sequence in both training and validation.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    combined_text = "\n".join(texts)
    token_ids = tokenizer.encode(combined_text, add_bos=True, add_eos=True)
    split_index = int(len(token_ids) * (1.0 - validation_fraction))
    train_ids, validation_ids = token_ids[:split_index], token_ids[split_index:]
    if not train_ids or not validation_ids:
        raise ValueError("Training and validation token splits must both be non-empty.")
    return train_ids, validation_ids


def build_datasets(
    texts: Iterable[str], tokenizer: CustomTokenizer, sequence_length: int, validation_fraction: float
) -> Tuple[NextTokenDataset, NextTokenDataset]:
    """Build separate train and validation next-token datasets."""
    train_ids, validation_ids = encode_and_split(texts, tokenizer, validation_fraction)
    try:
        return NextTokenDataset(train_ids, sequence_length), NextTokenDataset(validation_ids, sequence_length)
    except ValueError as error:
        raise ValueError(
            "The local corpus is too small for this sequence length after the disjoint train/validation split. "
            "Add more local text or reduce sequence_length."
        ) from error
