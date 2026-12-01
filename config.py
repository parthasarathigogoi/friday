"""Configuration values for local PARTHA AI training."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class TrainingConfig:
    """Small, configurable defaults suitable for an Apple Silicon laptop."""

    batch_size: int = 8
    learning_rate: float = 3e-4
    epochs: int = 10
    weight_decay: float = 0.01
    sequence_length: int = 128
    gradient_clip_norm: float = 1.0
    random_seed: int = 42
    optimizer_name: str = "AdamW"
    loss_name: str = "CrossEntropyLoss"
    validation_fraction: float = 0.2
    data_directory: Path = Path("data")
    checkpoint_directory: Path = Path("checkpoints")
    embedding_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    hidden_dim: int = 512
    dropout: float = 0.1

    def to_dict(self) -> Dict[str, Any]:
        """Return a checkpoint-safe form with paths represented as strings."""
        values = asdict(self)
        values["data_directory"] = str(self.data_directory)
        values["checkpoint_directory"] = str(self.checkpoint_directory)
        return values
