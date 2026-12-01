"""A local next-token training loop for the custom PARTHA AI GPT model."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader

from config import TrainingConfig
from model.embeddings import get_device
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer
from training.dataset import build_datasets, read_text_files


@dataclass
class TrainingResult:
    """Useful outputs from a completed or resumed local training run."""

    model: GPTModel
    tokenizer: CustomTokenizer
    history: List[Dict[str, float]]
    start_epoch: int
    device: torch.device


def create_dataloaders(
    tokenizer: CustomTokenizer, config: TrainingConfig
) -> Tuple[DataLoader, DataLoader]:
    """Load local files, then make deterministic train/validation DataLoaders."""
    texts = read_text_files(config.data_directory)
    train_dataset, validation_dataset = build_datasets(
        texts, tokenizer, config.sequence_length, config.validation_fraction
    )
    generator = torch.Generator().manual_seed(config.random_seed)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_dataset, batch_size=config.batch_size, shuffle=False)
    return train_loader, validation_loader


def calculate_loss(logits: Tensor, targets: Tensor, pad_id: int) -> Tensor:
    """Calculate next-token cross entropy directly from raw model logits."""
    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError("logits must be 3D and targets must be 2D.")
    if logits.shape[:2] != targets.shape:
        raise ValueError("logits batch/sequence dimensions must match targets.")
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    return criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def run_epoch(
    model: GPTModel,
    data_loader: DataLoader,
    optimizer: Optional[Optimizer],
    device: torch.device,
    pad_id: int,
    gradient_clip_norm: float,
) -> float:
    """Run one train epoch when an optimizer is supplied, otherwise validate."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    batches = 0
    for input_ids, targets in data_loader:
        input_ids, targets = input_ids.to(device), targets.to(device)
        if is_training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(is_training):
            logits = model(input_ids)
            loss = calculate_loss(logits, targets, pad_id)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss encountered. Check training data and learning rate.")
            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        total_loss += loss.detach().item()
        batches += 1
    if batches == 0:
        raise ValueError("DataLoader contains no batches.")
    return total_loss / batches


def save_checkpoint(
    path: Path,
    model: GPTModel,
    optimizer: Optimizer,
    epoch: int,
    config: TrainingConfig,
    tokenizer_path: Path,
    best_validation_loss: float,
) -> None:
    """Save all state needed to continue trusted local training."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "config": config.to_dict(),
            "tokenizer_path": str(tokenizer_path.resolve()),
            "best_validation_loss": best_validation_loss,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> Dict:
    """Load a checkpoint created locally by :func:`save_checkpoint`.

    Only load checkpoints you trust: optimizer state is intentionally preserved
    so training can resume exactly.
    """
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Supports older PyTorch releases without weights_only.
        return torch.load(path, map_location=device)


def train_model(
    config: TrainingConfig, resume_path: Optional[Path] = None, device: Optional[torch.device] = None
) -> TrainingResult:
    """Train or resume a GPT model entirely from local text and random weights."""
    if config.epochs <= 0:
        raise ValueError("epochs must be positive.")
    torch.manual_seed(config.random_seed)
    selected_device = device or get_device()
    config.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    best_validation_loss = float("inf")

    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path, selected_device)
        tokenizer_path = Path(checkpoint["tokenizer_path"])
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer referenced by checkpoint is missing: {tokenizer_path}")
        tokenizer = CustomTokenizer.load(tokenizer_path)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_validation_loss = float(checkpoint["best_validation_loss"])
    else:
        texts = read_text_files(config.data_directory)
        tokenizer = CustomTokenizer().fit(texts)
        tokenizer_path = config.checkpoint_directory / "tokenizer.json"
        tokenizer.save(tokenizer_path)
        checkpoint = None

    train_loader, validation_loader = create_dataloaders(tokenizer, config)
    model = GPTModel.from_tokenizer(
        tokenizer,
        embedding_dim=config.embedding_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        hidden_dim=config.hidden_dim,
        max_sequence_length=config.sequence_length,
        dropout=config.dropout,
    ).to(selected_device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    print(f"Training on {selected_device}; train batches={len(train_loader)}, validation batches={len(validation_loader)}")
    history: List[Dict[str, float]] = []
    try:
        for epoch in range(start_epoch, config.epochs + 1):
            started_at = time.perf_counter()
            train_loss = run_epoch(
                model, train_loader, optimizer, selected_device, tokenizer.pad_id, config.gradient_clip_norm
            )
            validation_loss = run_epoch(
                model, validation_loader, None, selected_device, tokenizer.pad_id, config.gradient_clip_norm
            )
            duration = time.perf_counter() - started_at
            learning_rate = optimizer.param_groups[0]["lr"]
            metrics = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": learning_rate,
                "duration_seconds": duration,
            }
            history.append(metrics)
            print(
                f"Epoch {epoch}/{config.epochs} | train={train_loss:.4f} | "
                f"validation={validation_loss:.4f} | lr={learning_rate:.6f} | {duration:.2f}s"
            )
            latest_path = config.checkpoint_directory / "latest.pt"
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                save_checkpoint(
                    config.checkpoint_directory / "best.pt", model, optimizer, epoch, config,
                    tokenizer_path, best_validation_loss,
                )
            save_checkpoint(latest_path, model, optimizer, epoch, config, tokenizer_path, best_validation_loss)
    except RuntimeError as error:
        if selected_device.type == "mps" and ("out of memory" in str(error).lower() or "mps" in str(error).lower()):
            raise RuntimeError(
                "MPS training failed. Reduce batch_size or sequence_length, then try again."
            ) from error
        raise
    return TrainingResult(model, tokenizer, history, start_epoch, selected_device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PARTHA AI from random initialization using local text.")
    parser.add_argument("--resume", type=Path, help="Path to a trusted local checkpoint to resume.")
    arguments = parser.parse_args()
    train_model(TrainingConfig(), resume_path=arguments.resume)


if __name__ == "__main__":
    main()
