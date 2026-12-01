"""Autoregressive text generation for a locally trained PARTHA AI checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from model.embeddings import get_device
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer
from training.train import load_checkpoint


def prepare_prompt_ids(tokenizer: CustomTokenizer, prompt: str) -> List[int]:
    """Encode a prompt, using BOS when an empty prompt has no text tokens."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")
    prompt_ids = tokenizer.encode(prompt)
    return prompt_ids if prompt_ids else [tokenizer.bos_id]


def top_k_filter(logits: Tensor, top_k: Optional[int]) -> Tensor:
    """Set all but the largest ``top_k`` logits to negative infinity."""
    if logits.ndim != 1:
        raise ValueError("top_k_filter expects a 1-dimensional logits tensor.")
    if top_k is None:
        return logits
    if top_k <= 0:
        raise ValueError("top_k must be positive or None.")
    k = min(top_k, logits.numel())
    threshold = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < threshold, float("-inf"))


def apply_repetition_penalty(logits: Tensor, generated_ids: List[int], penalty: float) -> Tensor:
    """Reduce preference for tokens already emitted in this generation."""
    if penalty <= 0:
        raise ValueError("repetition_penalty must be positive.")
    if penalty == 1.0:
        return logits
    adjusted = logits.clone()
    for token_id in set(generated_ids):
        adjusted[token_id] = adjusted[token_id] / penalty if adjusted[token_id] > 0 else adjusted[token_id] * penalty
    return adjusted


@torch.no_grad()
def generate_token_ids(
    model: GPTModel,
    tokenizer: CustomTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = 40,
    do_sample: bool = True,
    repetition_penalty: float = 1.0,
    seed: Optional[int] = None,
) -> List[int]:
    """Generate token IDs one at a time from a custom local GPT model."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be zero or positive.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive or None.")
    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be positive.")
    if model.vocab_size != tokenizer.vocab_size:
        raise ValueError("Model and tokenizer vocabulary sizes do not match.")
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    device = next(model.parameters()).device
    generated_ids = prepare_prompt_ids(tokenizer, prompt)
    for _ in range(max_new_tokens):
        context_ids = generated_ids[-model.max_sequence_length :]
        input_ids = torch.tensor([context_ids], dtype=torch.long, device=device)
        final_logits = model(input_ids)[0, -1, :]
        final_logits = apply_repetition_penalty(final_logits, generated_ids, repetition_penalty)

        if do_sample:
            filtered_logits = top_k_filter(final_logits / temperature, top_k)
            probabilities = torch.softmax(filtered_logits, dim=-1)
            next_id = int(torch.multinomial(probabilities, num_samples=1).item())
        else:
            next_id = int(torch.argmax(final_logits).item())

        generated_ids.append(next_id)
        if next_id == tokenizer.eos_id:
            break
    return generated_ids


def generate_text(
    model: GPTModel, tokenizer: CustomTokenizer, prompt: str, **settings: object
) -> str:
    """Generate and decode text, including the normalized prompt context."""
    token_ids = generate_token_ids(model, tokenizer, prompt, **settings)
    return tokenizer.decode(token_ids)


def load_model_and_tokenizer(
    checkpoint_path: Path, device: Optional[torch.device] = None
) -> Tuple[GPTModel, CustomTokenizer, torch.device]:
    """Load a trusted local checkpoint and its exact tokenizer vocabulary."""
    selected_device = device or get_device()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model first, then use checkpoints/best.pt."
        )
    checkpoint = load_checkpoint(checkpoint_path, selected_device)
    tokenizer_path = Path(checkpoint.get("tokenizer_path", ""))
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Checkpoint tokenizer file is missing: {tokenizer_path}")
    tokenizer = CustomTokenizer.load(tokenizer_path)
    config = checkpoint.get("config", {})
    required_settings = ("embedding_dim", "num_heads", "num_layers", "hidden_dim", "sequence_length", "dropout")
    missing = [setting for setting in required_settings if setting not in config]
    if missing:
        raise ValueError(f"Checkpoint lacks required model configuration: {', '.join(missing)}")

    token_embedding = checkpoint["model_state"].get("embeddings.token_embedding.embedding.weight")
    if token_embedding is None or token_embedding.shape[0] != tokenizer.vocab_size:
        raise ValueError("Checkpoint weights and tokenizer vocabulary are incompatible.")
    model = GPTModel.from_tokenizer(
        tokenizer,
        embedding_dim=int(config["embedding_dim"]),
        num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]),
        hidden_dim=int(config["hidden_dim"]),
        max_sequence_length=int(config["sequence_length"]),
        dropout=float(config["dropout"]),
    ).to(selected_device)
    try:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint weights are incompatible with its saved model configuration.") from error
    model.eval()
    return model, tokenizer, selected_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Interact with a locally trained PARTHA AI checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of sampling.")
    arguments = parser.parse_args()
    model, tokenizer, device = load_model_and_tokenizer(arguments.checkpoint)
    print(f"PARTHA AI generation on {device}. Type 'exit' or 'quit' to stop.")
    while True:
        prompt = input("You> ").strip()
        if prompt.lower() in {"exit", "quit"}:
            break
        text = generate_text(
            model, tokenizer, prompt, max_new_tokens=arguments.max_new_tokens,
            temperature=arguments.temperature, top_k=arguments.top_k,
            do_sample=not arguments.greedy, repetition_penalty=arguments.repetition_penalty,
            seed=arguments.seed,
        )
        print(f"PARTHA AI> {text}")


if __name__ == "__main__":
    main()
