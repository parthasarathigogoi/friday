# PARTHA AI

PARTHA AI is a small decoder-only GPT architecture built from randomly
initialized, local PyTorch components. It does not use pretrained models,
downloaded weights, hosted inference, or chatbot wrappers. It has not learned
language yet: training on suitable local text is a later phase.

## Architecture

`input_ids → token + position embeddings → N causal decoder blocks → final LayerNorm → logits`

Each decoder block uses pre-normalization:

```text
x1 = x + CausalAttention(LayerNorm(x))
x2 = x1 + FeedForward(LayerNorm(x1))
```

The default model has a 128-dimensional embedding, 4 attention heads, 2
decoder blocks, FFN hidden size 512, maximum sequence length 128, and dropout
0.1. Its vocabulary size is taken from the fitted custom tokenizer rather than
being hardcoded.

## Initialize the model

```python
from pathlib import Path

from model.embeddings import get_device
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer

tokenizer = CustomTokenizer().fit([Path("data/training.txt").read_text(encoding="utf-8")])
device = get_device()  # MPS on supported Apple Silicon, otherwise CPU
model = GPTModel.from_tokenizer(tokenizer).to(device)
```

The forward pass takes `torch.long` token IDs shaped
`(batch_size, sequence_length)` and returns raw logits shaped
`(batch_size, sequence_length, vocabulary_size)`. It does not apply softmax;
future training will pass those logits directly to cross-entropy loss.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

All components use CPU safely when MPS is unavailable. Move the model and its
input tensors to the same device; no CUDA-specific code is used.

## Training from local text

The next-token training pipeline uses only local `.txt` files in `data/`.
It fits the custom tokenizer to those files, splits the token stream into
disjoint training and validation portions before creating sequence windows, and
trains the randomly initialized GPT with AdamW and cross-entropy loss.

```bash
python3 -m training.train
```

Checkpoints are written to `checkpoints/`:

- `latest.pt`: state after the most recent epoch
- `best.pt`: state with the lowest validation loss
- `tokenizer.json`: exact vocabulary used by those checkpoints

Resume a trusted local checkpoint with:

```bash
python3 -m training.train --resume checkpoints/latest.pt
```

The supplied `data/training.txt` is only a small smoke-test sample. It is far
too small to teach useful language ability and will not satisfy the default
128-token context after validation splitting. Add a substantially larger,
legally usable local text corpus before meaningful training; keep personal CV
and project facts in their separate future knowledge store.

## Generate text from a trained checkpoint

Generation is autoregressive: PARTHA AI predicts one token, appends it to the
context, then repeats. It uses the model and the exact tokenizer saved with a
trusted local checkpoint.

```bash
python3 -m generation.generate --checkpoint checkpoints/best.pt
```

Type a prompt, then use `exit` or `quit` to end the interactive session. Common
settings include `--max-new-tokens 100`, `--temperature 0.8`, `--top-k 20`,
`--repetition-penalty 1.1`, `--seed 42`, and `--greedy`.

When the running prompt is longer than the model context length, generation
keeps only the newest allowed tokens. A checkpoint must exist before this
command can run. A randomly initialized or tiny-data model can generate token
sequences but does not understand language; train it on a suitable larger local
corpus before evaluating output quality.

## Personal knowledge and local retrieval

Personal facts live separately from model weights in
`data/personal_profile.json`. The default profile contains only details already
provided to the project; empty fields mean the information is unknown, not
inferred. No passwords, API keys, or credentials are allowed in this file.

Use `PersonalKnowledgeStore` to update data without retraining the model:

```python
from memory.knowledge import PersonalKnowledgeStore

store = PersonalKnowledgeStore()
store.add_project({"name": "Project name", "description": "Verified description", "technologies": ["Python"]})
store.add_technical_skills(["Verified skill"])
store.update_education(0, {"expected_graduation": "2027"})
```

Each update validates JSON and writes a `personal_profile.json.bak` backup
first. `LocalRetriever` ranks only local facts using normalized keyword,
phrase, category, and transparent TF-IDF-style matching. It labels every
returned fact with its source category and sends only those facts into a future
generation prompt—not the entire profile database.

Until the GPT is trained specifically to follow retrieved context reliably,
use `answer_question(question, retriever)` for an authoritative fact-based
response. `respond_with_retrieval()` is the separate retrieval-to-generation
pipeline: it builds a prompt from only the matching labeled facts, but defaults
to the same fact-based fallback until you explicitly provide a local model that
has been trained to follow retrieval context. Unknown questions return
“Information not available” rather than a guessed answer. Updating this JSON
database never changes GPT weights or requires retraining.

## Unified local assistant

`ParthaAI` connects the custom tokenizer/GPT, optional local checkpoint,
personal JSON store, and local retriever. It routes profile, education, skill,
project, internship, achievement, and career questions to retrieval. General
prompts go to the custom GPT only when a compatible trained checkpoint exists.
Conversation history is held only in memory for the current terminal session
and is trimmed before it can overrun model context.

Start the terminal assistant:

```bash
python3 -m app.main
```

Use `help`, `clear`, `exit`, or `quit` in the terminal. Supply a trained model
with `--checkpoint checkpoints/best.pt`; without one, personal questions still
return labeled verified facts, while general questions clearly state that
training is required. The assistant never treats conversation history as a
permanent personal fact source.
