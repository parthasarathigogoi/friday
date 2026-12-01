"""A dependency-free tokenizer written specifically for PARTHA AI."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable, List, Sequence


class CustomTokenizer:
    """Turn normalized words and punctuation into stable integer IDs.

    Words such as ``Partha`` remain one token, while punctuation such as ``.``
    is its own token. The vocabulary is learned only from strings passed to
    :meth:`fit`; it begins with four required special tokens.
    """

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)

    TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
    NO_SPACE_BEFORE = frozenset(".,!?;:)]}")
    NO_SPACE_AFTER = frozenset("([{")

    def __init__(self) -> None:
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize Unicode and whitespace while preserving letter case."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        return " ".join(unicodedata.normalize("NFC", text).split())

    def tokenize(self, text: str) -> List[str]:
        """Split normalized text into words/contractions and punctuation."""
        return self.TOKEN_PATTERN.findall(self.normalize(text))

    @property
    def is_fitted(self) -> bool:
        return bool(self.token_to_id)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self._special_id(self.PAD_TOKEN)

    @property
    def unk_id(self) -> int:
        return self._special_id(self.UNK_TOKEN)

    @property
    def bos_id(self) -> int:
        return self._special_id(self.BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self._special_id(self.EOS_TOKEN)

    def fit(self, texts: Iterable[str]) -> "CustomTokenizer":
        """Create a deterministic vocabulary from local training text."""
        vocabulary_tokens: set[str] = set()
        for text in texts:
            vocabulary_tokens.update(self.tokenize(text))

        vocabulary = list(self.SPECIAL_TOKENS) + sorted(vocabulary_tokens)
        self.token_to_id = {token: index for index, token in enumerate(vocabulary)}
        self.id_to_token = {index: token for token, index in self.token_to_id.items()}
        return self

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert text to IDs; unseen tokens safely become ``<unk>``."""
        self._require_fitted()
        ids = [self.token_to_id.get(token, self.unk_id) for token in self.tokenize(text)]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Convert IDs back to readable text, keeping unknown tokens visible."""
        self._require_fitted()
        tokens: list[str] = []
        hidden_tokens = {self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN}
        for token_id in token_ids:
            if not isinstance(token_id, int):
                raise TypeError("token IDs must be integers.")
            token = self.id_to_token.get(token_id, self.UNK_TOKEN)
            if skip_special_tokens and token in hidden_tokens:
                continue
            tokens.append(token)
        return self._join_tokens(tokens)

    def save(self, path: str | Path) -> None:
        """Save this learned vocabulary as human-readable JSON."""
        self._require_fitted()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 2, "token_to_id": self.token_to_id}
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CustomTokenizer":
        """Load a vocabulary created with :meth:`save`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        mapping = payload.get("token_to_id")
        if not isinstance(mapping, dict):
            raise ValueError("Tokenizer file does not contain token_to_id.")
        tokenizer = cls()
        tokenizer.token_to_id = {str(token): int(index) for token, index in mapping.items()}
        tokenizer.id_to_token = {index: token for token, index in tokenizer.token_to_id.items()}
        tokenizer._validate_vocabulary()
        return tokenizer

    def _join_tokens(self, tokens: Sequence[str]) -> str:
        result = ""
        previous = ""
        for token in tokens:
            if not result or token in self.NO_SPACE_BEFORE or previous in self.NO_SPACE_AFTER:
                result += token
            else:
                result += " " + token
            previous = token
        return result

    def _special_id(self, token: str) -> int:
        self._require_fitted()
        return self.token_to_id[token]

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Fit or load the tokenizer before using it.")

    def _validate_vocabulary(self) -> None:
        if set(self.SPECIAL_TOKENS) - set(self.token_to_id):
            raise ValueError("Tokenizer vocabulary is missing required special tokens.")
        if set(self.id_to_token) != set(range(len(self.token_to_id))):
            raise ValueError("Tokenizer IDs must be unique and consecutive from zero.")


# Compatibility alias for the first implementation of this project.
CharacterTokenizer = CustomTokenizer
