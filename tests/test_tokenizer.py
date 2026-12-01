"""Tests for PARTHA AI's custom, from-scratch tokenizer."""

import tempfile
import unittest
from pathlib import Path

from model.tokenizer import CustomTokenizer


class CustomTokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "My name is Partha."
        self.tokenizer = CustomTokenizer().fit(
            [self.text, "PARTHA AI learns language patterns.", "Python is a programming language."]
        )

    def test_sentence_splits_into_words_and_punctuation(self) -> None:
        self.assertEqual(self.tokenizer.tokenize(self.text), ["My", "name", "is", "Partha", "."])

    def test_encode_then_decode_recovers_sentence(self) -> None:
        token_ids = self.tokenizer.encode(self.text)
        self.assertTrue(all(isinstance(token_id, int) for token_id in token_ids))
        self.assertEqual(self.tokenizer.decode(token_ids), self.text)

    def test_unknown_word_uses_unk_id_and_stays_visible(self) -> None:
        token_ids = self.tokenizer.encode("My unknownword.")
        self.assertEqual(token_ids[1], self.tokenizer.unk_id)
        self.assertEqual(self.tokenizer.decode(token_ids), "My <unk>.")

    def test_special_tokens_can_frame_a_sequence(self) -> None:
        token_ids = self.tokenizer.encode(self.text, add_bos=True, add_eos=True)
        self.assertEqual(token_ids[0], self.tokenizer.bos_id)
        self.assertEqual(token_ids[-1], self.tokenizer.eos_id)
        self.assertEqual(self.tokenizer.decode(token_ids), self.text)

    def test_vocabulary_saves_and_loads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            self.tokenizer.save(path)
            restored = CustomTokenizer.load(path)
        self.assertEqual(restored.token_to_id, self.tokenizer.token_to_id)
        self.assertEqual(restored.encode(self.text), self.tokenizer.encode(self.text))


if __name__ == "__main__":
    unittest.main()
