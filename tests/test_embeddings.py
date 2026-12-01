"""Tests for PARTHA AI's randomly initialized embedding layers."""

import unittest

import torch

from model.embeddings import CombinedEmbedding, PositionalEmbedding, TokenEmbedding, get_device
from model.tokenizer import CustomTokenizer


class EmbeddingTests(unittest.TestCase):
    EMBEDDING_DIM = 128
    MAX_SEQUENCE_LENGTH = 128

    def setUp(self) -> None:
        self.device = get_device()
        self.vocab_size = CustomTokenizer().fit(["My name is Partha.", "PARTHA AI learns."]).vocab_size
        self.token_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long, device=self.device)

    def test_token_embedding_shape(self) -> None:
        layer = TokenEmbedding(self.vocab_size, self.EMBEDDING_DIM).to(self.device)
        self.assertEqual(tuple(layer(self.token_ids).shape), (2, 3, 128))

    def test_positional_embedding_shape(self) -> None:
        layer = PositionalEmbedding(self.MAX_SEQUENCE_LENGTH, self.EMBEDDING_DIM).to(self.device)
        self.assertEqual(tuple(layer(self.token_ids).shape), (2, 3, 128))

    def test_combined_embedding_shape_for_a_batch(self) -> None:
        layer = CombinedEmbedding(self.vocab_size, self.EMBEDDING_DIM, self.MAX_SEQUENCE_LENGTH).to(self.device)
        self.assertEqual(tuple(layer(self.token_ids).shape), (2, 3, 128))

    def test_sequence_length_limit(self) -> None:
        layer = CombinedEmbedding(self.vocab_size, max_sequence_length=3).to(self.device)
        too_long = torch.zeros((1, 4), dtype=torch.long, device=self.device)
        with self.assertRaisesRegex(ValueError, "exceeds maximum"):
            layer(too_long)

    def test_parameters_are_trainable_and_receive_gradients(self) -> None:
        layer = CombinedEmbedding(self.vocab_size, self.EMBEDDING_DIM, self.MAX_SEQUENCE_LENGTH).to(self.device)
        output = layer(self.token_ids)
        output.sum().backward()
        parameters = list(layer.parameters())
        self.assertTrue(all(parameter.requires_grad for parameter in parameters))
        self.assertTrue(all(parameter.grad is not None for parameter in parameters))


if __name__ == "__main__":
    unittest.main()
