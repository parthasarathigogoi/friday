"""Tests for PARTHA AI's independent Transformer feed-forward network."""

import unittest

import torch

from model.embeddings import get_device
from model.feed_forward import FeedForwardNetwork


class FeedForwardNetworkTests(unittest.TestCase):
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 512

    def setUp(self) -> None:
        torch.manual_seed(11)
        self.device = get_device()
        self.inputs = torch.randn(2, 10, self.EMBEDDING_DIM, device=self.device)

    def test_output_preserves_batch_and_sequence_shape(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM).to(self.device)
        self.assertEqual(tuple(network(self.inputs).shape), (2, 10, 128))

    def test_first_projection_expands_to_hidden_dimension(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM).to(self.device)
        self.assertEqual(tuple(network.first_projection(self.inputs).shape), (2, 10, 512))

    def test_gelu_activation_is_present_and_changes_values(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM, dropout=0).to(self.device)
        hidden = network.first_projection(self.inputs)
        activated = network.activation(hidden)
        self.assertIsInstance(network.activation, torch.nn.GELU)
        self.assertFalse(torch.equal(hidden, activated))

    def test_dropout_changes_outputs_only_while_training(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM, dropout=0.5).to(self.device)
        network.train()
        training_one = network(self.inputs)
        training_two = network(self.inputs)
        self.assertFalse(torch.equal(training_one, training_two))
        network.eval()
        evaluation_one = network(self.inputs)
        evaluation_two = network(self.inputs)
        self.assertTrue(torch.equal(evaluation_one, evaluation_two))

    def test_output_contains_no_nan_or_infinity(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM).to(self.device)
        self.assertTrue(bool(torch.isfinite(network(self.inputs)).all()))

    def test_gradients_propagate(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM).to(self.device)
        inputs = self.inputs.clone().requires_grad_(True)
        network(inputs).square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in network.parameters()))

    def test_optimizer_updates_parameters(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM, dropout=0).to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
        before = network.first_projection.weight.detach().clone()
        optimizer.zero_grad()
        network(self.inputs).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, network.first_projection.weight.detach()))

    def test_cpu_execution_is_supported(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM).to("cpu")
        output = network(torch.randn(1, 3, self.EMBEDDING_DIM))
        self.assertEqual(output.device.type, "cpu")

    def test_selected_device_execution(self) -> None:
        network = FeedForwardNetwork(self.EMBEDDING_DIM, self.HIDDEN_DIM).to(self.device)
        self.assertEqual(network(self.inputs).device, self.device)


if __name__ == "__main__":
    unittest.main()
