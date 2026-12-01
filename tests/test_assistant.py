"""Tests for the unified local PARTHA AI assistant engine."""

import tempfile
import unittest
from pathlib import Path

import torch

from app.assistant import ParthaAI
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer


PROFILE = """{
  "version": 1,
  "personal_profile": {"name": "Partha", "professional_profile": ""},
  "education": [{"institution": "Assam Down Town University", "degree": "B.Tech"}],
  "technical_skills": ["Python", "JavaScript"],
  "projects": [{"name": "Raftar", "description": "", "technologies": []}],
  "internship": [{"organization": "OM Industries", "start": "July 2025", "end": "September 2025"}],
  "certifications": [], "achievements": [], "career_interests": []
}"""


class ParthaAITests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.profile_path = Path(self.directory.name) / "profile.json"
        self.profile_path.write_text(PROFILE, encoding="utf-8")
        self.missing_checkpoint = Path(self.directory.name) / "missing.pt"

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_initialization_handles_missing_checkpoint(self) -> None:
        assistant = self._assistant()
        self.assertFalse(assistant.checkpoint_loaded)
        self.assertIn("No trained checkpoint", assistant.initialization_error)

    def test_personal_question_routes_to_verified_facts(self) -> None:
        response = self._assistant().process_message("Tell me about my internship.")
        self.assertEqual(response.question_type, "internship")
        self.assertIn("OM Industries", response.answer)
        self.assertEqual(response.confidence, "verified_facts")
        self.assertFalse(response.model_used)
        self.assertTrue(response.retrieved_facts)

    def test_general_question_requires_a_checkpoint(self) -> None:
        response = self._assistant().process_message("Write a poem about the moon.")
        self.assertEqual(response.question_type, "general")
        self.assertIn("General generation is unavailable", response.answer)
        self.assertEqual(response.confidence, "insufficient_information")

    def test_unknown_personal_question_does_not_fabricate(self) -> None:
        response = self._assistant().process_message("What is my GPA?")
        self.assertEqual(response.question_type, "personal_profile")
        self.assertEqual(response.answer, "Information not available in the local personal knowledge database.")
        self.assertEqual(response.retrieved_facts, [])

    def test_response_structure_history_and_clearing(self) -> None:
        assistant = self._assistant(max_history_messages=1)
        response = assistant.process_message("Which programming languages do I know?")
        self.assertEqual(
            set(response.to_dict()),
            {"answer", "question_type", "retrieved_facts", "model_used", "checkpoint_loaded", "confidence"},
        )
        assistant.process_message("Tell me about my internship.")
        self.assertEqual(len(assistant.history), 2)
        assistant.clear_history()
        self.assertEqual(assistant.history, [])

    def test_empty_message_and_missing_knowledge_are_safe(self) -> None:
        assistant = self._assistant()
        self.assertEqual(assistant.process_message("  ").question_type, "invalid")
        broken = ParthaAI(self.missing_checkpoint, Path(self.directory.name) / "missing.json")
        response = broken.process_message("Tell me about my internship")
        self.assertIn("Could not load local personal knowledge", response.answer)

    def test_loaded_tiny_model_can_route_general_generation_on_selected_device(self) -> None:
        tokenizer = CustomTokenizer().fit(["alpha beta gamma."])
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        model = GPTModel.from_tokenizer(
            tokenizer, embedding_dim=16, num_heads=4, num_layers=1, hidden_dim=32,
            max_sequence_length=8, dropout=0,
        ).to(device)
        assistant = ParthaAI(
            self.missing_checkpoint, self.profile_path, device=device, model=model, tokenizer=tokenizer
        )
        response = assistant.process_message("Continue alpha")
        self.assertEqual(response.question_type, "general")
        self.assertTrue(response.model_used)
        self.assertEqual(response.confidence, "generated")

    def _assistant(self, max_history_messages: int = 20) -> ParthaAI:
        return ParthaAI(self.missing_checkpoint, self.profile_path, max_history_messages, device=torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
