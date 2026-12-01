"""Tests for local JSON personal knowledge storage and retrieval."""

import json
import tempfile
import unittest
from pathlib import Path

from memory.knowledge import PersonalKnowledgeStore
from memory.retrieval import LocalRetriever, answer_question, build_generation_prompt, respond_with_retrieval


def sample_profile() -> dict:
    return {
        "version": 1,
        "personal_profile": {"name": "Partha", "professional_profile": ""},
        "education": [{"institution": "Assam Down Town University", "degree": "B.Tech"}],
        "technical_skills": ["Python", "JavaScript"],
        "projects": [{"name": "Raftar", "description": "Local project", "technologies": ["Python"]}],
        "internship": [{"organization": "OM Industries", "start": "July 2025", "end": "September 2025"}],
        "certifications": [],
        "achievements": [],
        "career_interests": [],
    }


class PersonalKnowledgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "profile.json"
        self.store = PersonalKnowledgeStore(self.path)
        self.store.save(sample_profile())
        self.retriever = LocalRetriever(self.store)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_loads_json_knowledge_database(self) -> None:
        self.assertEqual(self.store.load()["personal_profile"]["name"], "Partha")

    def test_exact_keyword_and_related_category_search(self) -> None:
        internship = self.retriever.search("Tell me about OM Industries")
        skills = self.retriever.search("Which programming languages do I know?")
        self.assertEqual(internship[0].category, "internship")
        self.assertEqual(skills[0].category, "technical_skills")

    def test_project_fact_ranks_above_other_categories(self) -> None:
        facts = self.retriever.search("Explain my Raftar project")
        self.assertEqual(facts[0].category, "projects")
        self.assertIn("Raftar", facts[0].text)

    def test_unrelated_facts_are_not_in_education_context(self) -> None:
        context = self.retriever.context_for("What is my educational qualification?")
        self.assertIn("Assam Down Town University", context)
        self.assertNotIn("OM Industries", context)
        self.assertNotIn("Python", context)

    def test_missing_information_uses_non_fabricated_fallback(self) -> None:
        answer = answer_question("What is my GPA?", self.retriever)
        self.assertEqual(answer, "Information not available in the local personal knowledge database.")

    def test_response_pipeline_uses_facts_when_no_trained_model_is_declared(self) -> None:
        answer = respond_with_retrieval("Tell me about my internship", self.retriever)
        self.assertIn("OM Industries", answer)
        self.assertNotIn("Generated wording", answer)

    def test_add_update_delete_and_backup(self) -> None:
        self.store.add_project({"name": "New Project", "description": "A local test"})
        self.store.update_education(0, {"expected_graduation": "2027"})
        self.store.add_technical_skills(["SQL", "Python"])
        self.store.add_internship({"organization": "Local Company"})
        self.store.add_achievement("Local test achievement")
        removed = self.store.delete_item("achievements", 0)
        data = self.store.load()
        self.assertEqual(removed, "Local test achievement")
        self.assertEqual(data["education"][0]["expected_graduation"], "2027")
        self.assertIn("SQL", data["technical_skills"])
        self.assertEqual(len(data["projects"]), 2)
        self.assertTrue(self.store.backup_path.exists())

    def test_invalid_json_and_sensitive_fields_are_rejected(self) -> None:
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            self.store.load()
        unsafe = sample_profile()
        unsafe["personal_profile"]["api_key"] = "do-not-store"
        with self.assertRaisesRegex(ValueError, "Credential"):
            PersonalKnowledgeStore.validate(unsafe)

    def test_generation_prompt_contains_only_retrieved_context(self) -> None:
        context = self.retriever.context_for("Tell me about my internship", limit=1)
        prompt = build_generation_prompt("Tell me about my internship", context)
        self.assertIn("OM Industries", prompt)
        self.assertNotIn("Raftar", prompt)
        self.assertIn("only the retrieved personal facts", prompt)


if __name__ == "__main__":
    unittest.main()
