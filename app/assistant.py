"""Unified local assistant engine for GPT generation and personal retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from generation.generate import generate_text, load_model_and_tokenizer
from memory.knowledge import PersonalKnowledgeStore
from memory.retrieval import CATEGORY_KEYWORDS, LocalRetriever, RetrievedFact, normalize_text, respond_with_retrieval
from model.embeddings import get_device
from model.gpt import GPTModel
from model.tokenizer import CustomTokenizer


@dataclass
class AssistantResponse:
    """A transparent response whose reliability label is not a fabricated score."""

    answer: str
    question_type: str
    retrieved_facts: List[Dict[str, str]]
    model_used: bool
    checkpoint_loaded: bool
    confidence: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class ParthaAI:
    """Coordinate local retrieval and the custom GPT while keeping their data separate."""

    def __init__(
        self,
        checkpoint_path: Path = Path("checkpoints/best.pt"),
        knowledge_path: Path = Path("data/personal_profile.json"),
        max_history_messages: int = 20,
        device: Optional[torch.device] = None,
        model: Optional[GPTModel] = None,
        tokenizer: Optional[CustomTokenizer] = None,
        model_is_trained_for_retrieval: bool = False,
    ) -> None:
        if max_history_messages <= 0:
            raise ValueError("max_history_messages must be positive.")
        self.device = device or get_device()
        self.max_history_messages = max_history_messages
        self.model_is_trained_for_retrieval = model_is_trained_for_retrieval
        self.history: List[Dict[str, str]] = []
        self.store = PersonalKnowledgeStore(knowledge_path)
        self.retriever = LocalRetriever(self.store)
        self.knowledge_error: Optional[str] = None
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_loaded = False
        self.initialization_error: Optional[str] = None

        try:
            self.store.load()
        except (FileNotFoundError, ValueError) as error:
            self.knowledge_error = f"Could not load local personal knowledge: {error}"

        if model is not None or tokenizer is not None:
            if model is None or tokenizer is None:
                raise ValueError("Provide both model and tokenizer, or neither.")
            if model.vocab_size != tokenizer.vocab_size:
                raise ValueError("Provided model and tokenizer vocabularies are incompatible.")
            self.model = model.to(self.device).eval()
            return
        self._load_checkpoint_if_available(Path(checkpoint_path))

    def _load_checkpoint_if_available(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            self.initialization_error = (
                f"No trained checkpoint found at {checkpoint_path}. General generation requires training first."
            )
            return
        try:
            self.model, self.tokenizer, self.device = load_model_and_tokenizer(checkpoint_path, self.device)
            self.checkpoint_loaded = True
        except Exception as error:
            self.model = None
            self.tokenizer = None
            self.initialization_error = f"Could not load local checkpoint: {error}"

    def process_message(self, message: str) -> AssistantResponse:
        """Route one session message without persisting it to the knowledge database."""
        if not isinstance(message, str) or not message.strip():
            return AssistantResponse(
                "Please enter a non-empty message.", "invalid", [], False,
                self.checkpoint_loaded, "insufficient_information",
            )
        question = message.strip()
        question_type = self.route_question(question)
        facts = self.retriever.search(question) if question_type != "general" and not self.knowledge_error else []
        serialized_facts = [self._serialize_fact(fact) for fact in facts]

        if question_type != "general":
            if self.knowledge_error:
                answer = self.knowledge_error
                confidence = "insufficient_information"
                facts = []
                serialized_facts = []
            else:
                answer = respond_with_retrieval(
                    question, self.retriever, self.model, self.tokenizer,
                    model_is_trained_for_retrieval=self.model_is_trained_for_retrieval,
                )
                confidence = "verified_facts" if facts else "insufficient_information"
            response = AssistantResponse(
                answer, question_type, serialized_facts,
                self.model is not None and self.model_is_trained_for_retrieval and bool(facts),
                self.checkpoint_loaded, confidence,
            )
        else:
            response = self._respond_to_general_question(question)
        self._remember("user", question)
        self._remember("assistant", response.answer)
        return response

    def route_question(self, question: str) -> str:
        """Classify clear local profile categories before attempting generation."""
        tokens = set(normalize_text(question))
        for category, keywords in CATEGORY_KEYWORDS.items():
            if tokens.intersection(keywords):
                return category
        if tokens.intersection({"my", "me", "i"}):
            return "personal_profile"
        return "general"

    def clear_history(self) -> None:
        """Forget this session's in-memory conversation only."""
        self.history.clear()

    def _respond_to_general_question(self, question: str) -> AssistantResponse:
        if self.model is None or self.tokenizer is None:
            detail = self.initialization_error or "No trained checkpoint is available."
            return AssistantResponse(
                f"General generation is unavailable. {detail}", "general", [], False,
                self.checkpoint_loaded, "insufficient_information",
            )
        try:
            prompt = self._generation_prompt(question)
            answer = generate_text(self.model, self.tokenizer, prompt, max_new_tokens=100)
        except (RuntimeError, ValueError, TypeError) as error:
            return AssistantResponse(
                f"Generation failed: {error}", "general", [], False,
                self.checkpoint_loaded, "insufficient_information",
            )
        return AssistantResponse(answer, "general", [], True, self.checkpoint_loaded, "generated")

    def _generation_prompt(self, question: str) -> str:
        """Keep the current-session history inside the model's finite context budget."""
        if self.tokenizer is None or self.model is None:
            return question
        entries = self.history + [{"role": "user", "text": question}]
        selected: List[str] = []
        used_tokens = 0
        for entry in reversed(entries):
            line = f"{entry['role'].title()}: {entry['text']}"
            line_tokens = len(self.tokenizer.encode(line))
            if selected and used_tokens + line_tokens > self.model.max_sequence_length:
                break
            selected.append(line)
            used_tokens += line_tokens
        return "\n".join(reversed(selected))

    def _remember(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})
        maximum_entries = self.max_history_messages * 2
        if len(self.history) > maximum_entries:
            del self.history[:-maximum_entries]

    @staticmethod
    def _serialize_fact(fact: RetrievedFact) -> Dict[str, str]:
        return {"category": fact.category, "source": fact.source, "text": fact.text}
