"""Transparent, local keyword and TF-IDF-style retrieval for personal facts."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Optional

from memory.knowledge import PersonalKnowledgeStore


CATEGORY_KEYWORDS = {
    "personal_profile": {"name", "profile", "introduce", "introduction", "interview"},
    "education": {"education", "academic", "qualification", "degree", "university", "college", "graduation"},
    "technical_skills": {"skill", "skills", "technical", "programming", "language", "languages", "strongest"},
    "projects": {"project", "projects", "raftar", "digiclassroom", "loopit", "technology", "technologies"},
    "internship": {"internship", "work", "experience", "professional", "om", "industries"},
    "certifications": {"certification", "certificate", "course", "courses"},
    "achievements": {"achievement", "achievements", "award", "awards", "extracurricular"},
    "career_interests": {"career", "interest", "interests", "goal", "goals"},
}


def normalize_text(text: str) -> List[str]:
    """Return lowercase word tokens for transparent matching."""
    return re.findall(r"[\w.#+-]+", text.casefold())


@dataclass(frozen=True)
class RetrievedFact:
    category: str
    source: str
    text: str
    score: float

    def context_line(self) -> str:
        return f"[{self.source}] {self.text}"


class LocalRetriever:
    """Rank only facts in the JSON store using phrase, category, and token scores."""

    def __init__(self, store: PersonalKnowledgeStore) -> None:
        self.store = store

    def search(self, question: str, limit: int = 5) -> List[RetrievedFact]:
        if not isinstance(question, str) or not question.strip():
            return []
        if limit <= 0:
            raise ValueError("limit must be positive.")
        facts = list(self._facts())
        query_tokens = normalize_text(question)
        query_set = set(query_tokens)
        document_frequency = Counter(token for fact in facts for token in set(normalize_text(fact.text)))
        selected_categories = {
            category for category, keywords in CATEGORY_KEYWORDS.items() if query_set.intersection(keywords)
        }
        ranked: List[RetrievedFact] = []
        for fact in facts:
            fact_tokens = normalize_text(fact.text)
            fact_set = set(fact_tokens)
            overlap = query_set.intersection(fact_set)
            tfidf_score = sum(math.log((len(facts) + 1) / (document_frequency[token] + 1)) + 1 for token in overlap)
            phrase_score = 3.0 if question.casefold().strip() in fact.text.casefold() else 0.0
            category_score = 2.0 if fact.category in selected_categories else 0.0
            score = tfidf_score + phrase_score + category_score
            if score > 0:
                ranked.append(RetrievedFact(fact.category, fact.source, fact.text, score))
        return sorted(ranked, key=lambda fact: (-fact.score, fact.source, fact.text))[:limit]

    def context_for(self, question: str, limit: int = 5) -> str:
        """Build minimal labeled context from just the relevant retrieved facts."""
        return "\n".join(fact.context_line() for fact in self.search(question, limit))

    def _facts(self) -> Iterable[RetrievedFact]:
        data = self.store.load()
        profile = data["personal_profile"]
        for key, value in profile.items():
            if value:
                yield RetrievedFact("personal_profile", "Personal profile", f"{key.replace('_', ' ').title()}: {value}", 0)
        for category in ("education", "projects", "internship", "certifications", "achievements", "career_interests"):
            for index, item in enumerate(data[category]):
                text = _format_item(item)
                if text:
                    yield RetrievedFact(category, f"{category.replace('_', ' ').title()} #{index + 1}", text, 0)
        if data["technical_skills"]:
            yield RetrievedFact(
                "technical_skills", "Technical skills", "Technical skills: " + ", ".join(data["technical_skills"]), 0
            )


def build_generation_prompt(question: str, context: str) -> str:
    """Create a constrained prompt for a future suitably trained local GPT."""
    return (
        "Answer using only the retrieved personal facts below. If the facts do not answer the question, "
        "say that the information is not available.\n\n"
        f"Retrieved personal facts:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def answer_question(question: str, retriever: LocalRetriever, limit: int = 5) -> str:
    """Return a reliable fact-based fallback while the GPT is not trained for this task."""
    context = retriever.context_for(question, limit)
    if not context:
        return "Information not available in the local personal knowledge database."
    return "Retrieved personal facts:\n" + context


def respond_with_retrieval(
    question: str,
    retriever: LocalRetriever,
    model: Optional[object] = None,
    tokenizer: Optional[object] = None,
    *,
    model_is_trained_for_retrieval: bool = False,
    limit: int = 5,
) -> str:
    """Answer from retrieved facts, optionally asking a trained local model to phrase them.

    Fact fallback is the default because a randomly initialized or general-only
    model cannot be trusted to follow retrieved context. Even when generation is
    explicitly enabled, source facts are returned alongside its wording.
    """
    context = retriever.context_for(question, limit)
    if not context:
        return "Information not available in the local personal knowledge database."
    if not model_is_trained_for_retrieval or model is None or tokenizer is None:
        return "Retrieved personal facts:\n" + context

    # Imported only when a caller intentionally enables a suitably trained,
    # entirely local model. No remote service or pretrained model is involved.
    from generation.generate import generate_text

    prompt = build_generation_prompt(question, context)
    wording = generate_text(model, tokenizer, prompt, max_new_tokens=100, do_sample=False)
    return "Retrieved personal facts (authoritative):\n" + context + "\n\nGenerated wording:\n" + wording


def _format_item(item: object) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    return "; ".join(
        f"{str(key).replace('_', ' ')}: {value}" for key, value in item.items() if value not in (None, "", [], {})
    )
