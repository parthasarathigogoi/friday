"""JSON-backed local storage for PARTHA AI personal facts."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List


REQUIRED_CATEGORIES = (
    "personal_profile",
    "education",
    "technical_skills",
    "projects",
    "internship",
    "certifications",
    "achievements",
    "career_interests",
)
LIST_CATEGORIES = set(REQUIRED_CATEGORIES) - {"personal_profile"}
SENSITIVE_FIELD_NAMES = {"password", "secret", "api_key", "apikey", "token", "credential", "private_key"}


class PersonalKnowledgeStore:
    """Manage structured personal facts independently from model weights."""

    def __init__(self, path: Path = Path("data/personal_profile.json")) -> None:
        self.path = Path(path)

    def load(self) -> Dict[str, Any]:
        """Load and validate the local JSON profile."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(f"Personal knowledge file does not exist: {self.path}")
        except json.JSONDecodeError as error:
            raise ValueError(f"Personal knowledge file contains invalid JSON: {self.path}") from error
        self.validate(data)
        return data

    def save(self, data: Dict[str, Any]) -> None:
        """Validate and save data, keeping a replaceable `.bak` backup first."""
        self.validate(data)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            shutil.copy2(self.path, self.backup_path)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @property
    def backup_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".bak")

    def add_project(self, project: Dict[str, Any]) -> None:
        if not isinstance(project, dict) or not str(project.get("name", "")).strip():
            raise ValueError("A project must be a dictionary with a non-empty name.")
        self._add_record("projects", project)

    def update_education(self, index: int, updates: Dict[str, Any]) -> None:
        self._update_record("education", index, updates)

    def add_technical_skills(self, skills: List[str]) -> None:
        if not skills or not all(isinstance(skill, str) and skill.strip() for skill in skills):
            raise ValueError("skills must be a non-empty list of strings.")
        data = self.load()
        current = data["technical_skills"]
        for skill in skills:
            if skill not in current:
                current.append(skill)
        self.save(data)

    def add_internship(self, experience: Dict[str, Any]) -> None:
        if not isinstance(experience, dict) or not str(experience.get("organization", "")).strip():
            raise ValueError("An internship record needs a non-empty organization.")
        self._add_record("internship", experience)

    def add_achievement(self, achievement: Any) -> None:
        if not isinstance(achievement, (str, dict)) or not achievement:
            raise ValueError("achievement must be a non-empty string or dictionary.")
        self._add_record("achievements", achievement)

    def delete_item(self, category: str, index: int) -> Any:
        """Remove an indexed list item and return its removed value."""
        if category not in LIST_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(sorted(LIST_CATEGORIES))}")
        data = self.load()
        try:
            removed = data[category].pop(index)
        except (IndexError, TypeError) as error:
            raise IndexError(f"No item {index} in category {category}.") from error
        self.save(data)
        return removed

    def _add_record(self, category: str, record: Any) -> None:
        data = self.load()
        data[category].append(deepcopy(record))
        self.save(data)

    def _update_record(self, category: str, index: int, updates: Dict[str, Any]) -> None:
        if not isinstance(updates, dict) or not updates:
            raise ValueError("updates must be a non-empty dictionary.")
        data = self.load()
        try:
            current = data[category][index]
        except (IndexError, TypeError) as error:
            raise IndexError(f"No item {index} in category {category}.") from error
        if not isinstance(current, dict):
            raise ValueError(f"Items in {category} are not structured records.")
        current.update(deepcopy(updates))
        self.save(data)

    @staticmethod
    def validate(data: Dict[str, Any]) -> None:
        """Check schema essentials and reject credential-like field names."""
        if not isinstance(data, dict):
            raise ValueError("Personal knowledge must be a JSON object.")
        missing = set(REQUIRED_CATEGORIES) - set(data)
        if missing:
            raise ValueError(f"Personal knowledge is missing categories: {', '.join(sorted(missing))}")
        if not isinstance(data["personal_profile"], dict):
            raise ValueError("personal_profile must be an object.")
        for category in LIST_CATEGORIES:
            if not isinstance(data[category], list):
                raise ValueError(f"{category} must be a list.")
        PersonalKnowledgeStore._reject_sensitive_fields(data)

    @staticmethod
    def _reject_sensitive_fields(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).casefold() in SENSITIVE_FIELD_NAMES:
                    raise ValueError("Credential-like fields are not allowed in personal knowledge.")
                PersonalKnowledgeStore._reject_sensitive_fields(child)
        elif isinstance(value, list):
            for child in value:
                PersonalKnowledgeStore._reject_sensitive_fields(child)
