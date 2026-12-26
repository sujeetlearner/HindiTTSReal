"""Scenario data model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Scenario:
    id: str
    name: str
    category: str
    persona: str
    description: str
    turns: List[Dict[str, Any]]
    initial_language: str = "en"
    speaker: Optional[str] = None
    checks: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scenario":
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            category=str(data.get("category") or "uncategorized"),
            persona=str(data.get("persona") or "Guest"),
            description=str(data.get("description") or ""),
            turns=list(data.get("turns") or []),
            initial_language=str(data.get("initial_language") or "en"),
            speaker=data.get("speaker"),
            checks=list(data.get("checks") or []),
            tags=list(data.get("tags") or []),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "persona": self.persona,
            "description": self.description,
            "initial_language": self.initial_language,
            "speaker": self.speaker,
            "turns": self.turns,
            "checks": self.checks,
            "tags": self.tags,
            "metadata": self.metadata,
        }
