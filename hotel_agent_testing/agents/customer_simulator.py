"""Customer simulator agent.

Owns the conversation test inputs: loads the reviewed deterministic scenario
suite, filters by category/id, and can propose extra adversarial probes. The
simulator never generates receptionist replies; every reply comes from the
live adapter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from hotel_agent_testing.agents.llm_client import LLMClient
from hotel_agent_testing.scenarios.models import Scenario


DEFAULT_SCENARIO_PATH = (
    Path(__file__).resolve().parents[1] / "scenarios" / "generated_scenarios.json"
)


class CustomerSimulator:
    def __init__(
        self,
        scenario_path: Optional[Path | str] = None,
        llm: Optional[LLMClient] = None,
    ) -> None:
        self.scenario_path = Path(scenario_path or DEFAULT_SCENARIO_PATH)
        self.llm = llm or LLMClient()

    def load_scenarios(self) -> List[Scenario]:
        raw = json.loads(self.scenario_path.read_text(encoding="utf-8"))
        items = raw.get("scenarios") if isinstance(raw, dict) else raw
        return [Scenario.from_dict(item) for item in items or []]

    def select(
        self,
        scenarios: Sequence[Scenario],
        *,
        ids: Optional[Iterable[str]] = None,
        categories: Optional[Iterable[str]] = None,
        exclude_tags: Optional[Iterable[str]] = None,
        include_tags: Optional[Iterable[str]] = None,
        limit: Optional[int] = None,
    ) -> List[Scenario]:
        id_set = set(ids or [])
        category_set = set(categories or [])
        excluded = set(exclude_tags or [])
        required = set(include_tags or [])
        selected: List[Scenario] = []
        for scenario in scenarios:
            if id_set and scenario.id not in id_set:
                continue
            if category_set and scenario.category not in category_set:
                continue
            tags = set(scenario.tags or [])
            if excluded and tags & excluded:
                continue
            if required and not required.issubset(tags):
                continue
            selected.append(scenario)
        if limit is not None:
            selected = selected[:limit]
        return selected

    def dynamic_followups(self, scenario_limit: int = 3) -> List[Dict[str, Any]]:
        """Optional LLM-assisted probe ideas; deterministic fallback is empty."""
        if not self.llm.available:
            return []
        result = self.llm.complete_json(
            "You design adversarial hotel-receptionist API test utterances. "
            "Return JSON: {\"probes\": [{\"message\": str, \"rationale\": str}]}.",
            "Generate up to 12 short English/Hinglish booking, modification, "
            "multi-intent, and Hindi-script follow-up utterances that probe "
            "state consistency, missing slots, and voice/cache behavior. "
            "Do not include dangerous or abusive content.",
        )
        if not result.get("ok"):
            return []
        probes = (result.get("data") or {}).get("probes") or []
        return [p for p in probes if isinstance(p, dict) and p.get("message")][:scenario_limit]

    def summary(self, scenarios: Sequence[Scenario]) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for scenario in scenarios:
            counts[scenario.category] = counts.get(scenario.category, 0) + 1
        return {
            "path": str(self.scenario_path),
            "count": len(scenarios),
            "categories": counts,
        }
