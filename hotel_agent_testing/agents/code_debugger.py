"""Code debugger agent: maps QA findings to source locations and fix plans."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from hotel_agent_testing.agents.llm_client import LLMClient


ROOT = Path(__file__).resolve().parents[2]


class CodeDebugger:
    def __init__(self, repo_root: Optional[Path | str] = None, llm: Optional[LLMClient] = None) -> None:
        self.root = Path(repo_root or ROOT)
        self.llm = llm or LLMClient()

    def search_symbols(self, files: List[str], patterns: List[str], max_hits: int = 8) -> List[Dict[str, Any]]:
        hits: List[Dict[str, Any]] = []
        regexes = [re.compile(pattern, re.IGNORECASE | re.MULTILINE) for pattern in patterns]
        for rel in files:
            path = self.root / rel
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            for idx, line in enumerate(lines, start=1):
                if any(regex.search(line) for regex in regexes):
                    start = max(1, idx - 2)
                    end = min(len(lines), idx + 3)
                    hits.append(
                        {
                            "file": rel,
                            "line": idx,
                            "symbol": line.strip()[:160],
                            "snippet": "\n".join(lines[start - 1 : end]),
                        }
                    )
                    if len(hits) >= max_hits:
                        return hits
        return hits

    def investigate(self, finding: Dict[str, Any]) -> Dict[str, Any]:
        area = finding.get("area", "")
        message_tokens = " ".join(
            sample.get("failure", "") for sample in finding.get("sample_failures", [])
        ).casefold()
        pattern_map = {
            "multilingual_slots": [r"def extract_room_ordinal_choice", r"def extract_guest_count", r"HOTEL_DATE_PATTERN", r"NUMBER_TOKEN"],
            "multilingual": [r"HOTEL_DATE_PATTERN", r"NUMBER_TOKEN", r"def extract_room_type", r"def extract_room_ordinal_choice"],
            "slot_extraction": [r"def extract_guest_count", r"def extract_room_count", r"def extract_room_type", r"night", r"alias"],
            "slot_pollution": [r"clarify_request", r"merged_slots", r"pending_fills"],
            "response_quality": [r"def compose_booking_confirmation", r"strip", r"check_out_date"],
            "intent_routing": [r"room_availability", r"room_information", r"new_booking"],
            "multi_intent": [r"multi_intent", r"task", r"yes"],
            "state_consistency": [r"booking_status", r"pending_intent", r"reservation_reference", r"requested_change"],
            "booking_flow": [r"booking_status", r"confirm_booking"],
            "voice_cache": [r"def _speech_metadata", r"def speech_compose", r"def hotel_agent_end"],
        }
        patterns = pattern_map.get(area, [r"booking_status"])
        if "मेहमान" in message_tokens or "ordinal" in message_tokens:
            patterns = [r"def extract_room_ordinal_choice", r"def extract_guest_count"] + patterns
        hits = self.search_symbols(finding.get("likely_files") or [], patterns)
        return {
            "finding_id": finding.get("id"),
            "area": area,
            "severity": finding.get("severity"),
            "likely_files": finding.get("likely_files") or [],
            "source_hits": hits,
            "root_cause": finding.get("root_cause"),
            "suggested_fix": finding.get("suggested_fix"),
            "verification": (
                "Re-run affected scenarios plus full suite; run pytest tests/test_rule_agent_api.py "
                "and hotel slot/date/extractor/multi-intent tests; confirm speech cache/config intact."
            ),
        }

    def plan(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        findings = []
        for finding in analysis.get("findings") or []:
            findings.append(self.investigate(finding))
        return {
            "findings": findings,
            "llm_available": self.llm.available,
            "llm_advisory": self._llm_advisory(findings) if self.llm.available else None,
        }

    def _llm_advisory(self, findings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        compact = [
            {
                "id": f.get("finding_id"),
                "area": f.get("area"),
                "root_cause": f.get("root_cause"),
                "files": f.get("likely_files"),
            }
            for f in findings[:12]
        ]
        result = self.llm.complete_json(
            "You are a debugging planner. Return JSON {\"fix_order\": [ids], "
            "\"risk_notes\": [short strings]}. Do not invent code details.",
            f"Order these fixes by smallest root-cause patch and regression risk: {compact}",
        )
        return result.get("data") if result.get("ok") else {"ok": False, "error": result.get("error")}
