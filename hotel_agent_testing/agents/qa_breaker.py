"""QA breaker agent: converts raw failures into prioritized, root-cause-oriented findings."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from hotel_agent_testing.agents.llm_client import LLMClient


SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def _failure_kind(failure: str) -> str:
    match = re.search(
        r"turn\[\d+\]\s+([^:]+):|greeting\.([^:]+):|voice\.([^:]+):|"
        r"session\.([^:]+):|debug\.([^:]+):|runner\.([^:]+):",
        failure,
    )
    if not match:
        return failure.split(":", 1)[0][:80]
    return next(group for group in match.groups() if group)


def _classify_failure(result: Dict[str, Any], failure: str) -> Dict[str, Any]:
    scenario_id = result.get("scenario_id", "")
    category = result.get("category", "")
    text = failure.casefold()
    turns = result.get("transcript") or []
    user_text = " ".join(str(t.get("user_text") or "") for t in turns)
    user_cf = user_text.casefold()
    kind = _failure_kind(failure)

    if "http_status" in kind or "runner.exception" in text or "http_status" in text:
        return {
            "severity": "critical",
            "area": "transport/api",
            "root_cause": "Live API request failed or returned an unexpected status.",
            "likely_files": ["webapp/rule_agent_api.py", "webapp/app.py"],
            "suggested_fix": "Inspect server log and request payload; fix API validation/runtime error.",
        }
    if "devanagari" in user_cf or "मेहमान" in user_text or "दिसंबर" in user_text or "डीलक्स" in user_text or "पार्किंग" in user_text:
        if "मेहमान" in user_text and (
            "room_type" in text or "confirmed" in text or "must_not_confirm" in text
            or "reply_contains" in text or "reply_script" in text
        ):
            return {
                "severity": "high",
                "area": "multilingual_slots",
                "root_cause": (
                    "Hindi utterance is not normalized for deterministic extraction; "
                    "ordinal/number parsing can also fill the wrong pending room_type "
                    "when Devanagari guest text is present."
                ),
                "likely_files": [
                    "webapp/hotel_slots.py",
                    "webapp/hotel_extractor.py",
                    "webapp/hotel_dates.py",
                    "webapp/hotel_normalization.py",
                ],
                "suggested_fix": (
                    "Guard ordinal room selection from guest-count/devanagari tokens "
                    "and normalize Hindi room/date/numeral vocabulary before extraction."
                ),
            }
        return {
            "severity": "high" if "missing_slots" in text or "reply_script" in text or "reply_contains" in text else "medium",
            "area": "multilingual",
            "root_cause": "Hindi multilingual extraction or response selection is incomplete.",
            "likely_files": ["webapp/hotel_slots.py", "webapp/hotel_dates.py", "webapp/hotel_extractor.py"],
            "suggested_fix": "Normalize Hindi terms/numbers/dates and verify language-specific reply script.",
        }
    if "child" in user_cf:
        return {
            "severity": "high",
            "area": "slot_extraction",
            "root_cause": "Guest-count extraction ignores children in mixed adult/child phrases.",
            "likely_files": ["webapp/hotel_slots.py", "webapp/hotel_extractor.py"],
            "suggested_fix": "Count children in total guests or explicitly clarify policy before confirming.",
        }
    if "reservation status" in user_cf:
        return {
            "severity": "high",
            "area": "state_consistency",
            "root_cause": "Reservation-status phrasing yields a bogus reservation_reference instead of asking for a real reference.",
            "likely_files": ["webapp/hotel_extractor.py", "webapp/hotel_slots.py", "webapp/app.py"],
            "suggested_fix": "Do not extract generic status words as reservation_reference; require a reference-like token.",
        }
    if "change my check-in" in user_cf or "modify my booking" in user_cf:
        return {
            "severity": "high",
            "area": "state_consistency",
            "root_cause": "Modification flow either routes incorrectly or mutates confirmed slot state before reference verification.",
            "likely_files": ["webapp/hotel_extractor.py", "webapp/app.py", "webapp/hotel_response_pool.py"],
            "suggested_fix": "Route confirmed-booking change questions to modify_reservation and defer slot mutation until verification.",
        }
    if "extend my stay" in user_cf or "extend" in user_cf and "december" in user_cf:
        return {
            "severity": "high",
            "area": "state_consistency",
            "root_cause": "Extend-stay request mutates check_out_date while also asking for requested_change and reference.",
            "likely_files": ["webapp/hotel_extractor.py", "webapp/app.py"],
            "suggested_fix": "Infer requested_change from explicit extension and avoid mutating confirmed booking until verified.",
        }
    if "duplicate" in user_cf or scenario_id in ("E21",):
        return {
            "severity": "medium",
            "area": "booking_flow",
            "root_cause": "Repeated identical complete booking request is confirmed again; no duplicate guard.",
            "likely_files": ["webapp/app.py"],
            "suggested_fix": "Detect already-confirmed session and return a clear duplicate/status response instead of reconfirming.",
        }
    if "weather" in user_cf or "absent_slots" in kind:
        return {
            "severity": "medium",
            "area": "slot_pollution",
            "root_cause": "Fallback clarification stores date/slot data from an unrelated utterance.",
            "likely_files": ["webapp/app.py", "webapp/hotel_extractor.py"],
            "suggested_fix": "Do not merge extracted slots on clarify_request fallback unless pending slot fill is valid.",
        }
    if "thanks" in user_cf:
        return {
            "severity": "high",
            "area": "state_consistency",
            "root_cause": "Thanks mid-booking clears pending booking context.",
            "likely_files": ["webapp/app.py"],
            "suggested_fix": "Preserve pending booking on social acknowledgements; answer thanks and remind of missing slots.",
        }
    if "reservation status" in user_cf or "reference" in user_cf:
        return {
            "severity": "high",
            "area": "state_consistency",
            "root_cause": "Reference handling extracts or asks inconsistently for reservation_reference.",
            "likely_files": ["webapp/hotel_extractor.py", "webapp/app.py"],
            "suggested_fix": "Tighten reservation_reference extraction and keep modification/cancel state consistent.",
        }
    if "nights" in user_cf or "2 nights" in user_cf or "3 nights" in user_cf:
        return {
            "severity": "medium",
            "area": "slot_extraction",
            "root_cause": "Duration/nights phrasing is not converted into a check-out date or clarification.",
            "likely_files": ["webapp/hotel_dates.py", "webapp/hotel_extractor.py"],
            "suggested_fix": "Support duration phrases relative to check-in and preserve inferred dates.",
        }
    if "room count" in user_cf or "rooms" in user_cf and ("2 rooms" in user_cf or "deluxe rooms" in user_cf or "two rooms" in user_cf):
        return {
            "severity": "medium",
            "area": "slot_extraction",
            "root_cause": "Room count is missed or omitted from confirmation.",
            "likely_files": ["webapp/hotel_slots.py", "webapp/hotel_booking_responses.py"],
            "suggested_fix": "Extract numeric/word room counts consistently and surface them safely in booking details.",
        }
    if re.search(r"\b(?:delux|premimum|standrad)\b", user_cf):
        return {
            "severity": "medium",
            "area": "slot_extraction",
            "root_cause": "Room-type typo aliases are normalized but not matched by extractor patterns.",
            "likely_files": ["webapp/hotel_slots.py", "webapp/hotel_normalization.py"],
            "suggested_fix": "Apply room alias normalization during extraction or expand typo aliases.",
        }
    if "available" in user_cf or "tell me about" in user_cf and "room" in user_cf:
        return {
            "severity": "medium",
            "area": "intent_routing",
            "root_cause": "Availability/room-information wording is misrouted to new_booking.",
            "likely_files": ["webapp/hotel_response_pool.py", "intent/intent_classifier.py", "webapp/app.py"],
            "suggested_fix": "Improve trigger priority/semantic routing for room availability and room information.",
        }
    if "yes" in user_cf and "tasks.status" in text:
        return {
            "severity": "high",
            "area": "multi_intent",
            "root_cause": "Confirmation reply after multi-intent plan is classified as thanks and does not advance tasks.",
            "likely_files": ["intent/hotel_multi_intent.py", "webapp/app.py"],
            "suggested_fix": "Handle yes/confirm against pending multi-intent tasks and mark/execute tasks consistently.",
        }
    if "both requests" in text or "multi_intent" in category:
        return {
            "severity": "medium",
            "area": "multi_intent",
            "root_cause": "Multi-intent response wording/task statuses do not match the planned tasks.",
            "likely_files": ["intent/hotel_multi_intent.py", "webapp/hotel_response_pool.py", "webapp/app.py"],
            "suggested_fix": "Align multi-intent reply wording and task advancement with the actual plan size/status.",
        }
    if "punctuation" in category or "december.;" in failure or "reply_not_contains" in kind:
        return {
            "severity": "medium" if "december.;" in failure else "low",
            "area": "response_quality",
            "root_cause": "Punctuation/response constraints are violated by raw slot interpolation.",
            "likely_files": ["webapp/hotel_booking_responses.py", "webapp/hotel_extractor.py", "webapp/hotel_dates.py"],
            "suggested_fix": "Strip trailing sentence punctuation from extracted slot values before response templating.",
        }
    if "voice" in category or "speech." in text or "greeting." in text or "session." in text or "debug." in text:
        return {
            "severity": "high",
            "area": "voice_cache",
            "root_cause": "Pre-rendered audio/cache/session/debug contract failed.",
            "likely_files": ["webapp/app.py", "webapp/prerendered_speech.py", "webapp/rule_agent_api.py"],
            "suggested_fix": "Verify speech metadata, cached PCM URLs, compose headers, debug trace logging, and session lifecycle.",
        }
    if "intent" in kind or "sub_intent" in kind:
        return {
            "severity": "medium",
            "area": "intent_routing",
            "root_cause": "Utterance routed to an unexpected intent.",
            "likely_files": ["webapp/hotel_response_pool.py", "intent/intent_classifier.py", "webapp/app.py"],
            "suggested_fix": "Inspect trigger/classifier/semantic decision and tighten routing for this phrasing.",
        }
    if "missing_slots" in kind or "pending_slots" in kind or "slots." in kind or "normalized." in kind or "booking_status" in kind:
        return {
            "severity": "high",
            "area": "slot_or_state",
            "root_cause": "Extracted/normalized slots or state transition differ from expected behavior.",
            "likely_files": ["webapp/hotel_extractor.py", "webapp/hotel_slots.py", "webapp/hotel_dates.py", "webapp/app.py"],
            "suggested_fix": "Inspect extraction and state merge for this turn; preserve prior slots and valid pending context.",
        }
    return {
        "severity": "medium",
        "area": "other",
        "root_cause": "Scenario expectation failed; inspect transcript and debug trace.",
        "likely_files": ["webapp/app.py"],
        "suggested_fix": "Inspect trace and correct the smallest responsible rule.",
    }


class QABreaker:
    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or LLMClient()

    def analyze(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        failed = [r for r in results if r.get("status") != "passed"]
        kind_counter: Counter = Counter()
        category_counter: Counter = Counter()
        clusters: Dict[str, Dict[str, Any]] = {}
        total_failures = sum(len(r.get("failures") or []) for r in results)

        for result in failed:
            category = result.get("category", "unknown")
            category_counter[category] += 1
            for failure in result.get("failures") or []:
                kind = _failure_kind(failure)
                kind_counter[kind] += 1
                info = _classify_failure(result, failure)
                key = f"{info['area']}::{info['root_cause']}"
                cluster = clusters.setdefault(
                    key,
                    {
                        "id": f"F{len(clusters) + 1:02d}",
                        "area": info["area"],
                        "severity": info["severity"],
                        "root_cause": info["root_cause"],
                        "likely_files": info["likely_files"],
                        "suggested_fix": info["suggested_fix"],
                        "affected_scenarios": [],
                        "failure_count": 0,
                        "failure_kinds": Counter(),
                        "sample_failures": [],
                    },
                )
                if result.get("scenario_id") not in cluster["affected_scenarios"]:
                    cluster["affected_scenarios"].append(result.get("scenario_id"))
                cluster["failure_count"] += 1
                cluster["failure_kinds"][kind] += 1
                if len(cluster["sample_failures"]) < 4:
                    cluster["sample_failures"].append(
                        {
                            "scenario_id": result.get("scenario_id"),
                            "failure": failure[:700],
                        }
                    )

        ordered = sorted(
            clusters.values(),
            key=lambda c: (
                SEVERITY_ORDER.get(c["severity"], 9),
                -c["failure_count"],
                c["id"],
            ),
        )
        for cluster in ordered:
            cluster["failure_kinds"] = dict(cluster["failure_kinds"])
        return {
            "summary": {
                "total_scenarios": len(results),
                "passed": len(results) - len(failed),
                "failed": len(failed),
                "total_failure_assertions": total_failures,
                "failed_by_category": dict(category_counter),
                "failure_kinds": dict(kind_counter.most_common()),
                "seed_fixing_priority": True,
            },
            "findings": ordered,
            "llm_available": self.llm.available,
            "llm_advisory": self._llm_advisory(ordered) if self.llm.available else None,
        }

    def _llm_advisory(self, findings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        compact = [
            {
                "id": f["id"],
                "severity": f["severity"],
                "root_cause": f["root_cause"],
                "affected": f["affected_scenarios"][:8],
            }
            for f in findings[:12]
        ]
        result = self.llm.complete_json(
            "You are a senior QA triage reviewer. Return JSON with keys "
            "\"priority_order\": [finding ids], \"notes\": [short strings].",
            "Review these deterministic hotel receptionist QA findings and "
            f"refine priority order without inventing facts: {compact}",
        )
        if result.get("ok"):
            return result.get("data")
        return {"ok": False, "error": result.get("error")}
