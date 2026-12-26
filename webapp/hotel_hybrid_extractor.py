from __future__ import annotations

import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from hotel_dates import HOTEL_DATE_PATTERN
from hotel_extractor import extract_hotel_slots
from hotel_llm_extractor import OllamaHotelExtractor
from hotel_normalization import (
    ALLOWED_SLOTS,
    DATE_SLOTS,
    format_iso_display,
    normalize_slots,
    validate_date_pair,
)
from hotel_slots import NUMBER_WORDS, ROOM_TYPE_OPTIONS

try:
    INDIA_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    INDIA_TZ = None

VALID_INTENT_HINTS = {
    "new_booking", "room_information", "pricing", "room_availability",
    "check_in", "check_out", "amenities", "wifi_information",
    "parking_information", "airport_transfer", "housekeeping_request",
    "maintenance_request", "complaint", "billing_or_refund",
    "lost_and_found", "cancel_booking", "confirm_booking", "greeting",
    "goodbye",
}
TRIVIAL_REPLY_RE = re.compile(
    r"^(?:ok|okay|yes|yeah|yep|no|nope|haan|ha|ji|nahi|thanks|thank\s+you|"
    r"bye|goodbye|hello|hi|hey|theek\s+hai|thik\s+hai)[\s.!,]*$",
    re.IGNORECASE,
)
NUMBER_WORD_RE = re.compile(
    r"\b(?:" + "|".join(
        sorted((re.escape(word) for word in NUMBER_WORDS), key=len, reverse=True)
    ) + r"|\d+)\b",
    re.IGNORECASE,
)
DATE_WORD_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|"
    r"today|tonight|tomorrow|day\s+after\s+tomorrow|this\s+weekend|"
    r"next\s+weekend|next\s+week|next\s+month|aaj|kal|parso|parson)\b",
    re.IGNORECASE,
)
DATE_LABEL_RE = re.compile(
    r"\b(?:check[\s-]*in|checkin|checking(?!\s*out)|check[\s-]*out|"
    r"checkout|checking[\s-]*out|arriv(?:e|al|ing|ed)?|"
    r"reach(?:ing)?|depart(?:ure|ing|ed)?|leav(?:e|ing|es)?|exit)\b",
    re.IGNORECASE,
)
ROOM_TYPE_WORD_RE = re.compile(
    r"\b(?:" + "|".join(ROOM_TYPE_OPTIONS + (
        "Executive", "Single", "Double", "Twin")) + r")\b",
    re.IGNORECASE,
)
GUEST_WORD_RE = re.compile(
    r"\b(?:guests?|people|persons?|adults?|pax|members?|log|"
    r"mehman|mehmaan|children|kids?|family|couple|wife|husband|"
    r"लोग|मेहमान)\b",
    re.IGNORECASE,
)
GUEST_COUNT_CUE_RE = re.compile(
    r"\b(?:guests?|gifts?|people|persons?|adults?|pax|members?|log|"
    r"mehman|mehmaan|children|kids?|couple|wife|husband|spouse|partner|"
    r"लोग|मेहमान)\b",
    re.IGNORECASE,
)
GENERIC_BOOKING_TOKENS = frozenset({
    "i", "we", "id", "would", "like", "want", "need", "wanna", "to",
    "book", "reserve", "make", "start", "a", "an", "the", "room", "rooms",
    "reservation", "booking", "you", "please", "me", "us", "can", "could",
    "may", "hi", "hello", "there",
})
ROOM_WORD_RE = re.compile(r"\b(?:rooms?|suite|accommodation)\b", re.IGNORECASE)
ORDINAL_ROOM_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b|"
    r"\b[1-5]\b",
    re.IGNORECASE,
)
ROOM_REQUEST_RE = re.compile(
    r"\b(?:book|reserve|want|need|prefer|choose|select|take|"
    r"looking\s+for|stay|staying)\b",
    re.IGNORECASE,
)
ROOM_QUESTION_HINT_RE = re.compile(
    r"\?|\b(?:what|which|tell|describe|list|show|explain|different|"
    r"available|options?|choices?|kinds?|kaun|kaunse|kya|kitne|prakar|"
    r"batao|batayein)\b|\u0915\u094d\u092f\u093e|\u0915\u094c\u0928|"
    r"\u0915\u093f\u0924\u0928\u0947|\u092a\u094d\u0930\u0915\u093e\u0930|"
    r"\u092c\u0924\u093e\u0939\u093f\u092f\u0947|\u092c\u0924\u093e\u0913",
    re.IGNORECASE,
)
ROOM_UNKNOWN_HINT_RE = re.compile(
    r"\b(?:don'?t|do\s+not|dont)\s+know\b|"
    r"\bnot\s+sure\b|"
    r"\bno\s+(?:idea|clue|preference)\b|"
    r"\bwhatever\b|"
    r"\banything\s+(?:is\s+)?(?:fine|ok|okay)\b|"
    r"\bsurprise\s+me\b|"
    r"\bleave\s+(?:it|the\s+choice)\s+to\s+you\b|"
    r"\bup\s+to\s+you\b|"
    r"\byour\s+(?:choice|call)\b|"
    r"\byou\s+(?:choose|decide|pick)\b|"
    r"\bhelp\s+me\s+(?:choose|select|pick)\b|"
    r"\bdoesn'?t\s+matter\b|"
    r"\bkoi\s+bhi\b|\bkuch\s+bhi\b|"
    r"\b(?:pata|maloom)\s+(?:nahi|nahin)\b|"
    r"\b(?:nahi|nahin)\s+(?:pata|maloom)\b|"
    r"\b(?:koi\s+)?(?:farak|farq)\s+nahi\b|"
    r"\bjo\s+bhi\b|"
    r"\baap\s+(?:decide|choose)\s+karo\b|"
    r"\bjaisa\s+aap\s+(?:kahein|kahen|bolein)\b|"
    r"\u092a\u0924\u093e \u0928\u0939\u0940\u0902|"
    r"\u0928\u0939\u0940\u0902 \u092a\u0924\u093e|"
    r"\u092e\u093e\u0932\u0942\u092e \u0928\u0939\u0940\u0902|"
    r"\u092b\u0930\u094d\u0915 \u0928\u0939\u0940\u0902|"
    r"\u0915\u094b\u0908 \u092d\u0940|\u0915\u0941\u091b \u092d\u0940",
    re.IGNORECASE,
)
BOOKING_REQUEST_RE = re.compile(
    r"\b(?:book|reserve|want|need|prefer|choose|select|take|"
    r"looking\s+for|stay|staying|give\s+me)\b",
    re.IGNORECASE,
)
INFORMATIONAL_CUE_RE = re.compile(
    r"\b(?:price|pricing|cost|tariff|rate|how\s+much|wifi|internet|"
    r"parking|breakfast|amenities|facility|facilities|policy|policies|"
    r"location|address|phone|contact|payment|deposit|pet|pets|"
    r"check[\s-]*in\s+time|check[\s-]*out\s+time)\b",
    re.IGNORECASE,
)

_DEFAULT_LLM_CLIENT = None
_LLM_COOLDOWN_UNTIL = 0.0


def _reference_date(reference_date=None):
    if isinstance(reference_date, datetime):
        return reference_date.date()
    if hasattr(reference_date, "isoformat") and not isinstance(
            reference_date, str):
        return reference_date
    if isinstance(reference_date, str):
        try:
            from datetime import date
            return date.fromisoformat(reference_date.strip()[:10])
        except ValueError:
            pass
    now = datetime.now(INDIA_TZ) if INDIA_TZ is not None else datetime.now()
    return now.date()


def _resolve_mode(mode=None):
    raw = (mode if mode is not None else os.environ.get(
        "HOTEL_EXTRACTION_MODE", "auto")).strip().casefold()
    if raw in {"off", "disabled", "0", "false", "none", "deterministic"}:
        return "off"
    if raw in {"always", "on", "llm"}:
        return "always"
    if raw in {"fallback", "fallback_only"}:
        return "fallback"
    return "auto"


def _get_default_llm_client():
    global _DEFAULT_LLM_CLIENT
    if _DEFAULT_LLM_CLIENT is None:
        _DEFAULT_LLM_CLIENT = OllamaHotelExtractor()
    return _DEFAULT_LLM_CLIENT


def reset_llm_runtime_state():
    global _DEFAULT_LLM_CLIENT, _LLM_COOLDOWN_UNTIL
    _DEFAULT_LLM_CLIENT = None
    _LLM_COOLDOWN_UNTIL = 0.0


def _guest_count_cue(text):
    source = text or ""
    if GUEST_COUNT_CUE_RE.search(source):
        return True
    if NUMBER_WORD_RE.search(source) and re.search(
            r"\b(?:we\s+are|we're|there\s+are|party\s+of|group\s+of|"
            r"family\s+of|of\s+us|of\s+them)\b",
            source, re.IGNORECASE):
        return True
    return False


def _is_generic_booking_request(source):
    normalized = " ".join(
        re.sub(r"[^a-z\s]", " ", (source or "").casefold()).split())
    tokens = normalized.split()
    if not tokens:
        return False
    if not any(token in {
            "book", "reserve", "room", "reservation", "booking"}
            for token in tokens):
        return False
    return all(token in GENERIC_BOOKING_TOKENS for token in tokens)


def _data_signal(text):
    source = text or ""
    if NUMBER_WORD_RE.search(source):
        return True
    if DATE_WORD_RE.search(source):
        return True
    if re.search(r"\b\d{1,4}[\/\-.]\d{1,2}(?:[\/\-.]\d{2,4})?\b", source):
        return True
    if re.search(r"\b\d{1,2}(?:st|nd|rd|th)\b", source, re.IGNORECASE):
        return True
    if ROOM_TYPE_WORD_RE.search(source):
        return True
    if ROOM_WORD_RE.search(source) and ROOM_REQUEST_RE.search(source):
        return True
    if re.search(
            r"\b(?:wife|husband|spouse|partner|couple)\b",
            source, re.IGNORECASE):
        return True
    if re.search(
            r"\b(?:tomorrow|today|tonight|next\s+week|next\s+month|"
            r"this\s+weekend|aaj|kal|parso|parson)\b",
            source, re.IGNORECASE):
        return True
    return False


def _slot_has_cue(slot, text):
    source = text or ""
    if slot in DATE_SLOTS:
        return bool(
            re.search(HOTEL_DATE_PATTERN, source, re.IGNORECASE)
            or DATE_WORD_RE.search(source)
            or DATE_LABEL_RE.search(source)
            or re.search(r"\b\d{1,2}(?:st|nd|rd|th)\b", source, re.I)
            or re.search(r"\b\d{1,4}[\/\-.]\d{1,2}\b", source)
            or (
                re.search(r"\b(?:from|to|till|until|between)\b", source, re.I)
                and re.search(r"\d", source)
            )
        )
    if slot == "guest_count":
        return _guest_count_cue(source)
    if slot == "room_type":
        return bool(
            ROOM_WORD_RE.search(source)
            or ROOM_TYPE_WORD_RE.search(source)
            or ORDINAL_ROOM_RE.search(source)
            or re.search(
                r"\b(?:type|types|option|options|choice|choices|kind|kinds)\b",
                source, re.IGNORECASE)
            or re.search(r"कमर|रूम", source)
        )
    if slot == "room_count":
        return bool(
            NUMBER_WORD_RE.search(source) and ROOM_WORD_RE.search(source))
    if slot == "room_number":
        return bool(
            re.search(r"\d", source)
            or re.search(r"\broom\b", source, re.IGNORECASE))
    if slot == "reservation_reference":
        return bool(re.search(r"\b[A-Za-z0-9-]{4,}\b", source))
    if slot == "callback_time":
        return bool(
            NUMBER_WORD_RE.search(source)
            or re.search(
                r"\b(?:morning|afternoon|evening|am|pm|noon|night)\b",
                source, re.IGNORECASE))
    return bool(source.strip())


def _pending_missing(previous_state):
    pending = list(previous_state.get("pending_slots") or [])
    known = previous_state.get("slots") or {}
    return [slot for slot in pending if not known.get(slot)]


def _pending_resolved_without_llm(text, previous_state, det_slots, det_meta):
    pending = _pending_missing(previous_state)
    if not previous_state.get("pending_intent") or not pending:
        return False
    if det_meta.get("room_options_requested") and "room_type" in pending:
        return True
    if all(slot in det_slots for slot in pending):
        return True
    filled = [slot for slot in pending if slot in det_slots]
    if not filled:
        return False
    remaining = [slot for slot in pending if slot not in det_slots]
    if not remaining:
        return True
    return all(not _slot_has_cue(slot, text) for slot in remaining)


def _should_call_llm(text, previous_state, det_slots, det_meta, mode):
    source = (text or "").strip()
    if mode == "off":
        return False, "mode_off"
    if not source:
        return False, "empty_utterance"
    if mode == "always":
        return True, None
    pending = _pending_missing(previous_state)
    pending_active = bool(previous_state.get("pending_intent") and pending)
    if not pending_active and not det_slots:
        if (not det_meta.get("room_options_requested")
                and _is_generic_booking_request(source)):
            return False, "generic_booking_request"
    if mode == "fallback":
        if det_slots or det_meta.get("room_options_requested"):
            return False, "deterministic_result_present"
        if pending_active:
            if TRIVIAL_REPLY_RE.fullmatch(source):
                return False, "trivial_reply"
            return True, None
        if _data_signal(source):
            return True, None
        return False, "no_booking_data_signal"
    if pending_active:
        if _pending_resolved_without_llm(
                source, previous_state, det_slots, det_meta):
            return False, "deterministic_pending_resolved"
        if TRIVIAL_REPLY_RE.fullmatch(source):
            return False, "trivial_reply"
        if not det_slots and INFORMATIONAL_CUE_RE.search(source):
            return False, "informational_question"
        if (not det_slots
                and not det_meta.get("room_options_requested")
                and not _data_signal(source)
                and not _guest_count_cue(source)):
            return False, "no_booking_data_signal"
        if all(not _slot_has_cue(slot, source) for slot in pending):
            return False, "no_pending_slot_cue"
        return True, None
    if det_meta.get("room_options_requested"):
        return False, "deterministic_room_question"
    if det_slots:
        if ("guest_count" not in det_slots
                and re.search(
                    r"\b(?:wife|husband|spouse|partner|couple)\b",
                    source, re.IGNORECASE)):
            return True, None
        return False, "deterministic_slots_sufficient"
    if _data_signal(source):
        return True, None
    return False, "no_booking_data_signal"


def _finish_merged_result(previous_state, merged_raw, merged_norm, sources,
                          meta, errors, reference_date):
    previous_norm = previous_state.get("normalized_slots")
    if not isinstance(previous_norm, dict):
        previous_norm = {}
    if not previous_norm and previous_state.get("slots"):
        previous_norm = normalize_slots(
            previous_state.get("slots") or {},
            reference_date=reference_date)["normalized_slots"]
    combined_norm = dict(previous_norm)
    combined_norm.update(merged_norm)
    pair = validate_date_pair(
        combined_norm, reference_date=reference_date)
    if pair["errors"]:
        new_date_slots = [
            slot for slot in DATE_SLOTS if slot in merged_norm]
        if not new_date_slots:
            new_date_slots = [
                slot for slot in pair["remove_slots"]
                if slot in merged_raw]
        for error in pair["errors"]:
            errors.append({**error, "source": "merge"})
        for slot in new_date_slots:
            merged_raw.pop(slot, None)
            merged_norm.pop(slot, None)
            sources.pop(slot, None)
            meta["pending_fills"].pop(slot, None)
            if slot in meta["llm_added_slots"]:
                meta["llm_added_slots"].remove(slot)
    meta["llm_added_slots"].sort()
    meta["normalized_slots"] = merged_norm
    meta["validation_errors"] = errors
    meta["extraction_sources"] = sources
    return {"slots": merged_raw, "metadata": meta}


def _merge_llm_result(text, previous_state, det_slots, det_meta, llm_result,
                      reference_date, mode="auto"):
    source_text = text or ""
    previous_norm = previous_state.get("normalized_slots")
    if not isinstance(previous_norm, dict):
        previous_norm = {}
    previous_check_in = previous_norm.get("check_in_date")
    if (not previous_check_in
            and (previous_state.get("slots") or {}).get("check_in_date")):
        previous_check_in = normalize_slots(
            {"check_in_date": (
                previous_state.get("slots") or {})["check_in_date"]},
            reference_date=reference_date,
        )["normalized_slots"].get("check_in_date")
    det_norm = normalize_slots(
        det_slots, reference_date=reference_date,
        base_check_in_iso=previous_check_in)
    merged_raw = {}
    merged_norm = dict(det_norm["normalized_slots"])
    for slot, raw in det_slots.items():
        if slot in merged_norm:
            merged_raw[slot] = raw
    sources = {slot: "deterministic" for slot in merged_raw}
    errors = [
        {**error, "source": "deterministic"}
        for error in det_norm["errors"]
    ]
    meta = dict(det_meta)
    meta["pending_fills"] = dict(det_meta.get("pending_fills") or {})
    for slot in det_norm["rejected_slots"]:
        meta["pending_fills"].pop(slot, None)
    meta.update({
        "normalized_slots": {},
        "validation_errors": errors,
        "extraction_sources": sources,
        "extraction_mode": mode,
        "reference_date": det_norm["reference_date"],
        "llm_attempted": False,
        "llm_used": False,
        "llm_applied": False,
        "llm_skipped_reason": None,
        "llm_error": None,
        "llm_error_type": None,
        "llm_model": None,
        "llm_latency_ms": None,
        "llm_confidence": None,
        "llm_intent_hint": None,
        "llm_is_correction": False,
        "llm_conflicts": [],
        "llm_rejected_slots": [],
        "llm_added_slots": [],
        "llm_uncertain_fields": [],
    })
    if not llm_result:
        return _finish_merged_result(
            previous_state, merged_raw, merged_norm, sources, meta,
            errors, reference_date)

    meta["llm_attempted"] = True
    meta["llm_model"] = llm_result.get("model")
    meta["llm_latency_ms"] = llm_result.get("latency_ms")
    if not llm_result.get("ok"):
        meta["llm_error_type"] = llm_result.get("error_type")
        meta["llm_error"] = llm_result.get("error")
        return _finish_merged_result(
            previous_state, merged_raw, merged_norm, sources, meta,
            errors, reference_date)

    confidence = float(llm_result.get("confidence") or 0.0)
    min_confidence = float(os.environ.get(
        "HOTEL_EXTRACTION_MIN_CONFIDENCE", "0.6"))
    meta["llm_confidence"] = confidence
    meta["llm_uncertain_fields"] = list(
        llm_result.get("uncertain_fields") or [])
    intent_hint = str(llm_result.get("intent_hint") or "").strip().lower()
    if intent_hint in VALID_INTENT_HINTS:
        meta["llm_intent_hint"] = intent_hint
    meta["llm_is_correction"] = bool(
        llm_result.get("is_correction"))
    if confidence < min_confidence:
        meta["llm_skipped_reason"] = "llm_low_confidence"
        meta["llm_error_type"] = "low_confidence"
        return _finish_merged_result(
            previous_state, merged_raw, merged_norm, sources, meta,
            errors, reference_date)
    meta["llm_used"] = True

    uncertain = set(llm_result.get("uncertain_fields") or [])
    provided_dates = {
        slot: iso
        for slot, iso in (llm_result.get("normalized_dates") or {}).items()
        if slot in DATE_SLOTS and iso
    }
    llm_slots_raw = {}
    for slot, value in (llm_result.get("slots") or {}).items():
        if slot not in ALLOWED_SLOTS or value is None:
            continue
        cleaned = str(value).strip() if isinstance(value, str) else value
        if cleaned in ("", None):
            continue
        llm_slots_raw[slot] = cleaned
    for slot in DATE_SLOTS:
        if slot not in llm_slots_raw and provided_dates.get(slot):
            llm_slots_raw[slot] = format_iso_display(provided_dates[slot])
    for slot in list(llm_slots_raw):
        if slot in uncertain:
            meta["llm_rejected_slots"].append({
                "slot": slot,
                "reason": "uncertain",
            })
            llm_slots_raw.pop(slot, None)
        elif (slot == "guest_count"
              and not _guest_count_cue(source_text)):
            meta["llm_rejected_slots"].append({
                "slot": slot,
                "reason": "missing_evidence",
            })
            llm_slots_raw.pop(slot, None)
    llm_norm = normalize_slots(
        llm_slots_raw, reference_date=reference_date,
        provided_dates=provided_dates,
        base_check_in_iso=(
            det_norm["normalized_slots"].get("check_in_date")
            or previous_check_in))
    for error in llm_norm["errors"]:
        entry = {**error, "source": "llm"}
        errors.append(entry)
        meta["llm_rejected_slots"].append({
            "slot": error.get("slot"),
            "reason": error.get("code"),
        })
    for slot, normalized_value in llm_norm["normalized_slots"].items():
        if slot in merged_norm:
            if merged_norm[slot] != normalized_value:
                meta["llm_conflicts"].append({
                    "slot": slot,
                    "deterministic": merged_norm[slot],
                    "llm": normalized_value,
                })
            continue
        if slot in DATE_SLOTS:
            raw_value = llm_slots_raw.get(slot, normalized_value)
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(raw_value).strip()):
                raw_value = format_iso_display(normalized_value)
        else:
            raw_value = normalized_value
        merged_raw[slot] = raw_value
        merged_norm[slot] = normalized_value
        sources[slot] = "llm"
        meta["llm_added_slots"].append(slot)
        if (slot in (det_meta.get("pending_missing_slots") or [])
                and not (previous_state.get("slots") or {}).get(slot)):
            meta["pending_fills"][slot] = raw_value

    det_question = bool(det_meta.get("room_type_question"))
    det_unknown = bool(det_meta.get("room_type_unknown"))
    room_type_present = "room_type" in merged_raw
    llm_question = bool(
        llm_result.get("room_type_question")
        and not room_type_present
        and ROOM_QUESTION_HINT_RE.search(source_text))
    llm_unknown = bool(
        llm_result.get("room_type_unknown")
        and not room_type_present
        and ROOM_UNKNOWN_HINT_RE.search(source_text))
    meta["room_type_question"] = det_question or llm_question
    meta["room_type_unknown"] = (
        False if room_type_present else (det_unknown or llm_unknown))
    if (meta["llm_intent_hint"] == "room_information"
            and "room_type" in merged_raw
            and BOOKING_REQUEST_RE.search(source_text)):
        meta["llm_intent_hint"] = "new_booking"
    meta["room_options_requested"] = bool(
        meta["room_type_question"] or meta["room_type_unknown"]
        or (det_meta.get("room_options_requested") and not room_type_present))

    meta["llm_applied"] = bool(
        meta["llm_added_slots"]
        or meta["room_type_question"] != det_question
        or meta["room_type_unknown"] != det_unknown
        or meta["llm_intent_hint"])
    return _finish_merged_result(
        previous_state, merged_raw, merged_norm, sources, meta, errors,
        reference_date)


def extract_hotel_slots_hybrid(text, previous_state=None, language="auto",
                               llm_client=None, mode=None,
                               reference_date=None):
    global _LLM_COOLDOWN_UNTIL
    started = time.perf_counter()
    previous_state = previous_state or {}
    resolved_mode = _resolve_mode(mode)
    det = extract_hotel_slots(text, previous_state=previous_state)
    det_slots = dict(det["slots"])
    det_meta = dict(det["metadata"])
    should_call, skip_reason = _should_call_llm(
        text, previous_state, det_slots, det_meta, resolved_mode)
    llm_result = None
    using_default = llm_client is None
    if should_call and using_default and time.monotonic() < _LLM_COOLDOWN_UNTIL:
        should_call = False
        skip_reason = "llm_cooldown"
    if should_call:
        client = llm_client if llm_client is not None else _get_default_llm_client()
        try:
            llm_result = client.extract(
                text or "", previous_state=previous_state, language=language)
        except Exception as exc:
            llm_result = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:300],
                "model": getattr(client, "model", None),
            }
        if using_default and llm_result and not llm_result.get("ok"):
            error_type = llm_result.get("error_type")
            if error_type in {"timeout", "connection", "http", "empty"}:
                cooldown = float(os.environ.get(
                    "HOTEL_EXTRACTION_LLM_COOLDOWN", "15"))
                _LLM_COOLDOWN_UNTIL = time.monotonic() + max(0.0, cooldown)
    merged = _merge_llm_result(
        text, previous_state, det_slots, det_meta, llm_result,
        reference_date=reference_date or _reference_date(),
        mode=resolved_mode)
    metadata = merged["metadata"]
    if skip_reason:
        metadata["llm_skipped_reason"] = skip_reason
    if should_call and not metadata.get("llm_skipped_reason"):
        metadata["llm_skipped_reason"] = None
    metadata["extraction_latency_ms"] = round(
        (time.perf_counter() - started) * 1000, 1)
    metadata["extraction_mode"] = resolved_mode
    return {
        "slots": merged["slots"],
        "metadata": metadata,
    }
