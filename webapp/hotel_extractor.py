"""Central slot extractor for hotel conversation turns.

The extractor reads the complete user utterance, including compound answers
that contain booking details and a follow-up question, and returns confirmed
slots plus pending-slot supplemental values.
"""

from __future__ import annotations

import re

from hotel_dates import extract_hotel_date_roles
from hotel_slots import (
    NUMBER_TOKEN,
    asks_room_types,
    extract_guest_count,
    extract_room_ordinal_choice,
    extract_room_type,
    is_no_preference,
    number_value,
)

BOOKING_SLOT_NAMES = (
    "check_in_date", "check_out_date", "guest_count", "room_type",
)
NUMERIC_SLOTS = ("guest_count", "room_count", "passenger_count")
ROOM_REFERENCE_PATTERN = re.compile(
    r"\b(?:room|rooms|suite|accommodation)\b", re.IGNORECASE)
ROOM_NUMBER_PATTERN = re.compile(
    r"\broom\s+(?:number|no\.?|#)\s*([A-Z0-9-]+)\b|"
    r"\broom\s+#?(\d{1,5}[A-Z]?)\b",
    re.IGNORECASE,
)
RESERVATION_REFERENCE_PATTERN = re.compile(
    r"\b(?:confirmation|reservation|booking)\s*"
    r"(?:(?:number|no|code|reference|ref)\b\s*)?(?:is|:|#)?\s*"
    r"(?!(?:status|details?|information|info|confirmation|summary|"
    r"change|modify|cancel|reference|ref|number|no|code)\b)"
    r"([A-Z0-9-]{5,})\b",
    re.IGNORECASE,
)
ROOM_COUNT_PATTERN = re.compile(
    rf"\b({NUMBER_TOKEN})\s+"
    r"(?:(?!(?:guests?|people|persons?|adults?|children|kids?)\b)"
    r"[A-Za-z\u0900-\u097f-]+\s+)?rooms?\b",
    re.IGNORECASE,
)
CALLBACK_TIME_PATTERN = re.compile(
    r"\b(?:at\s+)?(\d{1,2}(?::\d{2})?\s?(?:am|pm)|"
    r"morning|afternoon|evening)\b",
    re.IGNORECASE,
)
BOOKING_CORRECTION_CUE_PATTERN = re.compile(
    r"\b(?:actually[\s,]+)?(?:make|change|set|update)\s+it\b|"
    r"\b(?:i\s+)?(?:meant|mean)\b|"
    r"\bwhat\s+i\s+(?:meant|mean)\b",
    re.IGNORECASE,
)
BOOKING_MODIFICATION_CUE_PATTERN = re.compile(
    r"\b(?:change|modify)\s+my\b|\b(?:extend|shorten)\s+my\s+stay\b|"
    r"\b(?:change|modify)\s+(?:the\s+)?(?:reservation|booking)\b|"
    r"\bchange\s+(?:the\s+)?check[\s-]*(?:in|out)\b",
    re.IGNORECASE,
)


def booking_signature(slots):
    slots = slots or {}
    return tuple(
        slots.get(slot) for slot in (
            "check_in_date", "check_out_date", "guest_count",
            "room_type", "room_count",
        )
    )


def booking_correction_detected(utterance, previous_state,
                                extracted_slots, stay_nights):
    previous_slots = (previous_state or {}).get("slots") or {}
    if previous_slots.get("booking_status") != "confirmed":
        return False
    source = utterance or ""
    if not BOOKING_CORRECTION_CUE_PATTERN.search(source):
        return False
    if BOOKING_MODIFICATION_CUE_PATTERN.search(source):
        return False
    detail_slots = set(BOOKING_SLOT_NAMES) | {"room_count"}
    return bool((detail_slots & set(extracted_slots or {})) or stay_nights)


def _pending_date_assignment(date_matches, previous_state):
    pending_slots = previous_state.get("pending_slots", [])
    previous_slots = previous_state.get("slots", {})
    next_date_slots = [
        slot for slot in pending_slots
        if slot in ("check_in_date", "check_out_date")
        and not previous_slots.get(slot)
    ]
    return next_date_slots


def extract_hotel_slots(text, previous_state=None):
    source = text or ""
    previous_state = previous_state or {}
    previous_slots = previous_state.get("slots") or {}
    previous_pending_slots = list(
        previous_state.get("pending_slots") or [])
    pending_missing_slots = [
        slot for slot in previous_pending_slots
        if not previous_slots.get(slot)
    ]
    pending_intent = previous_state.get("pending_intent")
    extracted = {}
    pending_fills = {}

    room_type = extract_room_type(source)
    if room_type:
        extracted["room_type"] = room_type

    guest_count = extract_guest_count(source)
    if guest_count is not None:
        extracted["guest_count"] = guest_count

    room_count_match = ROOM_COUNT_PATTERN.search(source)
    if room_count_match:
        room_count_value = number_value(room_count_match.group(1))
        if room_count_value and room_count_value > 0:
            extracted["room_count"] = room_count_value

    room_number_match = ROOM_NUMBER_PATTERN.search(source)
    if room_number_match:
        extracted["room_number"] = next(
            group for group in room_number_match.groups() if group)

    date_info = extract_hotel_date_roles(source)
    date_matches = date_info["dates"]
    date_assignment = None
    if date_matches:
        next_date_slots = _pending_date_assignment(
            date_matches, previous_state)
        date_assignment = {
            "date_matches": date_matches,
            "previous_pending_slots": previous_pending_slots,
            "previous_slots": {
                "check_in_date": previous_slots.get("check_in_date"),
                "check_out_date": previous_slots.get("check_out_date"),
            },
            "next_date_slots": next_date_slots,
            "labeled": date_info.get("labeled", False),
        }
        if date_info.get("check_in_date"):
            extracted["check_in_date"] = date_info["check_in_date"]
        if date_info.get("check_out_date"):
            extracted["check_out_date"] = date_info["check_out_date"]
        if not (date_info.get("check_in_date")
                or date_info.get("check_out_date")):
            if len(date_matches) > 1:
                extracted["check_in_date"] = date_matches[0]
                extracted["check_out_date"] = date_matches[1]
                date_assignment["branch"] = "two_dates"
            elif next_date_slots:
                extracted[next_date_slots[0]] = date_matches[0]
                date_assignment["branch"] = "fill_pending_date_slot"
            elif not previous_slots.get("check_in_date"):
                extracted["check_in_date"] = date_matches[0]
                date_assignment["branch"] = "default_check_in"
            else:
                extracted["check_out_date"] = date_matches[0]
                date_assignment["branch"] = "default_check_out"
        else:
            date_assignment["branch"] = (
                "labeled_roles" if len(date_matches) > 1 else "labeled_date")
        date_assignment["assigned"] = {
            key: value for key, value in extracted.items()
            if key in ("check_in_date", "check_out_date")
        }

    reference_match = RESERVATION_REFERENCE_PATTERN.search(source)
    if reference_match:
        extracted["reservation_reference"] = reference_match.group(1)
    time_match = CALLBACK_TIME_PATTERN.search(source)
    if time_match:
        extracted["callback_time"] = time_match.group(1).strip()

    room_type_question = asks_room_types(source)
    room_has_mention = bool(
        ROOM_REFERENCE_PATTERN.search(source)
        or re.search(
            r"\b(?:room\s*type|room\s*preference|preferred\s+room)\b",
            source, re.IGNORECASE)
        or re.search(r"कमर|रूम", source))
    pending_room_type = bool(
        pending_intent
        and "room_type" in pending_missing_slots
        and "room_type" not in extracted)
    room_type_unknown = bool(
        "room_type" not in extracted
        and is_no_preference(source)
        and (pending_room_type or room_has_mention))
    room_options_requested = bool(
        room_type_question or room_type_unknown)

    raw_pending = source.strip()
    if pending_intent and pending_missing_slots:
        if ("room_number" in pending_missing_slots
                and "room_number" not in extracted):
            room_pending = re.fullmatch(
                r"(?:room\s+(?:number|no\.?|#)?\s*)?#?([A-Za-z0-9-]{1,10})",
                raw_pending, re.IGNORECASE)
            if room_pending and re.search(r"\d", room_pending.group(1)):
                value = room_pending.group(1)
                extracted["room_number"] = value
                pending_fills["room_number"] = value
        if ("reservation_reference" in pending_missing_slots
                and "reservation_reference" not in extracted):
            reference_pending = re.search(
                r"\b(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{4,}\b", raw_pending)
            if reference_pending:
                value = reference_pending.group(0)
                extracted["reservation_reference"] = value
                pending_fills["reservation_reference"] = value
        if len(pending_missing_slots) == 1:
            single_pending = pending_missing_slots[0]
            if (single_pending in ("issue", "requested_change")
                    and single_pending not in extracted
                    and raw_pending):
                extracted[single_pending] = raw_pending
                pending_fills[single_pending] = raw_pending
        numeric_filled = False
        numeric_pending = next(
            (slot for slot in NUMERIC_SLOTS
             if slot in pending_missing_slots
             and slot not in extracted),
            None,
        )
        if numeric_pending:
            numeric_value = number_value(raw_pending)
            if numeric_value is not None and numeric_value > 0:
                extracted[numeric_pending] = numeric_value
                pending_fills[numeric_pending] = numeric_value
                numeric_filled = True
        if ("room_type" in pending_missing_slots
                and "room_type" not in extracted
                and not room_options_requested
                and not numeric_filled):
            ordinal_choice = extract_room_ordinal_choice(raw_pending)
            if ordinal_choice:
                extracted["room_type"] = ordinal_choice
                pending_fills["room_type"] = ordinal_choice

    return {
        "slots": extracted,
        "metadata": {
            "date_matches": date_matches,
            "date_info": date_info,
            "date_assignment": date_assignment,
            "room_type_question": room_type_question,
            "room_type_unknown": room_type_unknown,
            "room_options_requested": room_options_requested,
            "pending_fills": pending_fills,
            "previous_pending_slots": previous_pending_slots,
            "pending_missing_slots": pending_missing_slots,
            "matches": {
                "room_type": room_type,
                "guest_count": guest_count,
                "room_count": (
                    room_count_match.group(0)
                    if room_count_match else None),
                "room_number": (
                    room_number_match.group(0)
                    if room_number_match else None),
                "dates": date_matches,
                "reservation_reference": (
                    reference_match.group(0)
                    if reference_match else None),
                "callback_time": (
                    time_match.group(0) if time_match else None),
            },
        },
    }
