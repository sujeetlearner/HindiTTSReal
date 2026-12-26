"""Deterministic booking dialog responses and slot summaries."""

from __future__ import annotations

from hotel_response_pool import (
    HOTEL_ROOM_OPTIONS_RESPONSE,
    HOTEL_SLOT_LABELS,
)

DEFAULT_ROOM_NUMBER = "512"
LANGUAGE_ALIASES = ("en", "hi", "hinglish")
DEFAULT_BOOKING_ROOM_NUMBER = DEFAULT_ROOM_NUMBER

BOOKING_PROGRESS_PREFIXES = {
    "en": "I have noted:",
    "hi": "मैंने यह जानकारी नोट कर ली है।",
    "hinglish": "Maine yeh details note kar li hain.",
}
BOOKING_UNKNOWN_ROOM_ACK = {
    "en": "No problem.",
    "hi": "कोई बात नहीं, बिलकुल ठीक है।",
    "hinglish": "Koi baat nahi.",
}
BOOKING_CONFIRM_INTRO = {
    "en": "Your booking is confirmed.",
    "hi": "आपकी बुकिंग पक्की हो गई है।",
    "hinglish": "Aapki booking confirm ho gayi hai.",
}
BOOKING_DUPLICATE_RESPONSE = {
    "en": (
        "You already have an existing booking for these details. "
        "I can help with another booking or another room if you need one."
    ),
    "hi": (
        "इन विवरणों के लिए आपकी बुकिंग पहले से मौजूद है। "
        "ज़रूरत हो तो मैं दूसरी बुकिंग या दूसरे कमरे में मदद कर सकता हूँ।"
    ),
    "hinglish": (
        "In details ke liye aapki booking pehle se existing hai. "
        "Zaroorat ho toh main another booking ya another room mein help kar sakta hoon."
    ),
}
BOOKING_CONFIRM_CLOSING = {
    "en": "Thank you for calling {hotel_name}. We look forward to welcoming you. Goodbye!",
    "hi": "{hotel_name} में कॉल करने के लिए धन्यवाद। फिर मिलेंगे, नमस्ते!",
    "hinglish": "Thank you for calling {hotel_name}. We look forward to welcoming you. Goodbye!",
}


def _lang(language):
    return language if language in LANGUAGE_ALIASES else "en"


def _safe_str(value):
    return "" if value is None else str(value).strip()


def _room_count_value(slots):
    raw = (slots or {}).get("room_count")
    if raw in (None, ""):
        return None
    try:
        count = int(raw)
    except (TypeError, ValueError):
        return None
    return count if count > 1 else None


def booking_progress_segments(slots, language="en"):
    """Return cached-prefix + dynamic-details segments for progress."""
    slots = slots or {}
    lang = _lang(language)
    parts = []
    check_in = _safe_str(slots.get("check_in_date"))
    check_out = _safe_str(slots.get("check_out_date"))
    guest_count = slots.get("guest_count")
    room_count = _room_count_value(slots)
    room_type = _safe_str(slots.get("room_type"))
    if check_in:
        if lang == "hi":
            parts.append(f"चेक-इन {check_in}")
        elif lang == "hinglish":
            parts.append(f"check-in {check_in}")
        else:
            parts.append(f"check-in on {check_in}")
    if check_out:
        if lang == "hi":
            parts.append(f"चेक-आउट {check_out}")
        elif lang == "hinglish":
            parts.append(f"check-out {check_out}")
        else:
            parts.append(f"check-out on {check_out}")
    if guest_count not in (None, ""):
        if lang == "hi":
            parts.append(f"{guest_count} मेहमान")
        else:
            parts.append(f"{guest_count} guests")
    if room_count:
        if lang == "hi":
            parts.append(f"{room_count} कमरे")
        else:
            parts.append(f"{room_count} rooms")
    if room_type:
        if lang == "hi":
            parts.append(f"{room_type} कमरा")
        else:
            parts.append(f"a {room_type} room")
    if not parts:
        return []
    if lang == "hi":
        joined = (
            ", ".join(parts[:-1]) + " और " + parts[-1]
            if len(parts) > 1 else parts[0]
        )
        tail = f"{joined}।"
    elif lang == "hinglish":
        joined = (
            ", ".join(parts[:-1]) + " aur " + parts[-1]
            if len(parts) > 1 else parts[0]
        )
        tail = f"{joined}."
    else:
        joined = (
            ", ".join(parts[:-1]) + " and " + parts[-1]
            if len(parts) > 1 else parts[0]
        )
        tail = f"{joined}."
    return [BOOKING_PROGRESS_PREFIXES[lang], tail]


def format_booking_progress(slots, language="en"):
    return " ".join(booking_progress_segments(slots, language=language))


def format_missing_slots(missing_slots, language="en"):
    lang = _lang(language)
    labels = HOTEL_SLOT_LABELS.get(lang, HOTEL_SLOT_LABELS["en"])
    missing_text = ", ".join(
        labels.get(slot, slot) for slot in missing_slots)
    if not missing_text:
        return ""
    if lang == "hi":
        return f" कृपया यह जानकारी बताइए: {missing_text}।"
    if lang == "hinglish":
        return f" Please yeh details batayein: {missing_text}."
    return f" Please share: {missing_text}."


def duplicate_booking_response(language="en"):
    return BOOKING_DUPLICATE_RESPONSE[_lang(language)]


def room_options_response(language="en"):
    lang = _lang(language)
    return HOTEL_ROOM_OPTIONS_RESPONSE.get(
        lang, HOTEL_ROOM_OPTIONS_RESPONSE["en"])


def compose_booking_incomplete_response_segments(
        slots, missing_slots, language="en", base_text="",
        room_options_requested=False, room_unknown=False):
    """Build speakable segments: cached phrases + dynamic slot details."""
    lang = _lang(language)
    missing_slots = list(missing_slots or [])
    segments = booking_progress_segments(slots, language=lang)
    if not segments and (base_text or "").strip():
        segments.append(base_text.strip())
    non_room_missing = [
        slot for slot in missing_slots if slot != "room_type"]
    if non_room_missing:
        prompt = format_missing_slots(
            non_room_missing, language=lang).strip()
        if prompt:
            segments.append(prompt)
    if "room_type" in missing_slots or room_options_requested:
        if room_unknown:
            segments.append(BOOKING_UNKNOWN_ROOM_ACK[lang])
        options = room_options_response(lang).strip()
        if options:
            segments.append(options)
    return [segment for segment in segments if segment]


def compose_booking_incomplete_response(
        slots, missing_slots, language="en", base_text="",
        room_options_requested=False, room_unknown=False):
    """Build a concise reply that acknowledges saved slots and asks only
    for information that is still missing, with explicit room choices."""
    return " ".join(compose_booking_incomplete_response_segments(
        slots, missing_slots, language=language, base_text=base_text,
        room_options_requested=room_options_requested,
        room_unknown=room_unknown))


def booking_confirmation_segments(slots, language="en",
                                  hotel_name="the hotel",
                                  room_number=None):
    """Return static framing + dynamic booking-details segments."""
    slots = slots or {}
    lang = _lang(language)
    check_in = _safe_str(slots.get("check_in_date")) or "the selected date"
    check_out = _safe_str(slots.get("check_out_date")) or "the selected date"
    guest_count = slots.get("guest_count", "")
    room_count = _room_count_value(slots)
    room_type = _safe_str(slots.get("room_type")) or "selected"
    room_number = _safe_str(room_number or slots.get("room_number")
                            or DEFAULT_ROOM_NUMBER)
    rooms_part_hi = f" कमरे: {room_count};" if room_count else ""
    rooms_part_en = f" rooms: {room_count};" if room_count else ""
    if lang == "hi":
        details = (
            f"चेक-इन: {check_in}; चेक-आउट: {check_out}; "
            f"मेहमान: {guest_count};{rooms_part_hi} "
            f"कमरे का प्रकार: {room_type}; "
            f"कमरा नंबर: {room_number}।"
        )
    elif lang == "hinglish":
        details = (
            f"Check-in: {check_in}; check-out: {check_out}; "
            f"guests: {guest_count};{rooms_part_en} room type: {room_type}; "
            f"room number: {room_number}."
        )
    else:
        details = (
            f"Check-in: {check_in}; check-out: {check_out}; "
            f"guests: {guest_count};{rooms_part_en} room type: {room_type}; "
            f"room number: {room_number}."
        )
    return [
        BOOKING_CONFIRM_INTRO[lang],
        details,
        BOOKING_CONFIRM_CLOSING[lang].format(hotel_name=hotel_name),
    ]


def booking_confirmation_text(slots, language="en", hotel_name="the hotel",
                              room_number=None):
    return " ".join(booking_confirmation_segments(
        slots, language=language, hotel_name=hotel_name,
        room_number=room_number))
