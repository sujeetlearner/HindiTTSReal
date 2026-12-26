"""Enumerate every speakable hotel reply for offline speech pre-rendering."""

from __future__ import annotations

from itertools import combinations

from hotel_booking_responses import (
    BOOKING_CONFIRM_CLOSING,
    BOOKING_CONFIRM_INTRO,
    BOOKING_PROGRESS_PREFIXES,
    BOOKING_UNKNOWN_ROOM_ACK,
)
from hotel_response_pool import (
    HOTEL_ANSWER_POOL,
    HOTEL_FALLBACK_RESPONSE,
    HOTEL_FALLBACK_RESPONSES,
    HOTEL_SLOT_LABELS,
)
from prerendered_speech import normalize_speech_text, resolve_tts_language

try:
    from intent import hotel_multi_intent as multi
except ImportError:  # pragma: no cover - script invocation path
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from intent import hotel_multi_intent as multi

LANGUAGES = ("en", "hi", "hinglish")
FIXED_MULTI_TEXTS = (
    ("intro", multi.INTRO_TEXT),
    ("confirmation", multi.CONFIRM_TEXT),
    ("clarification", multi.CLARIFY_TEXT),
    ("deferral", multi.DEFER_TEXT),
    ("negation_ack", multi.NEGATION_ACK_TEXT),
    ("no_task", multi.NO_TASK_TEXT),
    ("completion_ack", multi.ACK_TEXT),
)


def _iter_phrases(languages=LANGUAGES, hotel_name="the hotel"):
    for entry in HOTEL_ANSWER_POOL:
        intent = entry["intent"]
        required = tuple(entry.get("required_slots") or ())
        for language in languages:
            options = entry["responses"].get(language) or []
            base_texts = []
            for variant, raw in enumerate(options):
                text = raw.format(hotel_name=hotel_name)
                base_texts.append(text)
                yield {
                    "text": text,
                    "language": language,
                    "tts_language": resolve_tts_language(language),
                    "intent": intent,
                    "kind": "answer",
                    "variant": variant,
                }
            labels = multi.SLOT_LABELS.get(
                language, HOTEL_SLOT_LABELS.get(language, {}))
            for count in range(1, len(required) + 1):
                for subset in combinations(required, count):
                    slot_text = ", ".join(
                        labels.get(slot, HOTEL_SLOT_LABELS.get(
                            language, {}).get(slot, slot))
                        for slot in subset
                    )
                    prompt = multi.MISSING_TEXT[language].format(
                        slots=slot_text)
                    yield {
                        "text": prompt,
                        "language": language,
                        "tts_language": resolve_tts_language(language),
                        "intent": intent,
                        "kind": "question",
                        "variant": 0,
                    }
                    for variant, base in enumerate(base_texts):
                        yield {
                            "text": f"{base} {prompt}",
                            "language": language,
                            "tts_language": resolve_tts_language(language),
                            "intent": intent,
                            "kind": "answer_with_question",
                            "variant": variant,
                        }

    for language in languages:
        for variant, raw in enumerate(
                HOTEL_FALLBACK_RESPONSES.get(language, ())):
            yield {
                "text": raw.format(hotel_name=hotel_name),
                "language": language,
                "tts_language": resolve_tts_language(language),
                "intent": "clarify_request",
                "kind": "fallback",
                "variant": variant,
            }
    yield {
        "text": HOTEL_FALLBACK_RESPONSE,
        "language": "en",
        "tts_language": "en",
        "intent": "clarify_request",
        "kind": "fallback_text",
        "variant": 0,
    }

    for kind, mapping in FIXED_MULTI_TEXTS:
        for language in languages:
            text = mapping.get(language)
            if text:
                yield {
                    "text": text,
                    "language": language,
                    "tts_language": resolve_tts_language(language),
                    "intent": "multi_intent",
                    "kind": kind,
                    "variant": 0,
                }

    booking_static_mappings = (
        ("booking_progress_prefix", BOOKING_PROGRESS_PREFIXES),
        ("booking_unknown_room_ack", BOOKING_UNKNOWN_ROOM_ACK),
        ("booking_confirm_intro", BOOKING_CONFIRM_INTRO),
        ("booking_confirm_closing", BOOKING_CONFIRM_CLOSING),
    )
    for kind, mapping in booking_static_mappings:
        for language in languages:
            text = mapping.get(language)
            if not text:
                continue
            yield {
                "text": text.format(hotel_name=hotel_name),
                "language": language,
                "tts_language": resolve_tts_language(language),
                "intent": "new_booking",
                "kind": kind,
                "variant": 0,
            }


def build_speech_corpus(languages=LANGUAGES, hotel_name="the hotel"):
    """Return unique speakable phrases with intent/kind metadata."""
    seen = set()
    phrases = []
    for item in _iter_phrases(languages=languages, hotel_name=hotel_name):
        dedupe_key = (
            item["tts_language"],
            normalize_speech_text(item["text"]),
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        phrases.append(item)
    return phrases


if __name__ == "__main__":
    corpus = build_speech_corpus()
    counts = {}
    for item in corpus:
        counts[item["language"]] = counts.get(item["language"], 0) + 1
    print(f"phrases={len(corpus)} by_language={counts}")
