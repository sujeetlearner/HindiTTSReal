import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBAPP = os.path.join(ROOT, "webapp")
for path in (ROOT, WEBAPP):
    if path not in sys.path:
        sys.path.append(path)

from hotel_booking_responses import (  # noqa: E402
    BOOKING_CONFIRM_CLOSING,
    BOOKING_CONFIRM_INTRO,
    BOOKING_PROGRESS_PREFIXES,
    BOOKING_UNKNOWN_ROOM_ACK,
)
from hotel_response_pool import (  # noqa: E402
    HOTEL_ANSWER_POOL,
    HOTEL_FALLBACK_RESPONSES,
    HOTEL_SLOT_LABELS,
)
from intent import hotel_multi_intent as MI  # noqa: E402
from prerendered_speech import (  # noqa: E402
    PrerenderedSpeechCache,
    normalize_speech_text,
    resolve_tts_language,
    speech_cache_key,
)
from speech_corpus import build_speech_corpus  # noqa: E402
from tts_cache import CachedTTSResponse  # noqa: E402

LANGUAGES = ("en", "hi", "hinglish")


def test_corpus_covers_every_answer_and_missing_slot_question():
    corpus = build_speech_corpus()
    assert len(corpus) > 600
    keys = {
        (normalize_speech_text(item["text"]), item["tts_language"])
        for item in corpus
    }
    assert len(keys) == len(corpus)  # deduplicated

    for entry in HOTEL_ANSWER_POOL:
        required = tuple(entry.get("required_slots") or ())
        for language in LANGUAGES:
            tts_language = resolve_tts_language(language)
            labels = HOTEL_SLOT_LABELS[language]
            for raw in entry["responses"][language]:
                base = raw.format(hotel_name="the hotel")
                assert (
                    normalize_speech_text(base), tts_language) in keys
                for count in range(1, len(required) + 1):
                    from itertools import combinations
                    for subset in combinations(required, count):
                        prompt = MI.MISSING_TEXT[language].format(
                            slots=", ".join(
                                labels.get(slot, slot) for slot in subset))
                        assert (
                            normalize_speech_text(prompt), tts_language
                        ) in keys
                        full = f"{base} {prompt}"
                        assert (
                            normalize_speech_text(full), tts_language
                        ) in keys

    for language in LANGUAGES:
        tts_language = resolve_tts_language(language)
        for raw in HOTEL_FALLBACK_RESPONSES[language]:
            assert (
                normalize_speech_text(raw), tts_language) in keys
        for mapping in (
                BOOKING_PROGRESS_PREFIXES,
                BOOKING_UNKNOWN_ROOM_ACK,
                BOOKING_CONFIRM_INTRO,
                BOOKING_CONFIRM_CLOSING):
            text = mapping[language].format(hotel_name="the hotel")
            assert (normalize_speech_text(text), tts_language) in keys
        for mapping in (
                MI.INTRO_TEXT, MI.CONFIRM_TEXT, MI.CLARIFY_TEXT,
                MI.DEFER_TEXT, MI.NEGATION_ACK_TEXT, MI.NO_TASK_TEXT):
            assert (
                normalize_speech_text(mapping[language]), tts_language
            ) in keys


def test_hinglish_uses_english_tts_key():
    assert resolve_tts_language("hinglish") == "en"
    assert resolve_tts_language("HI") == "hi"
    assert speech_cache_key(
        "Hello, how may I help you?", "builtin:A", "hinglish"
    ) == speech_cache_key(
        "hello how may i help you", "builtin:A", "en")


class FakeStore:
    def __init__(self, voices):
        self.voices = voices
        self.load_calls = []

    def load_voice(self, voice_id, languages=None, corpus_version=None):
        self.load_calls.append((voice_id, languages, corpus_version))
        return dict(self.voices.get(voice_id, {}))


def _resp(voice_id, language="en", pcm=b"\x01\x00" * 2400):
    return CachedTTSResponse(
        pcm, 24000, len(pcm) / 2 / 24000, voice_id, language)


def test_runtime_cache_loads_configured_voice_and_evicts_old_one():
    key_a = speech_cache_key("A reply.", "builtin:A", "en")
    key_b = speech_cache_key("B reply.", "builtin:B", "en")
    resp_a = _resp("builtin:A")
    resp_b = _resp("builtin:B")
    store = FakeStore({
        "builtin:A": {key_a: resp_a},
        "builtin:B": {key_b: resp_b},
        "builtin:Empty": {},
    })
    cache = PrerenderedSpeechCache(
        store=store,
        voice_id="builtin:A",
        languages=("en", "hi", "hinglish"),
        corpus_version="1",
    )
    assert cache.preload() == 1
    assert cache.active_voice_id == "builtin:A"
    assert cache.lookup(key_a) is resp_a
    assert cache.contains(key_a)

    assert cache.ensure_voice("builtin:B") is True
    assert cache.active_voice_id == "builtin:B"
    assert cache.contains(key_a) is False
    assert cache.lookup(key_b) is resp_b
    stats = cache.stats()
    assert stats["voice_switches"] == 1
    assert stats["last_evicted_voice"] == "builtin:A"
    assert stats["last_evicted_entries"] == 1
    assert stats["entries"] == 1

    assert cache.ensure_voice("builtin:Empty") is False
    assert cache.active_voice_id == "builtin:B"
    assert "builtin:Empty" in cache.stats()["missing_voices"]
    # a known-missing voice is not queried again
    calls = len(store.load_calls)
    assert cache.ensure_voice("builtin:Empty") is False
    assert len(store.load_calls) == calls

    before = len(store.load_calls)
    assert cache.ensure_voice("clone:deadbeef") is False
    assert len(store.load_calls) == before
    assert cache.active_voice_id == "builtin:B"


def _rule(intent, responses, required=()):
    return {
        "intent": intent,
        "category": intent,
        "triggers": (),
        "required_slots": tuple(required),
        "responses": {"en": list(responses)},
        "next_action": f"action_{intent}",
        "requires_backend": True,
        "requires_human": False,
    }


def test_multi_intent_response_segments_join_to_same_reply():
    rules = [
        _rule("new_booking", ["Book it."],
              ("check_in_date", "room_type")),
        _rule("airport_transfer", ["Airport pickup arranged."]),
    ]
    planner = MI.MultiIntentPlanner(rules)
    plan = {
        "status": "ready_for_backend",
        "tasks": [
            {
                "task_id": "T1",
                "intent": "new_booking",
                "status": "needs_slots",
                "slots": {},
                "missing_slots": ["check_in_date"],
                "confirmation_required": False,
            },
            {
                "task_id": "T2",
                "intent": "airport_transfer",
                "status": "ready_for_backend",
                "slots": {},
                "missing_slots": [],
                "confirmation_required": True,
            },
        ],
    }
    segments = planner.response_segments(
        plan, language="en", hotel_name="the hotel", turn_number=0)
    assert segments == [
        MI.INTRO_TEXT["en"],
        "Book it.",
        "Please share: check-in date.",
        MI.ACK_TEXT["en"],
        MI.CONFIRM_TEXT["en"],
    ]
    assert " ".join(segments) == planner.format_response(
        plan, language="en", hotel_name="the hotel", turn_number=0)

    emergency = {
        "status": "emergency",
        "tasks": [
            {
                "task_id": "T1",
                "intent": MI.EMERGENCY_INTENT,
                "status": "ready_for_backend",
                "slots": {},
                "missing_slots": [],
                "confirmation_required": False,
            },
            {
                "task_id": "T2",
                "intent": "airport_transfer",
                "status": "deferred",
                "slots": {},
                "missing_slots": [],
                "confirmation_required": False,
            },
        ],
    }
    emergency_segments = planner.response_segments(emergency)
    assert emergency_segments[-1] == MI.DEFER_TEXT["en"]
    assert " ".join(emergency_segments) == planner.format_response(emergency)
