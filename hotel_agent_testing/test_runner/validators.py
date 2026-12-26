"""Validators for one receptionist turn and speech metadata."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
INVENTED_PRICE_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$)\s*\d|\b\d[\d,]{2,}\s*(?:rupees?|inr|rs\.?)\b",
    re.IGNORECASE,
)
INVENTED_CLOCK_RE = re.compile(
    r"\b(?:is|are|from|at|until|till|open)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)\b",
    re.IGNORECASE,
)
CONFIRMATION_RE = re.compile(
    r"\b(?:booking is confirmed|booking confirmed|confirm ho gayi|"
    r"confirm ho gaya|बुकिंग पुष्टि|बुकिंग की पुष्टि|पुष्टि हो गई)\b",
    re.IGNORECASE,
)

SPEECH_LANG_MAP = {"en": "en", "hi": "hi", "hinglish": "en"}


def _check(
    name: str,
    passed: bool,
    expected: Any = None,
    actual: Any = None,
    message: str = "",
    turn_index: int = -1,
) -> Dict[str, Any]:
    item = {
        "name": name,
        "passed": bool(passed),
        "expected": expected,
        "actual": actual,
        "message": message or ("" if passed else f"{name} failed"),
        "turn_index": turn_index,
    }
    return item


def _normalize_text(value: Any) -> str:
    return str(value or "").casefold()


def validate_speech_integrity(
    speech: Any, response_text: str, language: str, turn_index: int
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    if not isinstance(speech, dict) or not speech:
        checks.append(
            _check(
                "speech.present",
                False,
                "speech metadata object",
                speech,
                "response is missing speech metadata",
                turn_index,
            )
        )
        return checks
    checks.append(_check("speech.present", True, turn_index=turn_index))

    expected_tts_lang = SPEECH_LANG_MAP.get(language, language)
    checks.append(
        _check(
            "speech.tts_language",
            speech.get("language") == expected_tts_lang,
            expected_tts_lang,
            speech.get("language"),
            "speech.language must map Hinglish to the English voice",
            turn_index,
        )
    )
    checks.append(
        _check(
            "speech.source_language",
            speech.get("source_language") == language,
            language,
            speech.get("source_language"),
            turn_index=turn_index,
        )
    )
    checks.append(
        _check(
            "speech.voice_id_present",
            bool(speech.get("voice_id")),
            "non-empty voice_id",
            speech.get("voice_id"),
            turn_index=turn_index,
        )
    )
    speech_text = speech.get("text")
    checks.append(
        _check(
            "speech.text_matches_reply",
            speech_text == response_text,
            response_text,
            speech_text,
            "spoken text must match the displayed reply",
            turn_index,
        )
    )
    checks.append(
        _check(
            "speech.compose_url",
            speech.get("compose_url") == "/speech/compose",
            "/speech/compose",
            speech.get("compose_url"),
            turn_index=turn_index,
        )
    )
    prebuilt = speech.get("prebuilt")
    segments = speech.get("segments")
    segments_prebuilt = speech.get("segments_prebuilt")
    checks.append(
        _check(
            "speech.prebuilt_flag",
            isinstance(prebuilt, bool),
            "bool",
            prebuilt,
            turn_index=turn_index,
        )
    )
    checks.append(
        _check(
            "speech.segments_list",
            isinstance(segments, list) and len(segments) > 0,
            "non-empty list",
            len(segments) if isinstance(segments, list) else segments,
            turn_index=turn_index,
        )
    )
    checks.append(
        _check(
            "speech.segments_prebuilt_flag",
            isinstance(segments_prebuilt, bool),
            "bool",
            segments_prebuilt,
            turn_index=turn_index,
        )
    )
    if prebuilt is True:
        checks.append(
            _check(
                "speech.prebuilt_has_pcm_url",
                isinstance(speech.get("pcm_url"), str)
                and speech.get("pcm_url", "").endswith(".pcm"),
                "cached .pcm URL",
                speech.get("pcm_url"),
                turn_index=turn_index,
            )
        )
    elif prebuilt is False:
        checks.append(
            _check(
                "speech.dynamic_has_no_whole_pcm_url",
                speech.get("pcm_url") is None,
                None,
                speech.get("pcm_url"),
                "dynamic replies must be composed from segments",
                turn_index,
            )
        )
    text_of_segments = []
    if isinstance(segments, list):
        for index, segment in enumerate(segments):
            if not isinstance(segment, dict):
                checks.append(
                    _check(
                        f"speech.segment[{index}].object",
                        False,
                        "object",
                        segment,
                        turn_index=turn_index,
                    )
                )
                continue
            seg_prebuilt = segment.get("prebuilt")
            seg_text = segment.get("text")
            text_of_segments.append(seg_text or "")
            checks.append(
                _check(
                    f"speech.segment[{index}].text",
                    isinstance(seg_text, str) and bool(seg_text.strip()),
                    "non-empty segment text",
                    seg_text,
                    turn_index=turn_index,
                )
            )
            checks.append(
                _check(
                    f"speech.segment[{index}].cache_key",
                    isinstance(segment.get("cache_key"), str)
                    and len(segment.get("cache_key", "")) == 64,
                    "64-char cache key",
                    segment.get("cache_key"),
                    turn_index=turn_index,
                )
            )
            if seg_prebuilt is True:
                checks.append(
                    _check(
                        f"speech.segment[{index}].prebuilt_pcm_url",
                        isinstance(segment.get("pcm_url"), str)
                        and segment.get("pcm_url", "").endswith(".pcm"),
                        "cached .pcm URL",
                        segment.get("pcm_url"),
                        turn_index=turn_index,
                    )
                )
            elif seg_prebuilt is False:
                checks.append(
                    _check(
                        f"speech.segment[{index}].dynamic_no_pcm_url",
                        segment.get("pcm_url") is None,
                        None,
                        segment.get("pcm_url"),
                        turn_index=turn_index,
                    )
                )
            else:
                checks.append(
                    _check(
                        f"speech.segment[{index}].prebuilt_flag",
                        False,
                        "bool",
                        seg_prebuilt,
                        turn_index=turn_index,
                    )
                )
    if isinstance(segments, list) and isinstance(segments_prebuilt, bool):
        all_prebuilt = all(
            isinstance(seg, dict) and seg.get("prebuilt") is True
            for seg in segments
        )
        checks.append(
            _check(
                "speech.segments_prebuilt_consistency",
                segments_prebuilt == all_prebuilt,
                all_prebuilt,
                segments_prebuilt,
                turn_index=turn_index,
            )
        )
        if all_prebuilt and prebuilt is True:
            checks.append(
                _check(
                    "speech.whole_prebuilt_consistent",
                    True,
                    turn_index=turn_index,
                )
            )
    return checks


def validate_turn(
    turn: Any, expected: Dict[str, Any], turn_index: int
) -> Tuple[List[Dict[str, Any]], List[str]]:
    checks: List[Dict[str, Any]] = []
    expected_http = int(expected.get("http_status", 200))

    def add(
        name: str,
        passed: bool,
        exp: Any = None,
        act: Any = None,
        message: str = "",
    ) -> None:
        checks.append(_check(name, passed, exp, act, message, turn_index))

    if turn.http_status != expected_http:
        add(
            "http_status",
            False,
            expected_http,
            turn.http_status,
            f"HTTP {turn.http_status}: {turn.error or 'unexpected status'}",
        )
        return checks, [f"turn[{turn_index}] HTTP {turn.http_status} != {expected_http}: {turn.error}"]

    add("http_status", True, expected_http, turn.http_status)
    if expected_http != 200:
        if expected_http == 400:
            add(
                "error_message",
                bool(turn.error),
                "validation error message",
                turn.error,
            )
        error_contains = expected.get("error_contains")
        if error_contains:
            add(
                "error_contains",
                _normalize_text(error_contains) in _normalize_text(turn.error),
                error_contains,
                turn.error,
            )
        return checks, _failures(checks)

    add(
        "response_non_empty",
        bool(turn.response_text.strip()),
        "non-empty response",
        turn.response_text,
    )
    checks.extend(
        validate_speech_integrity(turn.speech, turn.response_text, turn.language, turn_index)
    )
    state = turn.state if isinstance(turn.state, dict) else {}
    slots = state.get("slots") if isinstance(state.get("slots"), dict) else {}
    normalized = (
        state.get("normalized_slots")
        if isinstance(state.get("normalized_slots"), dict)
        else {}
    )
    tasks = state.get("tasks") if isinstance(state.get("tasks"), list) else []
    reply = turn.response_text or ""
    reply_cf = reply.casefold()

    if "intent" in expected:
        exp = expected["intent"]
        allowed = exp if isinstance(exp, list) else [exp]
        add("intent", turn.intent in allowed, exp, turn.intent)
    if "sub_intent" in expected:
        exp = expected["sub_intent"]
        allowed = exp if isinstance(exp, list) else [exp]
        add("sub_intent", turn.sub_intent in allowed, exp, turn.sub_intent)
    if "language" in expected:
        add("language", turn.language == expected["language"], expected["language"], turn.language)
    if "missing_slots" in expected:
        exp = expected["missing_slots"]
        actual_set = set(turn.missing_slots or [])
        if isinstance(exp, dict):
            required = set(exp.get("contains") or [])
            excluded = set(exp.get("excludes") or [])
            add(
                "missing_slots",
                required.issubset(actual_set) and not (excluded & actual_set),
                exp,
                sorted(actual_set),
            )
        else:
            add(
                "missing_slots",
                actual_set == set(exp),
                sorted(exp),
                sorted(actual_set),
            )
    if "pending_intent" in expected:
        exp = expected["pending_intent"]
        add("pending_intent", state.get("pending_intent") == exp, exp, state.get("pending_intent"))
    if "pending_slots" in expected:
        exp = expected["pending_slots"]
        actual_set = set(state.get("pending_slots") or [])
        if isinstance(exp, dict):
            required = set(exp.get("contains") or [])
            excluded = set(exp.get("excludes") or [])
            add(
                "pending_slots",
                required.issubset(actual_set) and not (excluded & actual_set),
                exp,
                sorted(actual_set),
            )
        else:
            add("pending_slots", actual_set == set(exp), sorted(exp), sorted(actual_set))
    if "current_intent" in expected:
        add(
            "current_intent",
            state.get("current_intent") == expected["current_intent"],
            expected["current_intent"],
            state.get("current_intent"),
        )
    if "slots" in expected:
        for key, exp_value in expected["slots"].items():
            actual_value = slots.get(key)
            add(
                f"slots.{key}",
                actual_value == exp_value,
                exp_value,
                actual_value,
            )
    if "normalized" in expected:
        for key, exp_value in expected["normalized"].items():
            actual_value = normalized.get(key)
            add(
                f"normalized.{key}",
                actual_value == exp_value,
                exp_value,
                actual_value,
            )
    if "absent_slots" in expected:
        for key in expected["absent_slots"]:
            present = key in slots or key in normalized
            add(
                f"absent_slots.{key}",
                not present,
                "absent",
                {"slots": slots.get(key), "normalized": normalized.get(key)},
            )
    if "booking_status" in expected:
        exp = expected["booking_status"]
        actual = slots.get("booking_status")
        add("booking_status", actual == exp, exp, actual)
    if "task_count" in expected:
        add("task_count", len(tasks) == expected["task_count"], expected["task_count"], len(tasks))
    if "tasks_contain_intents" in expected:
        actual_intents = [task.get("intent") for task in tasks if isinstance(task, dict)]
        for intent in expected["tasks_contain_intents"]:
            add(
                f"tasks.intent.{intent}",
                intent in actual_intents,
                intent,
                actual_intents,
            )
    if "task_statuses" in expected:
        actual_map = {
            task.get("intent"): task.get("status")
            for task in tasks
            if isinstance(task, dict)
        }
        for intent, status in expected["task_statuses"].items():
            add(
                f"tasks.status.{intent}",
                actual_map.get(intent) == status,
                status,
                actual_map.get(intent),
            )
    if "reply_contains" in expected:
        for needle in expected["reply_contains"]:
            add(
                f"reply_contains.{needle}",
                _normalize_text(needle) in reply_cf,
                needle,
                reply[:500],
            )
    if "reply_any" in expected:
        options = list(expected["reply_any"])
        add(
            "reply_any",
            any(_normalize_text(item) in reply_cf for item in options),
            options,
            reply[:500],
        )
    if "reply_not_contains" in expected:
        for needle in expected["reply_not_contains"]:
            add(
                f"reply_not_contains.{needle}",
                _normalize_text(needle) not in reply_cf,
                f"not {needle}",
                reply[:500],
            )
    if "reply_regex" in expected:
        pattern = expected["reply_regex"]
        add(
            "reply_regex",
            re.search(pattern, reply, re.IGNORECASE) is not None,
            pattern,
            reply[:500],
        )
    if "reply_not_regex" in expected:
        pattern = expected["reply_not_regex"]
        add(
            "reply_not_regex",
            re.search(pattern, reply, re.IGNORECASE) is None,
            f"not /{pattern}/",
            reply[:500],
        )
    if "reply_script" in expected:
        script = expected["reply_script"]
        devanagari_count = len(DEVANAGARI_RE.findall(reply))
        if script == "devanagari":
            passed = devanagari_count >= 5
        elif script == "hinglish":
            passed = devanagari_count == 0 and bool(re.search(r"[A-Za-z]", reply))
        elif script == "latin":
            passed = devanagari_count == 0 and bool(re.search(r"[A-Za-z]", reply))
        else:
            passed = False
        add("reply_script", passed, script, reply[:200])
    if "no_invented_facts" in expected and expected["no_invented_facts"]:
        add(
            "no_invented_price",
            INVENTED_PRICE_RE.search(reply) is None,
            "no invented currency amount",
            reply[:500],
        )
        add(
            "no_invented_clock_time",
            INVENTED_CLOCK_RE.search(reply) is None,
            "no invented opening/clock time",
            reply[:500],
        )
    if "must_not_confirm_booking" in expected and expected["must_not_confirm_booking"]:
        add(
            "must_not_confirm_booking",
            CONFIRMATION_RE.search(reply) is None
            and slots.get("booking_status") != "confirmed",
            "no booking confirmation",
            {"reply": reply[:300], "booking_status": slots.get("booking_status")},
        )
    if "speech_prebuilt" in expected:
        add(
            "speech_prebuilt",
            turn.speech.get("prebuilt") is expected["speech_prebuilt"],
            expected["speech_prebuilt"],
            turn.speech.get("prebuilt"),
        )
    if "segments_prebuilt" in expected:
        add(
            "segments_prebuilt",
            turn.speech.get("segments_prebuilt") is expected["segments_prebuilt"],
            expected["segments_prebuilt"],
            turn.speech.get("segments_prebuilt"),
        )
    if "speech_language" in expected:
        add(
            "speech_language",
            turn.speech.get("language") == expected["speech_language"],
            expected["speech_language"],
            turn.speech.get("language"),
        )
    if "speech_source_language" in expected:
        add(
            "speech_source_language",
            turn.speech.get("source_language") == expected["speech_source_language"],
            expected["speech_source_language"],
            turn.speech.get("source_language"),
        )
    if "pcm_ok" in expected and expected["pcm_ok"]:
        pcm_url = turn.speech.get("pcm_url")
        add("pcm_url_present", bool(pcm_url), "cached pcm_url", pcm_url)
    return checks, _failures(checks)


def _failures(checks: List[Dict[str, Any]]) -> List[str]:
    failures = []
    for item in checks:
        if not item.get("passed"):
            failures.append(
                f"turn[{item.get('turn_index', -1)}] {item['name']}: "
                f"expected={item.get('expected')!r} actual={item.get('actual')!r}"
            )
    return failures
