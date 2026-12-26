"""Runs generated scenarios against a live receptionist adapter."""

from __future__ import annotations

import time
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from hotel_agent_testing.receptionist.adapter import HotelAgentAdapter, SessionHandle, Turn
from hotel_agent_testing.scenarios.models import Scenario
from hotel_agent_testing.test_runner.validators import _check, validate_turn


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _turn_to_transcript(turn: Turn) -> Dict[str, Any]:
    return {
        "user_text": turn.input_text,
        "language": turn.language,
        "http_status": turn.http_status,
        "latency_ms": turn.latency_ms,
        "response_text": turn.response_text,
        "intent": turn.intent,
        "sub_intent": turn.sub_intent,
        "extracted_slots": turn.extracted_slots,
        "missing_slots": turn.missing_slots,
        "normalized_slots": turn.normalized_slots,
        "state": turn.state,
        "speech": turn.speech,
        "next_action": turn.next_action,
        "requires_backend": turn.requires_backend,
        "requires_human": turn.requires_human,
        "should_hangup": turn.should_hangup,
        "debug_trace_id": turn.debug_trace_id,
        "error": turn.error,
    }


def _greeting_pseudo_turn(handle: SessionHandle) -> Turn:
    greeting = handle.greeting or {}
    return Turn(
        input_text="",
        language=greeting.get("language") or handle.language,
        response_text=greeting.get("response_text") or "",
        intent=greeting.get("intent"),
        sub_intent=greeting.get("sub_intent"),
        extracted_slots=greeting.get("extracted_slots") or {},
        missing_slots=list(greeting.get("missing_slots") or []),
        normalized_slots=greeting.get("normalized_slots") or {},
        state=greeting.get("state") or {},
        speech=greeting.get("speech") or {},
        http_status=200,
        latency_ms=float(greeting.get("latency_ms") or 0.0),
        debug_trace_id=handle.debug_trace_id,
        next_action=greeting.get("next_action"),
        requires_backend=bool(greeting.get("requires_backend")),
        requires_human=bool(greeting.get("requires_human")),
        should_hangup=bool(greeting.get("should_hangup")),
        raw=greeting,
    )


def _failures_from_checks(checks: List[Dict[str, Any]], prefix: str = "") -> List[str]:
    failures = []
    for item in checks:
        if not item.get("passed"):
            label = f"{prefix}{item['name']}"
            failures.append(
                f"{label}: expected={item.get('expected')!r} actual={item.get('actual')!r}"
            )
    return failures


class ConversationRunner:
    def __init__(
        self,
        adapter: HotelAgentAdapter,
        fetch_pcm: bool = True,
        run_voice_checks: bool = True,
    ) -> None:
        self.adapter = adapter
        self.fetch_pcm = fetch_pcm
        self.run_voice_checks = run_voice_checks

    def run(self, scenario: Scenario) -> Dict[str, Any]:
        started_at = _now_iso()
        t0 = time.perf_counter()
        checks: List[Dict[str, Any]] = []
        failures: List[str] = []
        transcript: List[Dict[str, Any]] = []
        handle: Optional[SessionHandle] = None
        session_ended = False
        error: Optional[str] = None
        greeting_info: Dict[str, Any] = {}
        greeting_text = ""
        greeting_speech: Dict[str, Any] = {}

        try:
            handle = self.adapter.start_session(
                language=scenario.initial_language,
                speaker=scenario.speaker,
            )
            greeting_speech = handle.greeting.get("speech") or {}
            greeting_text = handle.greeting.get("response_text") or ""
            greeting_info = {
                "response_text": greeting_text,
                "intent": handle.greeting.get("intent"),
                "sub_intent": handle.greeting.get("sub_intent"),
                "language": handle.greeting.get("language"),
                "speech": greeting_speech,
                "debug_trace_id": handle.debug_trace_id,
            }
            for name in scenario.checks:
                if name in ("greeting_cache", "greeting_compose", "repeat_greeting"):
                    self._run_greeting_checks(
                        scenario, handle, name, checks, failures
                    )
                elif name == "invalid_cache_404":
                    self._run_invalid_cache_check(checks, failures)
            for index, spec in enumerate(scenario.turns, start=1):
                turn_language = spec.get("language") or handle.language
                expected = dict(spec.get("expected") or {})
                turn = self.adapter.say(
                    handle.session_id,
                    spec.get("message", ""),
                    language=turn_language,
                    speaker=spec.get("speaker") or handle.speaker,
                    timeout=spec.get("timeout"),
                )
                transcript.append(_turn_to_transcript(turn))
                turn_checks, turn_failures = validate_turn(turn, expected, index)
                checks.extend(turn_checks)
                failures.extend(turn_failures)
                if turn.http_status == 200 and self.run_voice_checks:
                    self._run_turn_voice_checks(
                        turn, expected, index, handle, checks, failures
                    )
                if turn.http_status == 0:
                    break
            for name in scenario.checks:
                if name == "debug_trace":
                    self._run_debug_trace_check(
                        handle, transcript, checks, failures
                    )
                elif name == "end_session_404":
                    session_ended = self._run_end_session_check(
                        handle, checks, failures
                    )
                elif name not in (
                    "greeting_cache",
                    "greeting_compose",
                    "repeat_greeting",
                    "invalid_cache_404",
                    "debug_trace",
                    "end_session_404",
                ):
                    checks.append(
                        _check(
                            f"scenario.unknown_check.{name}",
                            False,
                            "known scenario check",
                            name,
                        )
                    )
                    failures.append(f"unknown scenario check: {name}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures.append(f"runner exception: {error}")
            checks.append(
                _check(
                    "runner.exception",
                    False,
                    "no exception",
                    error,
                    traceback.format_exc()[-1500:],
                )
            )
        finally:
            if handle is not None and not session_ended:
                try:
                    self.adapter.end_session(handle.session_id)
                except Exception:
                    pass

        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        passed = not failures
        return {
            "scenario_id": scenario.id,
            "name": scenario.name,
            "category": scenario.category,
            "persona": scenario.persona,
            "description": scenario.description,
            "tags": scenario.tags,
            "initial_language": scenario.initial_language,
            "speaker": handle.speaker if handle else scenario.speaker,
            "status": "passed" if passed else "failed",
            "started_at": started_at,
            "duration_ms": duration_ms,
            "turn_count": len(transcript),
            "greeting": greeting_info,
            "transcript": transcript,
            "checks": checks,
            "failure_count": len(failures),
            "failures": failures,
            "error": error,
        }

    def _run_turn_voice_checks(
        self,
        turn: Turn,
        expected: Dict[str, Any],
        turn_index: int,
        handle: SessionHandle,
        checks: List[Dict[str, Any]],
        failures: List[str],
    ) -> None:
        speech = turn.speech if isinstance(turn.speech, dict) else {}
        if self.fetch_pcm and expected.get("pcm_ok"):
            pcm_url = speech.get("pcm_url")
            fetched = self.adapter.fetch_pcm(pcm_url)
            checks.append(
                _check(
                    "speech.pcm_fetch",
                    fetched.get("ok") is True,
                    "HTTP 200 non-empty cached pcm",
                    fetched,
                    turn_index=turn_index,
                )
            )
            checks.append(
                _check(
                    "speech.pcm_cache_header",
                    fetched.get("x_cache") == "PRELOADED",
                    "X-Cache: PRELOADED",
                    fetched.get("x_cache"),
                    turn_index=turn_index,
                )
            )
            checks.append(
                _check(
                    "speech.pcm_content_type",
                    str(fetched.get("content_type") or "").startswith("audio/pcm"),
                    "audio/pcm",
                    fetched.get("content_type"),
                    turn_index=turn_index,
                )
            )
            failures.extend(_failures_from_checks(checks[-3:], f"turn[{turn_index}] "))
        compose_cache = expected.get("compose_cache")
        if compose_cache:
            segments = speech.get("segments") or []
            segment_texts = [
                seg.get("text", "")
                for seg in segments
                if isinstance(seg, dict) and seg.get("text")
            ]
            result = self.adapter.compose_speech(
                segment_texts,
                language=handle.language,
                speaker=handle.speaker,
                timeout=expected.get("compose_timeout", 300.0),
            )
            new_checks = [
                _check(
                    "speech.compose_ok",
                    result.get("ok") is True,
                    "HTTP 200 non-empty audio",
                    result,
                    turn_index=turn_index,
                ),
                _check(
                    "speech.compose_cache",
                    result.get("x_cache") == compose_cache,
                    compose_cache,
                    result.get("x_cache"),
                    turn_index=turn_index,
                ),
                _check(
                    "speech.compose_content_type",
                    str(result.get("content_type") or "").startswith("audio/pcm"),
                    "audio/pcm",
                    result.get("content_type"),
                    turn_index=turn_index,
                ),
            ]
            checks.extend(new_checks)
            failures.extend(_failures_from_checks(new_checks, f"turn[{turn_index}] "))

    def _run_greeting_checks(
        self,
        scenario: Scenario,
        handle: SessionHandle,
        name: str,
        checks: List[Dict[str, Any]],
        failures: List[str],
    ) -> None:
        if name in ("greeting_cache", "greeting_compose"):
            if name == "greeting_cache":
                pseudo = _greeting_pseudo_turn(handle)
                greeting_checks, greeting_failures = validate_turn(
                    pseudo, {"http_status": 200}, 0
                )
                for item in greeting_checks:
                    item["name"] = f"greeting.{item['name']}"
                checks.extend(greeting_checks)
                failures.extend(
                    f"greeting.{failure}" for failure in greeting_failures
                )
                extra_checks = [
                    _check(
                        "greeting.prebuilt",
                        pseudo.speech.get("prebuilt") is True,
                        True,
                        pseudo.speech.get("prebuilt"),
                    ),
                    _check(
                        "greeting.response_non_empty",
                        bool(pseudo.response_text.strip()),
                        "non-empty greeting",
                        pseudo.response_text,
                    ),
                ]
                checks.extend(extra_checks)
                failures.extend(
                    _failures_from_checks(extra_checks, "greeting ")
                )
                if self.fetch_pcm:
                    fetched = self.adapter.fetch_pcm(pseudo.speech.get("pcm_url"))
                    pcm_checks = [
                        _check(
                            "greeting.pcm_fetch",
                            fetched.get("ok") is True,
                            "HTTP 200 non-empty cached pcm",
                            fetched,
                        ),
                        _check(
                            "greeting.pcm_cache_header",
                            fetched.get("x_cache") == "PRELOADED",
                            "X-Cache: PRELOADED",
                            fetched.get("x_cache"),
                        ),
                        _check(
                            "greeting.pcm_content_type",
                            str(fetched.get("content_type") or "").startswith(
                                "audio/pcm"
                            ),
                            "audio/pcm",
                            fetched.get("content_type"),
                        ),
                    ]
                    checks.extend(pcm_checks)
                    failures.extend(
                        _failures_from_checks(pcm_checks, "greeting ")
                    )
            if name == "greeting_compose":
                speech = handle.greeting.get("speech") or {}
                segments = speech.get("segments") or []
                texts = [
                    seg.get("text", "")
                    for seg in segments
                    if isinstance(seg, dict) and seg.get("text")
                ]
                result = self.adapter.compose_speech(
                    texts,
                    language=handle.language,
                    speaker=handle.speaker,
                    timeout=60.0,
                )
                compose_checks = [
                    _check(
                        "greeting.compose_ok",
                        result.get("ok") is True,
                        "HTTP 200 non-empty audio",
                        result,
                    ),
                    _check(
                        "greeting.compose_cache",
                        result.get("x_cache") == "PRELOADED",
                        "PRELOADED",
                        result.get("x_cache"),
                    ),
                    _check(
                        "greeting.compose_content_type",
                        str(result.get("content_type") or "").startswith("audio/pcm"),
                        "audio/pcm",
                        result.get("content_type"),
                    ),
                ]
                checks.extend(compose_checks)
                failures.extend(
                    _failures_from_checks(compose_checks, "greeting ")
                )
        elif name == "repeat_greeting":
            second = self.adapter.start_session(
                language=scenario.initial_language, speaker=scenario.speaker
            )
            try:
                first_key = (handle.greeting.get("speech") or {}).get("cache_key")
                second_key = (second.greeting.get("speech") or {}).get("cache_key")
                first_text = handle.greeting.get("response_text")
                second_text = second.greeting.get("response_text")
                repeat_checks = [
                    _check(
                        "greeting.repeat_new_session_id",
                        second.session_id != handle.session_id,
                        "distinct session id",
                        {"first": handle.session_id, "second": second.session_id},
                    ),
                    _check(
                        "greeting.repeat_deterministic_text",
                        first_text == second_text,
                        first_text,
                        second_text,
                    ),
                    _check(
                        "greeting.repeat_cache_key",
                        bool(first_key) and first_key == second_key,
                        first_key,
                        second_key,
                    ),
                ]
                checks.extend(repeat_checks)
                failures.extend(
                    _failures_from_checks(repeat_checks, "greeting ")
                )
            finally:
                self.adapter.end_session(second.session_id)

    def _run_invalid_cache_check(
        self, checks: List[Dict[str, Any]], failures: List[str]
    ) -> None:
        result = self.adapter.fetch_pcm("/speech/" + "0" * 64 + ".pcm")
        cache_checks = [
            _check(
                "voice.invalid_key_status",
                result.get("status") == 404,
                "404 for missing cache key",
                result,
            ),
            _check(
                "voice.invalid_key_not_audio",
                not result.get("ok"),
                "no audio returned",
                result.get("ok"),
            ),
        ]
        checks.extend(cache_checks)
        failures.extend(_failures_from_checks(cache_checks, "voice "))

    def _run_debug_trace_check(
        self,
        handle: SessionHandle,
        transcript: List[Dict[str, Any]],
        checks: List[Dict[str, Any]],
        failures: List[str],
    ) -> None:
        trace_id = handle.debug_trace_id
        for item in reversed(transcript):
            if item.get("debug_trace_id"):
                trace_id = item["debug_trace_id"]
                break
        try:
            log = self.adapter.get_debug_log(lines=500)
            lines = log.get("lines") or []
            text = "\n".join(str(line) for line in lines)
            found = bool(trace_id) and str(trace_id) in text
            trace_checks = [
                _check(
                    "debug.enabled",
                    log.get("enabled") is True,
                    True,
                    log.get("enabled"),
                ),
                _check(
                    "debug.trace_logged",
                    found,
                    trace_id,
                    "found in last 500 lines" if found else "not found",
                ),
            ]
        except Exception as exc:
            trace_checks = [
                _check(
                    "debug.trace_logged",
                    False,
                    trace_id,
                    f"{type(exc).__name__}: {exc}",
                )
            ]
        checks.extend(trace_checks)
        failures.extend(_failures_from_checks(trace_checks, "debug "))

    def _run_end_session_check(
        self,
        handle: SessionHandle,
        checks: List[Dict[str, Any]],
        failures: List[str],
    ) -> bool:
        ended = self.adapter.end_session(handle.session_id)
        after = self.adapter.say(handle.session_id, "hello")
        end_checks = [
            _check(
                "session.end_ok",
                ended.get("status") == 200 and bool((ended.get("body") or {}).get("ended")),
                "HTTP 200 ended=true",
                ended,
            ),
            _check(
                "session.after_end_404",
                after.http_status == 404,
                "HTTP 404 after session end",
                {"status": after.http_status, "error": after.error},
            ),
        ]
        checks.extend(end_checks)
        failures.extend(_failures_from_checks(end_checks, "session "))
        return True
