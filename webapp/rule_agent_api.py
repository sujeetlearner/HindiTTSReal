"""Rule-based hotel conversation UI API.

The browser talks to RuleBasedApproachForResponseGeneration() through these
endpoints, then plays the returned speech metadata from the pre-rendered
MongoDB/GridFS voice cache.
"""

import os
import threading
import time
import uuid

from flask import Blueprint, jsonify, render_template, request

import rule_debug as rd

rule_agent_bp = Blueprint("rule_agent", __name__)

_SESSIONS = {}
_SESSIONS_LOCK = threading.Lock()
_MAX_SESSIONS = 200
_SESSION_TTL_S = 6 * 60 * 60
_LANGUAGES = ("en", "hi", "hinglish")


def _engine():
    import app as engine
    return engine


def _hotel_name():
    return (os.environ.get("HOTEL_NAME") or "the hotel").strip() or "the hotel"


def _normalize_language(value):
    value = (value or "en").strip().lower()
    return value if value in _LANGUAGES else "en"


def _cached_context():
    engine = _engine()
    cache = engine.ps.get_runtime_cache()
    stats = cache.stats()
    speakers = list(getattr(engine, "SPEAKERS", []) or [])
    voice_id = stats.get("configured_voice_id") or engine.ps.default_voice_id(
        speakers[0] if speakers else None)
    speaker = voice_id
    if speaker and speaker.startswith("builtin:"):
        speaker = speaker.split(":", 1)[1]
    if speaker not in speakers:
        speaker = speakers[0] if speakers else None
    return engine, cache, stats, speaker, voice_id


def _prune_locked(now):
    stale = [
        sid for sid, sess in _SESSIONS.items()
        if now - sess.get("updated", now) > _SESSION_TTL_S
    ]
    for sid in stale:
        _SESSIONS.pop(sid, None)
    overflow = len(_SESSIONS) - _MAX_SESSIONS
    if overflow > 0:
        oldest = sorted(
            _SESSIONS.items(), key=lambda item: item[1].get("updated", 0))[:overflow]
        for sid, _ in oldest:
            _SESSIONS.pop(sid, None)


def _get_session(sid):
    if not sid:
        return None
    with _SESSIONS_LOCK:
        now = time.time()
        _prune_locked(now)
        sess = _SESSIONS.get(sid)
        if sess is not None:
            sess["updated"] = now
        return sess


def _state_summary(state):
    state = state or {}
    return {
        "turn_number": state.get("turn_number", 0),
        "current_intent": state.get("current_intent"),
        "pending_intent": state.get("pending_intent"),
        "pending_slots": list(state.get("pending_slots") or []),
        "slots": dict(state.get("slots") or {}),
        "normalized_slots": dict(state.get("normalized_slots") or {}),
        "room_options_offered": bool(state.get("room_options_offered")),
        "language": state.get("language"),
        "tasks": [
            {
                "task_id": task.get("task_id"),
                "intent": task.get("intent"),
                "status": task.get("status"),
                "missing_slots": list(task.get("missing_slots") or []),
            }
            for task in (state.get("tasks") or [])
        ],
    }


def _speech_summary(speech):
    if not isinstance(speech, dict):
        return speech
    return {
        "prebuilt": speech.get("prebuilt"),
        "cache_key": speech.get("cache_key"),
        "pcm_url": speech.get("pcm_url"),
        "language": speech.get("language"),
        "source_language": speech.get("source_language"),
        "voice_id": speech.get("voice_id"),
        "segment_count": (
            len(speech.get("segments") or [])
            if speech.get("segments") is not None else None
        ),
        "segments_prebuilt": speech.get("segments_prebuilt"),
        "compose_url": speech.get("compose_url"),
    }


def _trace_turn_result(stage, result, latency_ms=None):
    state = result.get("updated_state") or {}
    rd.trace_event(
        stage,
        fn="RuleBasedApproachForResponseGeneration",
        intent=result.get("intent"),
        sub_intent=result.get("sub_intent"),
        language=result.get("language"),
        response_text=result.get("response_text"),
        extracted_slots=result.get("extracted_slots") or {},
        missing_slots=list(result.get("missing_slots") or []),
        multi_intent=bool(result.get("multi_intent")),
        plan_status=result.get("plan_status"),
        next_action=result.get("next_action"),
        requires_backend=bool(result.get("requires_backend")),
        requires_human=bool(result.get("requires_human")),
        should_hangup=bool(result.get("should_hangup")),
        updated_state=_state_summary(state),
        speech=_speech_summary(result.get("speech")),
        latency_ms=latency_ms,
    )


def _turn_payload(result):
    state = result.get("updated_state") or {}
    return {
        "response_text": result.get("response_text", ""),
        "intent": result.get("intent"),
        "sub_intent": result.get("sub_intent"),
        "language": result.get("language"),
        "speech": result.get("speech"),
        "missing_slots": list(result.get("missing_slots") or []),
        "extracted_slots": result.get("extracted_slots") or {},
        "normalized_slots": dict(state.get("normalized_slots") or {}),
        "next_action": result.get("next_action"),
        "requires_backend": bool(result.get("requires_backend")),
        "requires_human": bool(result.get("requires_human")),
        "should_hangup": bool(result.get("should_hangup")),
        "turn_number": state.get("turn_number", 0),
        "state": _state_summary(state),
        "debug_trace_id": rd.current_trace_id(),
    }


@rule_agent_bp.route("/hotel-agent")
def hotel_agent_page():
    return render_template("rule_agent.html")


@rule_agent_bp.route("/hotel-agent/config", methods=["GET"])
def hotel_agent_config():
    _, _, stats, speaker, voice_id = _cached_context()
    return jsonify({
        "speaker": speaker,
        "voice_id": voice_id,
        "cached_clips": stats.get("entries", 0),
        "cached_voice_id": stats.get("active_voice_id"),
        "languages": list(_LANGUAGES),
        "hotel_name": _hotel_name(),
        "cache": stats,
        "debug": {
            "enabled": rd.enabled(),
            "log_file": rd.debug_log_path(),
            "log_endpoint": "/hotel-agent/debug/log",
        },
    })


@rule_agent_bp.route("/hotel-agent/debug/log", methods=["GET"])
def hotel_agent_debug_log():
    lines = rd.tail_log(request.args.get("lines", 200))
    return jsonify({
        "enabled": rd.enabled(),
        "log_file": rd.debug_log_path(),
        "lines": lines,
    })


@rule_agent_bp.route("/hotel-agent/session/start", methods=["POST"])
def hotel_agent_start():
    data = request.get_json(silent=True) or {}
    with rd.trace_context(
            "api.session.start",
            fn="hotel_agent_start",
            endpoint="/hotel-agent/session/start",
            raw_request=data) as trace:
        language = _normalize_language(data.get("language"))
        engine, _, _, cached_speaker, _ = _cached_context()
        speakers = list(getattr(engine, "SPEAKERS", []) or [])
        speaker = data.get("speaker") or cached_speaker
        hotel_name = (
            data.get("hotel_name") or _hotel_name()).strip() or "the hotel"
        rd.trace_event(
            "api.session.start.request",
            fn="hotel_agent_start",
            requested_language=data.get("language"),
            normalized_language=language,
            requested_speaker=data.get("speaker"),
            resolved_speaker=speaker,
            speakers=speakers,
            hotel_name=hotel_name,
        )
        if not speaker or speaker not in speakers:
            rd.trace_event(
                "api.session.start.validation_error",
                fn="hotel_agent_start",
                reason="invalid_speaker",
                speaker=speaker,
                speakers=speakers,
            )
            return jsonify({"error": "Choose a valid speaker."}), 400
        t0 = time.perf_counter()
        try:
            rd.trace_event(
                "api.session.start.call_rule_engine",
                fn="hotel_agent_start",
                callee="RuleBasedApproachForResponseGeneration",
                message="hello",
                language=language,
                speaker=speaker,
                conversation_state={"turn_number": 0},
                hotel_context={"hotel_name": hotel_name},
            )
            result = engine.RuleBasedApproachForResponseGeneration(
                "hello",
                conversation_history=[],
                conversation_state={"turn_number": 0},
                hotel_context={"hotel_name": hotel_name},
                language=language,
                speaker=speaker,
            )
        except Exception as exc:
            rd.trace_event(
                "api.session.start.rule_engine_error",
                fn="hotel_agent_start",
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return jsonify({"error": f"Rule engine failed: {exc}"}), 500
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        sid = uuid.uuid4().hex
        now = time.time()
        state = result.get("updated_state") or {}
        history = [
            {"role": "assistant", "text": result.get("response_text", "")},
        ]
        with _SESSIONS_LOCK:
            _prune_locked(now)
            _SESSIONS[sid] = {
                "id": sid,
                "language": language,
                "speaker": speaker,
                "hotel_name": hotel_name,
                "state": state,
                "history": history,
                "turns": 0,
                "created": now,
                "updated": now,
            }
        payload = _turn_payload(result)
        _trace_turn_result(
            "api.session.start.result", result, latency_ms=latency_ms)
        rd.trace_event(
            "api.session.start.response",
            fn="hotel_agent_start",
            session_id=sid,
            intent=payload.get("intent"),
            language=language,
            speaker=speaker,
            state=payload.get("state"),
            speech=_speech_summary(payload.get("speech")),
            debug_trace_id=trace.trace_id,
        )
        return jsonify({
            "session_id": sid,
            "speaker": speaker,
            "language": language,
            "hotel_name": hotel_name,
            "latency_ms": latency_ms,
            "greeting": payload,
            "config": {"fallback_speaker": cached_speaker},
            "debug_trace_id": trace.trace_id,
        })


@rule_agent_bp.route("/hotel-agent/session/<sid>/say", methods=["POST"])
def hotel_agent_say(sid):
    data = request.get_json(silent=True) or {}
    with rd.trace_context(
            "api.session.say",
            fn="hotel_agent_say",
            endpoint="/hotel-agent/session/<sid>/say",
            session_id=sid,
            raw_request=data) as trace:
        rd.trace_event(
            "api.session.say.request",
            fn="hotel_agent_say",
            session_id=sid,
            message=data.get("message"),
            requested_language=data.get("language"),
            requested_speaker=data.get("speaker"),
        )
        sess = _get_session(sid)
        if sess is None:
            rd.trace_event(
                "api.session.say.validation_error",
                fn="hotel_agent_say",
                reason="session_not_found",
                session_id=sid,
            )
            return jsonify({"error": "Conversation session not found."}), 404
        message = str(data.get("message") or "").strip()
        if not message:
            rd.trace_event(
                "api.session.say.validation_error",
                fn="hotel_agent_say",
                reason="empty_message",
                session_id=sid,
            )
            return jsonify({"error": "Message is required."}), 400
        if len(message) > 2000:
            rd.trace_event(
                "api.session.say.validation_error",
                fn="hotel_agent_say",
                reason="message_too_long",
                session_id=sid,
                message_length=len(message),
            )
            return jsonify({"error": "Message is too long."}), 400
        engine, _, _, cached_speaker, _ = _cached_context()
        speakers = list(getattr(engine, "SPEAKERS", []) or [])
        speaker = data.get("speaker") or sess.get("speaker") or cached_speaker
        if not speaker or speaker not in speakers:
            rd.trace_event(
                "api.session.say.validation_error",
                fn="hotel_agent_say",
                reason="invalid_speaker",
                session_id=sid,
                speaker=speaker,
                speakers=speakers,
            )
            return jsonify({"error": "Choose a valid speaker."}), 400
        language = _normalize_language(
            data.get("language") or sess.get("language"))
        with _SESSIONS_LOCK:
            prev_state = dict(sess.get("state") or {})
            history = list(sess.get("history") or [])
            hotel_name = sess.get("hotel_name") or _hotel_name()
            session_turns = sess.get("turns", 0)
        rd.trace_event(
            "api.session.say.session_context",
            fn="hotel_agent_say",
            session_id=sid,
            normalized_message=message,
            requested_language=data.get("language"),
            session_language=sess.get("language"),
            resolved_language=language,
            speaker=speaker,
            hotel_name=hotel_name,
            session_turns=session_turns,
            history_count=len(history),
            history_tail=history[-6:],
            previous_state=_state_summary(prev_state),
        )
        t0 = time.perf_counter()
        try:
            rd.trace_event(
                "api.session.say.call_rule_engine",
                fn="hotel_agent_say",
                callee="RuleBasedApproachForResponseGeneration",
                message=message,
                language=language,
                speaker=speaker,
                conversation_history_count=len(history),
                conversation_state=_state_summary(prev_state),
                hotel_context={"hotel_name": hotel_name},
            )
            result = engine.RuleBasedApproachForResponseGeneration(
                message,
                conversation_history=history,
                conversation_state=prev_state,
                hotel_context={"hotel_name": hotel_name},
                language=language,
                speaker=speaker,
            )
        except Exception as exc:
            rd.trace_event(
                "api.session.say.rule_engine_error",
                fn="hotel_agent_say",
                session_id=sid,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return jsonify({"error": f"Rule engine failed: {exc}"}), 500
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        reply = result.get("response_text", "")
        new_state = result.get("updated_state") or prev_state
        with _SESSIONS_LOCK:
            if sid in _SESSIONS:
                live = _SESSIONS[sid]
                live["state"] = new_state
                live["language"] = language
                live["speaker"] = speaker
                live["turns"] = int(live.get("turns", 0)) + 1
                live["updated"] = time.time()
                live["history"].append({"role": "user", "text": message})
                live["history"].append({"role": "assistant", "text": reply})
                if len(live["history"]) > 40:
                    live["history"] = live["history"][-40:]
                history_after = len(live["history"])
            else:
                history_after = 0
        payload = _turn_payload(result)
        _trace_turn_result(
            "api.session.say.result", result, latency_ms=latency_ms)
        payload.update({
            "session_id": sid,
            "user_text": message,
            "reply_text": reply,
            "latency_ms": latency_ms,
            "speaker": speaker,
            "hotel_name": hotel_name,
            "debug_trace_id": trace.trace_id,
        })
        rd.trace_event(
            "api.session.say.response",
            fn="hotel_agent_say",
            session_id=sid,
            intent=payload.get("intent"),
            sub_intent=payload.get("sub_intent"),
            language=payload.get("language"),
            reply_text=reply,
            state=payload.get("state"),
            speech=_speech_summary(payload.get("speech")),
            history_count_after=history_after,
            latency_ms=latency_ms,
            debug_trace_id=trace.trace_id,
        )
        return jsonify(payload)


@rule_agent_bp.route("/hotel-agent/session/<sid>", methods=["DELETE", "POST"])
def hotel_agent_end(sid):
    with rd.trace_context(
            "api.session.end",
            fn="hotel_agent_end",
            endpoint="/hotel-agent/session/<sid>",
            session_id=sid,
            method=request.method) as trace:
        with _SESSIONS_LOCK:
            existed = _SESSIONS.pop(sid, None) is not None
        rd.trace_event(
            "api.session.end.response",
            fn="hotel_agent_end",
            session_id=sid,
            existed=existed,
            debug_trace_id=trace.trace_id,
        )
        return jsonify({"ended": True, "session_id": sid})
