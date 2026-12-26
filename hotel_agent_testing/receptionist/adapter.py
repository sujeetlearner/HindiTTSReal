"""HTTP adapter for the real Flask hotel receptionist."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests


DEFAULT_BASE_URL = os.environ.get("HOTEL_AGENT_URL", "http://127.0.0.1:5002")


class ReceptionistUnavailable(RuntimeError):
    pass


@dataclass
class Turn:
    input_text: str
    language: str
    response_text: str
    intent: Optional[str]
    sub_intent: Optional[str]
    extracted_slots: Dict[str, Any]
    missing_slots: List[str]
    normalized_slots: Dict[str, Any]
    state: Dict[str, Any]
    speech: Dict[str, Any]
    http_status: int
    latency_ms: float
    debug_trace_id: Optional[str]
    next_action: Optional[str] = None
    requires_backend: bool = False
    requires_human: bool = False
    should_hangup: bool = False
    error: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionHandle:
    session_id: str
    language: str
    speaker: str
    greeting: Dict[str, Any]
    started_at: float = field(default_factory=time.time)
    debug_trace_id: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "language": self.language,
            "speaker": self.speaker,
            "greeting": self.greeting,
            "debug_trace_id": self.debug_trace_id,
        }


class HotelAgentAdapter:
    """Thin wrapper over the live `/hotel-agent/*` HTTP endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 45.0,
        start_timeout: float = 90.0,
        requests_session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.start_timeout = start_timeout
        self.http = requests_session or requests.Session()
        self.http.headers.update({"Accept": "application/json"})

    def close(self) -> None:
        try:
            self.http.close()
        except Exception:
            pass

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def health(self) -> Dict[str, Any]:
        try:
            resp = self.http.get(self._url("/health"), timeout=5)
            return {
                "ok": resp.status_code == 200,
                "status": resp.status_code,
                "body": _safe_json(resp),
            }
        except requests.RequestException as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def ensure_available(self) -> None:
        probe = self.health()
        if not probe.get("ok"):
            raise ReceptionistUnavailable(
                f"Hotel receptionist is not reachable at {self.base_url}: {probe}"
            )

    def get_config(self) -> Dict[str, Any]:
        resp = self.http.get(self._url("/hotel-agent/config"), timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_cache_stats(self) -> Dict[str, Any]:
        resp = self.http.get(self._url("/cache/prerendered/stats"), timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_debug_log(self, lines: int = 100) -> Dict[str, Any]:
        resp = self.http.get(
            self._url("/hotel-agent/debug/log"), params={"lines": lines}, timeout=10
        )
        resp.raise_for_status()
        return resp.json()

    def start_session(
        self,
        language: str = "en",
        speaker: Optional[str] = None,
        hotel_name: Optional[str] = None,
    ) -> SessionHandle:
        payload: Dict[str, Any] = {"language": language}
        if speaker:
            payload["speaker"] = speaker
        if hotel_name:
            payload["hotel_name"] = hotel_name
        try:
            resp = self.http.post(
                self._url("/hotel-agent/session/start"),
                json=payload,
                timeout=self.start_timeout,
            )
        except requests.RequestException as exc:
            raise ReceptionistUnavailable(
                f"session/start failed: {type(exc).__name__}: {exc}"
            ) from exc
        data = _safe_json(resp)
        if resp.status_code >= 400 or not data.get("session_id"):
            raise RuntimeError(
                f"session/start failed ({resp.status_code}): {data}"
            )
        return SessionHandle(
            session_id=data["session_id"],
            language=data.get("language", language),
            speaker=data.get("speaker", speaker or ""),
            greeting=data.get("greeting") or {},
            debug_trace_id=data.get("debug_trace_id"),
        )

    def end_session(self, session_id: str) -> Dict[str, Any]:
        try:
            resp = self.http.delete(
                self._url(f"/hotel-agent/session/{session_id}"), timeout=10
            )
            return {"status": resp.status_code, "body": _safe_json(resp)}
        except requests.RequestException as exc:
            return {"status": 0, "error": f"{type(exc).__name__}: {exc}"}

    def say(
        self,
        session_id: str,
        message: str,
        language: Optional[str] = None,
        speaker: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Turn:
        payload: Dict[str, Any] = {"message": message}
        if language:
            payload["language"] = language
        if speaker:
            payload["speaker"] = speaker
        t0 = time.perf_counter()
        try:
            resp = self.http.post(
                self._url(f"/hotel-agent/session/{session_id}/say"),
                json=payload,
                timeout=timeout or self.timeout,
            )
        except requests.RequestException as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return Turn(
                input_text=message,
                language=language or "",
                response_text="",
                intent=None,
                sub_intent=None,
                extracted_slots={},
                missing_slots=[],
                normalized_slots={},
                state={},
                speech={},
                http_status=0,
                latency_ms=elapsed,
                debug_trace_id=None,
                error=f"{type(exc).__name__}: {exc}",
            )
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        data = _safe_json(resp)
        state = data.get("state") or {}
        if resp.status_code >= 400:
            return Turn(
                input_text=message,
                language=language or "",
                response_text="",
                intent=None,
                sub_intent=None,
                extracted_slots={},
                missing_slots=[],
                normalized_slots={},
                state=state,
                speech={},
                http_status=resp.status_code,
                latency_ms=elapsed,
                debug_trace_id=None,
                error=str(data.get("error") or f"HTTP {resp.status_code}"),
                raw=data,
            )
        return Turn(
            input_text=message,
            language=data.get("language") or language or "",
            response_text=data.get("response_text") or data.get("reply_text") or "",
            intent=data.get("intent"),
            sub_intent=data.get("sub_intent"),
            extracted_slots=data.get("extracted_slots") or {},
            missing_slots=list(data.get("missing_slots") or []),
            normalized_slots=data.get("normalized_slots") or {},
            state=state,
            speech=data.get("speech") or {},
            http_status=resp.status_code,
            latency_ms=elapsed,
            debug_trace_id=data.get("debug_trace_id"),
            next_action=data.get("next_action"),
            requires_backend=bool(data.get("requires_backend")),
            requires_human=bool(data.get("requires_human")),
            should_hangup=bool(data.get("should_hangup")),
            raw=data,
        )

    def process(
        self,
        user_input: str,
        session_id: str,
        language: Optional[str] = None,
        speaker: Optional[str] = None,
    ) -> Turn:
        """Canonical bot entry point: send one customer utterance to a session."""
        return self.say(session_id, user_input, language=language, speaker=speaker)

    def fetch_pcm(self, pcm_url: str) -> Dict[str, Any]:
        if not pcm_url:
            return {"ok": False, "error": "missing pcm_url"}
        url = pcm_url if pcm_url.startswith("http") else self._url(pcm_url)
        try:
            resp = self.http.get(url, timeout=20)
            return {
                "ok": resp.status_code == 200 and len(resp.content) > 0,
                "status": resp.status_code,
                "bytes": len(resp.content),
                "x_cache": resp.headers.get("X-Cache"),
                "content_type": resp.headers.get("Content-Type"),
            }
        except requests.RequestException as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def compose_speech(
        self,
        segments: List[str],
        language: str = "en",
        speaker: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"segments": list(segments), "language": language}
        if speaker:
            payload["speaker"] = speaker
        try:
            resp = self.http.post(
                self._url("/speech/compose"),
                json=payload,
                timeout=timeout or max(self.timeout, 120.0),
            )
            return {
                "ok": resp.status_code == 200 and len(resp.content) > 0,
                "status": resp.status_code,
                "bytes": len(resp.content),
                "x_cache": resp.headers.get("X-Cache"),
                "content_type": resp.headers.get("Content-Type"),
                "body": _safe_json(resp) if resp.status_code >= 400 else None,
            }
        except requests.RequestException as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


class ConversationSession:
    """Convenience wrapper that keeps one live session open."""

    def __init__(
        self,
        adapter: HotelAgentAdapter,
        language: str = "en",
        speaker: Optional[str] = None,
    ) -> None:
        self.adapter = adapter
        self.handle = adapter.start_session(language=language, speaker=speaker)
        self.session_id = self.handle.session_id
        self.greeting = self.handle.greeting
        self.turns: List[Turn] = []

    def send(
        self, text: str, language: Optional[str] = None, speaker: Optional[str] = None
    ) -> Turn:
        turn = self.adapter.say(
            self.session_id, text, language=language, speaker=speaker
        )
        self.turns.append(turn)
        return turn

    def close(self) -> Dict[str, Any]:
        return self.adapter.end_session(self.session_id)


def _safe_json(resp: requests.Response) -> Dict[str, Any]:
    try:
        data = resp.json()
        return data if isinstance(data, dict) else {"data": data}
    except Exception:
        return {"text": (resp.text or "")[:2000]}
