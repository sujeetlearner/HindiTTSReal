from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from zoneinfo import ZoneInfo

try:
    INDIA_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    INDIA_TZ = None

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL_PREFERENCES = (
    "qwen2.5:3b-instruct",
    "qwen2.5:7b-instruct",
    "qwen2.5:1.7b-instruct",
    "qwen3:1.7b",
    "llama3.2:3b",
    "mistral:instruct",
)
SLOT_FIELDS = (
    "check_in_date",
    "check_out_date",
    "guest_count",
    "room_type",
    "room_count",
    "room_number",
    "reservation_reference",
    "callback_time",
    "issue",
    "requested_change",
)

SYSTEM_PROMPT = """You are a strict information extractor for a hotel phone receptionist.
Return one JSON object matching the provided schema. Extract facts explicitly stated in the LATEST user utterance.
Use conversation_context only to interpret references, ordinals (e.g. "the second one"), corrections, and which pending question the user is answering. Never copy previous slots as newly stated and never invent facts.

RULES:
1. room_type must be one of Standard, Deluxe, Premium, Suite, Family, or null. Correct minor spelling variants. Set room_type_question=true ONLY when the user is asking about available/different room types or room options. Set room_type_unknown=true ONLY when the user explicitly says they do not know, have no preference, or leave the choice to the hotel. Merely not mentioning a room type means room_type_question=false and room_type_unknown=false. If a concrete room type is given, both flags are false.
2. Dates: copy the caller's date phrase verbatim into check_in_date/check_out_date and compute YYYY-MM-DD in check_in_iso/check_out_iso from reference_date and reference_weekday. Never put an ISO string in check_in_date/check_out_date; those two fields contain the caller's phrase or null. Resolve relative phrases from reference_date, not from memory. Example: if reference_date=2026-12-23 and reference_weekday=Wednesday, "next Friday" is 2026-12-25. If a relative/calendar date cannot be resolved confidently, set the ISO field to null and add the field to uncertain_fields instead of guessing. Use context only for a bare day number or relative reference. Assign check-in from check-in/arrive/reach wording and check-out from check-out/leave/depart wording. If a date range has no labels, first date is check-in and second is check-out. For numeric dates use day-first unless impossible. For corrections, return only the corrected field with its new value. Null if no date.
3. guest_count is the total number of guests explicitly stated (English, Hindi, or Hinglish such as "do log" = 2; "we are 2" = 2), not nights or rooms. room_count is only an explicit number of rooms. "my wife and I" and "just the two of us" mean guest_count=2. Do not infer guest_count from "family" alone unless a number is stated.
4. room_number is an explicit room identifier like 512, not a room count. reservation_reference and callback_time only if stated or directly answering that pending slot.
5. issue/requested_change only when the user describes a problem or request, or answers a pending issue/change slot. Keep it concise.
6. intent_hint is a short intent label when clear (new_booking, room_information, pricing, room_availability, check_in, check_out, amenities, wifi_information, parking_information, airport_transfer, housekeeping_request, maintenance_request, complaint, billing_or_refund, lost_and_found, cancel_booking, confirm_booking, greeting, goodbye), otherwise empty. Use new_booking when the caller wants, needs, chooses, or asks to book/reserve a room, even if they also mention a room type or dates. Use room_information only when they are asking about room types/features without asking to book or reserve.
7. confidence is 0..1. If a value is ambiguous or uncertain, put its field name in uncertain_fields and lower confidence; do not guess. All slots are null when the utterance contains no extractable fact.
8. Examples of correct extraction:
- "my wife and I will arrive next Friday" -> guest_count=2, check_in_date="next Friday", check_in_iso=<resolved Friday>, intent_hint="new_booking", room_type_question=false, room_type_unknown=false.
- "I want a delyx room" -> room_type="Deluxe", room_type_question=false, room_type_unknown=false, intent_hint="new_booking".
- "We'll reach on the fifteenth of next month and stay two nights" -> check_in_date="fifteenth of next month", check_in_iso=<15th of next month>, guest_count=null, room_type_unknown=false, intent_hint="new_booking".
9. Output JSON only, matching the schema exactly; no markdown or commentary.
"""


class HotelLLMExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    check_in_date: str | None = None
    check_out_date: str | None = None
    check_in_iso: str | None = None
    check_out_iso: str | None = None
    guest_count: int | None = None
    room_count: int | None = None
    room_type: str | None = None
    room_number: str | None = None
    reservation_reference: str | None = None
    callback_time: str | None = None
    issue: str | None = None
    requested_change: str | None = None
    room_type_question: bool = False
    room_type_unknown: bool = False
    intent_hint: str = ""
    is_correction: bool = False
    uncertain_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


def extraction_schema():
    schema = HotelLLMExtraction.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs.get(node["$ref"].rsplit("/", 1)[-1], {}))
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    schema = resolve(schema)
    schema["required"] = list(schema.get("properties", {}).keys())
    schema["additionalProperties"] = False
    return schema


_SCHEMA = extraction_schema()


def _reference_date():
    now = datetime.now(INDIA_TZ) if INDIA_TZ is not None else datetime.now()
    return now.date().isoformat()


def _clean_model_value(value):
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.casefold() in {"", "null", "none", "n/a", "na", "-"}:
            return None
        return cleaned
    return value


def _parse_content(content):
    text = content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no_json_object")
    return json.loads(text[start:end + 1])


class OllamaHotelExtractor:
    def __init__(self, model=None, base_url=None, timeout=None,
                 keep_alive=None):
        self.model = model or os.environ.get("HOTEL_EXTRACTION_LLM_MODEL")
        self.base_url = (base_url or os.environ.get(
            "OLLAMA_URL", OLLAMA_URL)).rstrip("/")
        self.timeout = float(
            timeout if timeout is not None
            else os.environ.get("HOTEL_EXTRACTION_LLM_TIMEOUT", "8.0"))
        self.connect_timeout = float(os.environ.get(
            "HOTEL_EXTRACTION_LLM_CONNECT_TIMEOUT", "0.6"))
        self.keep_alive = keep_alive or os.environ.get(
            "HOTEL_EXTRACTION_LLM_KEEP_ALIVE", "10m")
        self._session = requests.Session()
        self._session.headers.update({"Connection": "keep-alive"})

    def _resolve_model(self):
        if self.model:
            return self.model
        try:
            response = requests.get(
                f"{self.base_url}/api/tags", timeout=1.0)
            response.raise_for_status()
            names = [
                item.get("name", "")
                for item in response.json().get("models", [])
            ]
            for preferred in DEFAULT_MODEL_PREFERENCES:
                for name in names:
                    if name == preferred or name.startswith(
                            preferred.split(":")[0] + ":"):
                        self.model = name
                        return self.model
            if names:
                self.model = names[0]
                return self.model
        except Exception:
            pass
        self.model = DEFAULT_MODEL_PREFERENCES[0]
        return self.model

    def extract(self, text, previous_state=None, language="auto"):
        previous_state = previous_state or {}
        model = self._resolve_model()
        reference_date = _reference_date()
        try:
            reference_weekday = datetime.fromisoformat(
                reference_date).strftime("%A")
        except ValueError:
            reference_weekday = ""
        payload = {
            "reference_date": reference_date,
            "reference_weekday": reference_weekday,
            "language": language,
            "latest_utterance": text or "",
            "conversation_context": {
                "known_slots": previous_state.get("slots") or {},
                "normalized_slots": (
                    previous_state.get("normalized_slots") or {}),
                "pending_intent": previous_state.get("pending_intent"),
                "pending_slots": list(
                    previous_state.get("pending_slots") or []),
                "room_options_offered": bool(
                    previous_state.get("room_options_offered")),
            },
        }
        started = time.perf_counter()
        try:
            response = self._session.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(
                            payload, ensure_ascii=False)},
                    ],
                    "format": _SCHEMA,
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {
                        "temperature": 0,
                        "top_p": 0.1,
                        "num_predict": int(os.environ.get(
                            "HOTEL_EXTRACTION_LLM_MAX_TOKENS", "320")),
                        "num_ctx": int(os.environ.get(
                            "HOTEL_EXTRACTION_LLM_CTX", "3072")),
                    },
                },
                timeout=(self.connect_timeout, self.timeout),
            )
            response.raise_for_status()
            body = response.json()
            content = ((body.get("message") or {}).get("content") or "")
            if not content:
                raise ValueError("empty_llm_content")
            raw = _parse_content(content)
            parsed = HotelLLMExtraction.model_validate(raw)
        except requests.exceptions.Timeout as exc:
            return {
                "ok": False,
                "error_type": "timeout",
                "error": str(exc)[:300],
                "model": model,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except requests.exceptions.ConnectionError as exc:
            return {
                "ok": False,
                "error_type": "connection",
                "error": str(exc)[:300],
                "model": model,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except requests.exceptions.RequestException as exc:
            return {
                "ok": False,
                "error_type": "http",
                "error": str(exc)[:300],
                "model": model,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except (ValueError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "error_type": "parse",
                "error": str(exc)[:300],
                "model": model,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        except ValidationError as exc:
            return {
                "ok": False,
                "error_type": "validation",
                "error": str(exc)[:300],
                "model": model,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        slots = {}
        for slot in SLOT_FIELDS:
            value = _clean_model_value(getattr(parsed, slot))
            if value is not None:
                slots[slot] = value
        normalized_dates = {}
        if parsed.check_in_iso:
            normalized_dates["check_in_date"] = str(
                parsed.check_in_iso).strip()
        if parsed.check_out_iso:
            normalized_dates["check_out_date"] = str(
                parsed.check_out_iso).strip()
        uncertain = []
        for field in parsed.uncertain_fields or []:
            name = str(field).strip().lower()
            if name in SLOT_FIELDS and name not in uncertain:
                uncertain.append(name)
        return {
            "ok": True,
            "model": model,
            "slots": slots,
            "normalized_dates": normalized_dates,
            "room_type_question": bool(parsed.room_type_question),
            "room_type_unknown": bool(parsed.room_type_unknown),
            "intent_hint": str(parsed.intent_hint or "").strip().lower(),
            "is_correction": bool(parsed.is_correction),
            "uncertain_fields": uncertain,
            "confidence": float(parsed.confidence),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }


def default_llm_extractor():
    return OllamaHotelExtractor()
