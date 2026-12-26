"""Optional OpenAI-compatible LLM client with deterministic fallbacks.

The QA framework runs completely offline when no credentials are configured;
agents use deterministic heuristics as their primary path and only use an LLM
for optional advisory enrichment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    error: Optional[str] = None
    provider: str = "none"
    model: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "text": self.text,
            "error": self.error,
            "provider": self.provider,
            "model": self.model,
        }


class LLMClient:
    """Small, safe wrapper for DeepSeek/OpenAI-compatible chat completions."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 45.0,
    ) -> None:
        deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            self.api_key = api_key
            self.provider = "custom"
            default_base = "https://api.deepseek.com"
            default_model = "deepseek-chat"
        elif deepseek_key:
            self.api_key = deepseek_key
            self.provider = "deepseek"
            default_base = "https://api.deepseek.com"
            default_model = "deepseek-chat"
        elif openai_key:
            self.api_key = openai_key
            self.provider = "openai"
            default_base = "https://api.openai.com/v1"
            default_model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        else:
            self.api_key = ""
            self.provider = "none"
            default_base = ""
            default_model = ""
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or default_base).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or default_model
        self.timeout = timeout
        self.http = requests.Session()

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int = 900,
    ) -> LLMResult:
        if not self.available:
            return LLMResult(
                ok=False,
                error="no LLM credentials configured; deterministic fallback active",
                provider=self.provider,
                model=self.model,
            )
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = self.http.post(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            data = resp.json()
            if resp.status_code >= 400:
                err = data.get("error") if isinstance(data, dict) else data
                return LLMResult(
                    ok=False,
                    error=f"HTTP {resp.status_code}: {err}",
                    provider=self.provider,
                    model=self.model,
                )
            choices = data.get("choices") or []
            text = ""
            if choices:
                text = (choices[0].get("message") or {}).get("content") or ""
            return LLMResult(
                ok=True,
                text=text,
                provider=self.provider,
                model=self.model,
            )
        except Exception as exc:
            return LLMResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                provider=self.provider,
                model=self.model,
            )

    def complete_json(
        self, system_prompt: str, user_prompt: str, **kwargs: Any
    ) -> Dict[str, Any]:
        result = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            json_mode=True,
            **kwargs,
        )
        if not result.ok:
            return {"ok": False, "data": None, "error": result.error, "meta": result.as_dict()}
        try:
            parsed = json.loads(result.text)
        except Exception as exc:
            return {
                "ok": False,
                "data": None,
                "error": f"invalid JSON from LLM: {exc}",
                "meta": result.as_dict(),
            }
        return {"ok": True, "data": parsed, "error": None, "meta": result.as_dict()}

    def close(self) -> None:
        try:
            self.http.close()
        except Exception:
            pass
