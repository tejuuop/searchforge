"""Minimal OpenAI-compatible chat client (Gemini, Groq, OpenRouter, vLLM, ...).

Uses raw httpx against `{LLM_BASE_URL}/chat/completions` to avoid an SDK
dependency. Any failure raises `LLMError`; callers fall back to extractive mode.
"""

from __future__ import annotations

from typing import Any

import httpx


class LLMError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, timeout_s: float = 20.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.model = model
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2,
                   max_tokens: int = 700) -> str:
        if not self.enabled:
            raise LLMError("llm_not_configured")
        try:
            resp = await self._client.post(
                self.base_url + "chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "temperature": temperature,
                      "max_tokens": max_tokens},
            )
        except httpx.HTTPError as e:
            raise LLMError(f"llm_transport_error:{type(e).__name__}") from e
        if resp.status_code == 429:
            raise LLMError("llm_rate_limited")
        if resp.status_code >= 400:
            raise LLMError(f"llm_http_{resp.status_code}")
        try:
            body: dict[str, Any] = resp.json()
            content = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError("llm_bad_response") from e
        if not isinstance(content, str) or not content.strip():
            raise LLMError("llm_empty_response")
        return content.strip()
