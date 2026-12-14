"""Async HTTP client for the Rust engine (`engine-rs`, port 8081)."""

from __future__ import annotations

from typing import Any

import httpx


class EngineError(Exception):
    """Engine rejected a request (4xx/5xx) or could not be reached (status 503)."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class EngineClient:
    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.base_url, transport=transport,
                                         timeout=httpx.Timeout(timeout, connect=2.0))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            resp = await self._client.request(method, path, **kwargs)
        except httpx.TransportError as e:
            raise EngineError(503, f"search engine unreachable: {type(e).__name__}") from e
        if resp.status_code >= 400:
            try:
                message = resp.json().get("error", resp.text)
            except ValueError:
                message = resp.text or resp.reason_phrase
            raise EngineError(resp.status_code, f"engine: {message}")
        return resp.json()

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/health")

    async def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request("POST", "/search", json=payload)

    async def autocomplete(self, q: str, limit: int = 8) -> dict[str, Any]:
        return await self._request("GET", "/autocomplete", params={"q": q, "limit": limit})

    async def stats(self) -> dict[str, Any]:
        return await self._request("GET", "/stats")

    async def index_batch(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        return await self._request("POST", "/index/batch", json={"documents": documents}, timeout=120.0)

    async def snapshot(self) -> dict[str, Any]:
        return await self._request("POST", "/snapshot", timeout=60.0)
