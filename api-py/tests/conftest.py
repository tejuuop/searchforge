"""Shared fakes: no network, no ONNX model download, no Rust engine needed."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
import pytest

from src.config import Settings
from src.corpus import DocStore, StoredDoc
from src.embeddings import EMBED_DIM, l2_normalize
from src.engine_client import EngineClient
from src.llm import LLMClient
from src.main import create_app


class FakeEmbedder:
    """Deterministic hashed bag-of-words embeddings, L2-normalized."""

    dim = EMBED_DIM
    ready = True

    def __init__(self) -> None:
        self.calls: list[str] = []

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(EMBED_DIM, dtype=np.float32)
        for w in text.lower().split() or ["empty"]:
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % EMBED_DIM] += 1.0
        return l2_normalize(v).tolist()

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return self._vec(text)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]


def make_hit(doc_id: str, *, rrf: float = 1 / 61, cosine: float = 0.85, matched: list[str] | None = None,
             title: str | None = None, rank: int = 1) -> dict[str, Any]:
    return {
        "id": doc_id, "title": title or doc_id.replace("-", " ").title(), "category": "databases",
        "tags": [], "year": None, "score": rrf, "bm25_score": 3.0, "bm25_rank": rank,
        "vector_score": cosine, "vector_rank": rank, "rrf_score": rrf,
        "matched_terms": matched or [], "snippet": f"snippet for <mark>{doc_id}</mark>",
    }


def search_response(hits: list[dict[str, Any]], *, query_terms: list[str] | None = None,
                    expanded_terms: list[dict[str, Any]] | None = None, mode: str = "hybrid") -> dict:
    return {
        "query": "q", "mode": mode, "mode_used": mode, "alpha": 0.5, "category": None,
        "total_hits": len(hits), "took_us": 420, "query_terms": query_terms or [],
        "expanded_terms": expanded_terms or [], "facets": {}, "hits": hits,
    }


class FakeEngine:
    """Records requests and answers like engine-rs. `search_fn(payload)` customizes /search."""

    def __init__(self, search_fn: Callable[[dict], dict] | None = None, docs: int = 570):
        self.requests: list[tuple[str, str, Any]] = []
        self.search_fn = search_fn or (lambda p: search_response([make_hit("db-mvcc-overview")]))
        self.docs = docs
        self.batches: list[list[dict]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "docs": self.docs, "uptime_secs": 1})
        if path == "/search":
            if body.get("alpha", 0.5) > 1:
                return httpx.Response(400, json={"error": "alpha must be within [0.0, 1.0]"})
            return httpx.Response(200, json=self.search_fn(body))
        if path == "/autocomplete":
            q = request.url.params["q"]
            return httpx.Response(200, json={"query": q, "prefix": q, "took_us": 9, "suggestions": [
                {"text": "raft", "term": "raft", "doc_freq": 3}]})
        if path == "/stats":
            return httpx.Response(200, json={"doc_count": self.docs, "vector_dims": 384, "max_docs": 1000,
                                             "categories": {"databases": self.docs}})
        if path == "/index/batch":
            self.batches.append(body["documents"])
            self.docs += len(body["documents"])
            return httpx.Response(200, json={"inserted": len(body["documents"]), "updated": 0,
                                             "total_docs": self.docs, "max_docs": 1000, "took_us": 77})
        if path == "/snapshot":
            return httpx.Response(200, json={"path": "data/index.bin", "bytes": 10, "docs": self.docs})
        return httpx.Response(404, json={"error": "not found"})

    def client(self) -> EngineClient:
        return EngineClient("http://engine", transport=httpx.MockTransport(self.handler))


def llm_client(handler: Callable[[httpx.Request], httpx.Response] | None = None,
               api_key: str = "") -> LLMClient:
    transport = httpx.MockTransport(handler) if handler else None
    return LLMClient("https://llm.example/v1/", api_key, "test-model", transport=transport)


def chat_reply(content: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _req: httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def doc_store(*ids_and_text: tuple[str, str]) -> DocStore:
    store = DocStore()
    for doc_id, content in ids_and_text:
        store.add(StoredDoc(id=doc_id, title=doc_id, content=content, category="databases", tags=[],
                            year=None, source="seed"))
    return store


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def make_client(fake_engine: FakeEngine):
    """Build a TestClient around the real app with injected fakes."""
    from fastapi.testclient import TestClient

    clients: list[TestClient] = []

    def factory(**settings_overrides: Any) -> TestClient:
        settings = Settings(**settings_overrides)
        app = create_app(settings, engine=fake_engine.client(), embedder=FakeEmbedder(),
                         llm=llm_client(), docs=DocStore(), seed_on_startup=False)
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.__exit__(None, None, None)
