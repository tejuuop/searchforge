"""Seed corpus loading, the in-process document store, and engine seeding."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine_client import EngineClient, EngineError

log = logging.getLogger(__name__)

FACETS = ("overview", "internals", "practice")
SEED_BATCH_SIZE = 128


def doc_id(prefix: str, slug: str, facet: str) -> str:
    return f"{prefix}-{slug}-{facet}"


@dataclass(slots=True)
class StoredDoc:
    id: str
    title: str
    content: str
    category: str
    tags: list[str]
    year: int | None
    source: str  # "seed" | "user"


class DocStore:
    """Full document text by id.

    The engine returns 32-word snippets; the RAG generator needs whole passages,
    so the API keeps a text-only copy (vectors are dropped after seeding).
    """

    def __init__(self) -> None:
        self._docs: dict[str, StoredDoc] = {}

    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, doc_id_: str) -> bool:
        return doc_id_ in self._docs

    def get(self, doc_id_: str) -> StoredDoc | None:
        return self._docs.get(doc_id_)

    def add(self, doc: StoredDoc) -> None:
        self._docs[doc.id] = doc

    def count(self, source: str) -> int:
        return sum(1 for d in self._docs.values() if d.source == source)


def load_seed_corpus(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    docs = data["documents"] if isinstance(data, dict) else data
    if not isinstance(docs, list):
        raise ValueError(f"{path}: expected a list of documents")
    return docs


def fill_store(store: DocStore, docs: list[dict[str, Any]], source: str = "seed") -> None:
    for d in docs:
        store.add(StoredDoc(id=d["id"], title=d.get("title", ""), content=d.get("content", ""),
                            category=d.get("category", ""), tags=list(d.get("tags", [])),
                            year=d.get("year"), source=source))


async def seed_engine_if_empty(engine: EngineClient, docs: list[dict[str, Any]], *,
                               attempts: int = 60, delay_s: float = 1.0) -> dict[str, Any]:
    """Wait for the engine, then push the seed corpus if its index is empty.

    In the container the engine normally boots from a precomputed snapshot and
    this is a no-op; on a cold start we index once and ask it to snapshot.
    """
    health: dict[str, Any] | None = None
    for i in range(attempts):
        try:
            health = await engine.health()
            break
        except EngineError:
            if i == attempts - 1:
                return {"status": "engine_unreachable"}
            await asyncio.sleep(delay_s)
    assert health is not None
    if health.get("docs", 0) > 0:
        return {"status": "already_indexed", "engine_docs": health["docs"]}
    if not docs:
        return {"status": "no_seed_corpus"}

    inserted = 0
    for start in range(0, len(docs), SEED_BATCH_SIZE):
        batch = docs[start : start + SEED_BATCH_SIZE]
        resp = await engine.index_batch(batch)
        inserted += resp.get("inserted", 0)
    result: dict[str, Any] = {"status": "seeded", "inserted": inserted}
    try:
        snap = await engine.snapshot()
        result["snapshot"] = {"path": snap.get("path"), "bytes": snap.get("bytes")}
    except EngineError as e:
        log.warning("snapshot after seeding failed: %s", e.message)
    return result
