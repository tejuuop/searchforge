import asyncio
import json

from src.corpus import DocStore, fill_store, load_seed_corpus, seed_engine_if_empty
from tests.conftest import FakeEngine

DOCS = [{"id": f"d{i}", "title": f"T{i}", "content": "c", "category": "rust", "vector": [1.0] * 384}
        for i in range(300)]


def test_seeds_empty_engine_in_batches_and_snapshots():
    engine = FakeEngine(docs=0)
    result = asyncio.run(seed_engine_if_empty(engine.client(), DOCS))
    assert result["status"] == "seeded" and result["inserted"] == 300
    assert [len(b) for b in engine.batches] == [128, 128, 44]
    assert ("POST", "/snapshot", None) in engine.requests


def test_skips_seeding_when_engine_has_docs():
    engine = FakeEngine(docs=570)
    result = asyncio.run(seed_engine_if_empty(engine.client(), DOCS))
    assert result == {"status": "already_indexed", "engine_docs": 570}
    assert engine.batches == []


def test_load_and_fill_store(tmp_path):
    path = tmp_path / "seed.json"
    path.write_text(json.dumps({"documents": DOCS[:2]}))
    store = DocStore()
    fill_store(store, load_seed_corpus(path))
    assert len(store) == 2 and store.get("d1").title == "T1" and store.count("seed") == 2
