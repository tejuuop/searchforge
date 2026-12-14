import asyncio

import pytest

from scripts.build_seed_corpus import build_documents
from src.evals import (
    GOLDEN_QUERIES,
    EvalRunner,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from tests.conftest import FakeEmbedder, FakeEngine, make_hit, search_response


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "y", "b"], {"b", "c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"b"}) == 0.0
    # only the FIRST relevant hit counts
    assert reciprocal_rank(["x", "b", "c"], {"b", "c"}) == 0.5


def test_mrr_is_mean_of_reciprocal_ranks():
    runs = [(["a"], {"a"}), (["x", "a"], {"a"}), (["x", "y", "z", "a"], {"a"}), (["x"], {"a"})]
    mrr = sum(reciprocal_rank(r, rel) for r, rel in runs) / len(runs)
    assert mrr == pytest.approx((1 + 0.5 + 0.25 + 0) / 4)


def test_recall_at_5():
    ranked = ["a", "x", "b", "y", "z", "c"]
    assert recall_at_k(ranked, {"a", "b", "c"}, 5) == pytest.approx(2 / 3)  # c is at rank 6
    assert recall_at_k(ranked, {"a", "b", "c"}, 6) == 1.0
    assert recall_at_k(ranked, set(), 5) == 0.0
    assert recall_at_k([], {"a"}, 5) == 0.0


def test_precision_at_5():
    assert precision_at_k(["a", "b", "x", "y", "z"], {"a", "b", "c"}, 5) == pytest.approx(0.4)
    assert precision_at_k(["a"], {"a"}, 5) == pytest.approx(0.2)  # short lists are not rewarded
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)


def test_percentile_matches_numpy_linear():
    import numpy as np

    xs = [12.0, 1.0, 7.0, 3.0, 50.0, 4.0, 9.0]
    for p in (0, 50, 95, 100):
        assert percentile(xs, p) == pytest.approx(float(np.percentile(xs, p)))
    assert percentile([], 95) == 0.0


def test_golden_set_shape_and_ids_exist_in_corpus():
    corpus_ids = {d["id"] for d in build_documents()}
    assert len(GOLDEN_QUERIES) == 20
    assert {q["kind"] for q in GOLDEN_QUERIES} == {"acronym", "typo", "paraphrase"}
    for q in GOLDEN_QUERIES:
        missing = set(q["relevant"]) - corpus_ids
        assert not missing, f"{q['id']} references unknown docs {missing}"


def test_seed_corpus_size_and_categories():
    docs = build_documents()
    assert 500 <= len(docs) <= 600
    assert {d["category"] for d in docs} == {"rust", "python", "distributed-systems", "databases", "ai-ml"}


def test_runner_aggregates_per_mode_and_caches():
    q = {"id": "t1", "kind": "acronym", "query": "MVCC",
         "relevant": ["db-mvcc-overview", "db-mvcc-internals", "db-mvcc-practice"]}

    def search(payload):
        if payload["mode"] == "bm25":
            ids = ["db-mvcc-overview", "db-mvcc-internals", "x", "y", "z", "db-mvcc-practice"]
        elif payload["mode"] == "vector":
            ids = ["x", "db-mvcc-practice"]
        else:
            ids = ["db-mvcc-overview", "db-mvcc-internals", "db-mvcc-practice"]
        return search_response([make_hit(i) for i in ids], mode=payload["mode"])

    engine = FakeEngine(search)
    runner = EvalRunner(engine.client(), FakeEmbedder(), queries=[q])
    report = asyncio.run(runner.run())
    m = report["modes"]
    assert m["bm25"]["mrr"] == 1.0 and m["bm25"]["recall_at_5"] == pytest.approx(0.6667, abs=1e-4)
    assert m["vector"]["mrr"] == 0.5 and m["vector"]["precision_at_5"] == pytest.approx(0.2)
    assert m["hybrid"]["recall_at_5"] == 1.0 and m["hybrid"]["precision_at_5"] == pytest.approx(0.6)
    assert all(m[mode]["p95_latency_ms"] >= 0 for mode in m)
    # bm25 requests carry no vector; vector/hybrid do
    payloads = [r[2] for r in engine.requests if r[1] == "/search"]
    assert [("query_vector" in p) for p in payloads] == [False, True, True]
    again = asyncio.run(runner.run())
    assert again["cached"] is True and len(engine.requests) == len(payloads)
