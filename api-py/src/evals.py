"""Quantitative retrieval evaluation: BM25 vs vector vs hybrid (RRF).

20 golden queries in three slices (exact acronyms, typos, semantic paraphrases)
are run against the live engine in each mode. Relevance is graded at the
concept level: every concept has 3 facet docs (overview/internals/practice), so
a perfect Recall@5 means all facets were found, and Precision@5 tops out at
|relevant| / 5 (0.6 for a single 3-doc concept).
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from .corpus import FACETS, doc_id
from .embeddings import Embedder
from .engine_client import EngineClient

MODES = ("bm25", "vector", "hybrid")
EVAL_K = 5
RETRIEVE_K = 10  # MRR looks a bit deeper than the @5 cut-off


def concept(prefix: str, slug: str) -> list[str]:
    return [doc_id(prefix, slug, f) for f in FACETS]


GOLDEN_QUERIES: list[dict[str, Any]] = [
    # --- exact acronyms: lexical signal should dominate -------------------------
    {"id": "q01", "kind": "acronym", "query": "MVCC", "relevant": concept("db", "mvcc")},
    {"id": "q02", "kind": "acronym", "query": "RRF", "relevant": concept("ml", "hybrid-rrf")},
    {"id": "q03", "kind": "acronym", "query": "WAL", "relevant": concept("db", "wal")},
    {"id": "q04", "kind": "acronym", "query": "HNSW", "relevant": concept("ml", "hnsw")},
    {"id": "q05", "kind": "acronym", "query": "CRDTs", "relevant": concept("ds", "crdts")},
    {"id": "q06", "kind": "acronym", "query": "GIL", "relevant": concept("py", "gil")},
    # --- typos: exercise trie + Levenshtein expansion ---------------------------
    {"id": "q07", "kind": "typo", "query": "raft leadr electon",
     "relevant": concept("ds", "raft") + concept("ds", "leader-election-leases")},
    {"id": "q08", "kind": "typo", "query": "tokio work stealng schedular",
     "relevant": concept("rust", "tokio-scheduler")},
    {"id": "q09", "kind": "typo", "query": "log structred merge tre compaction",
     "relevant": concept("db", "lsm-tree") + concept("db", "compaction-strategies")},
    {"id": "q10", "kind": "typo", "query": "reciprocal rank fusoin",
     "relevant": concept("ml", "hybrid-rrf")},
    {"id": "q11", "kind": "typo", "query": "borow checker lifetims",
     "relevant": concept("rust", "borrowing") + concept("rust", "lifetimes")},
    {"id": "q12", "kind": "typo", "query": "consistant hashing virtual nodes",
     "relevant": concept("ds", "consistent-hashing")},
    # --- semantic paraphrases: little lexical overlap with the answer ------------
    {"id": "q13", "kind": "paraphrase",
     "query": "how can readers see a consistent view of rows without blocking concurrent writers",
     "relevant": concept("db", "mvcc") + concept("db", "snapshot-isolation")},
    {"id": "q14", "kind": "paraphrase",
     "query": "how do servers agree on the order of updates when some machines crash",
     "relevant": concept("ds", "raft") + concept("ds", "paxos")},
    {"id": "q15", "kind": "paraphrase",
     "query": "why does keyword matching beat neural embeddings for rare product codes",
     "relevant": concept("ml", "bm25-vs-dense") + concept("ml", "bm25")},
    {"id": "q16", "kind": "paraphrase",
     "query": "stop a failing downstream dependency from taking down every caller",
     "relevant": concept("ds", "circuit-breaker")},
    {"id": "q17", "kind": "paraphrase",
     "query": "python threads cannot use multiple cores for cpu heavy work",
     "relevant": concept("py", "gil") + concept("py", "concurrency-models")},
    {"id": "q18", "kind": "paraphrase",
     "query": "storage engine that turns random writes into sequential disk appends",
     "relevant": concept("db", "lsm-tree")},
    {"id": "q19", "kind": "paraphrase",
     "query": "build an LLM workflow with loops and conditional branching between steps",
     "relevant": concept("ml", "langgraph") + concept("ml", "corrective-rag")},
    {"id": "q20", "kind": "paraphrase",
     "query": "make retried payment requests safe so a customer is not charged twice",
     "relevant": concept("ds", "idempotency")},
]


# ----------------------------------------------------------------------------
# Metric math (pure functions, unit-tested)
# ----------------------------------------------------------------------------

def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant result (1-based), or 0 if none is retrieved."""
    rel = set(relevant)
    for i, doc in enumerate(ranked, start=1):
        if doc in rel:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / len(rel)


def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(relevant) & set(ranked[:k])) / k


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (len(xs) - 1) * p / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "mrr": round(mean([r["rr"] for r in rows]), 4),
        "recall_at_5": round(mean([r["recall"] for r in rows]), 4),
        "precision_at_5": round(mean([r["precision"] for r in rows]), 4),
        "p50_latency_ms": round(percentile([r["latency_ms"] for r in rows], 50), 2),
        "p95_latency_ms": round(percentile([r["latency_ms"] for r in rows], 95), 2),
        "p95_engine_us": round(percentile([r["engine_us"] for r in rows], 95), 1),
    }


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------

class EvalRunner:
    """Runs the golden set once and caches the report in memory."""

    def __init__(self, engine: EngineClient, embedder: Embedder,
                 queries: list[dict[str, Any]] | None = None):
        self.engine = engine
        self.embedder = embedder
        self.queries = queries or GOLDEN_QUERIES
        self._cache: dict[str, Any] | None = None
        self._lock = asyncio.Lock()

    @property
    def cached(self) -> dict[str, Any] | None:
        return self._cache

    async def run(self, refresh: bool = False) -> dict[str, Any]:
        async with self._lock:
            if self._cache is not None and not refresh:
                return {**self._cache, "cached": True}
            report = await self._evaluate()
            self._cache = report
            return {**report, "cached": False}

    async def _evaluate(self) -> dict[str, Any]:
        started = time.perf_counter()
        rows: dict[str, list[dict[str, Any]]] = {m: [] for m in MODES}
        per_query = []
        for q in self.queries:
            t = time.perf_counter()
            vector = await asyncio.to_thread(self.embedder.embed_query, q["query"])
            embed_ms = (time.perf_counter() - t) * 1e3
            entry: dict[str, Any] = {"id": q["id"], "kind": q["kind"], "query": q["query"],
                                     "relevant": q["relevant"], "modes": {}}
            for mode in MODES:
                payload: dict[str, Any] = {"query": q["query"], "mode": mode, "top_k": RETRIEVE_K}
                if mode != "bm25":
                    payload["query_vector"] = vector
                t = time.perf_counter()
                resp = await self.engine.search(payload)
                # End-to-end latency as a user sees it: query embedding (for modes
                # that need it) + HTTP round trip + engine work.
                latency_ms = (time.perf_counter() - t) * 1e3 + (embed_ms if mode != "bm25" else 0.0)
                ranked = [h["id"] for h in resp.get("hits", [])]
                row = {
                    "kind": q["kind"],
                    "rr": reciprocal_rank(ranked, q["relevant"]),
                    "recall": recall_at_k(ranked, q["relevant"], EVAL_K),
                    "precision": precision_at_k(ranked, q["relevant"], EVAL_K),
                    "latency_ms": latency_ms,
                    "engine_us": float(resp.get("took_us", 0)),
                }
                rows[mode].append(row)
                entry["modes"][mode] = {
                    "rr": round(row["rr"], 4), "recall_at_5": round(row["recall"], 4),
                    "precision_at_5": round(row["precision"], 4), "latency_ms": round(latency_ms, 2),
                    "top5": ranked[:EVAL_K],
                }
            per_query.append(entry)

        kinds = sorted({q["kind"] for q in self.queries})
        return {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "num_queries": len(self.queries),
            "k": EVAL_K,
            "modes": {m: aggregate(rows[m]) for m in MODES},
            "by_kind": {
                kind: {m: aggregate([r for r in rows[m] if r["kind"] == kind]) for m in MODES}
                for kind in kinds
            },
            "per_query": per_query,
            "duration_ms": round((time.perf_counter() - started) * 1e3, 1),
        }
