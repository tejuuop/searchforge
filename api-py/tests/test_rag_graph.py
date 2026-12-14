"""LangGraph routing (sufficient vs rewrite, bounded retry) and fallback citations."""

import asyncio
import json
import re

import httpx

from src.rag_graph import (
    RagDeps,
    build_rag_graph,
    deterministic_rewrite,
    extractive_answer,
    grade_signals,
    keyword_coverage,
    run_rag,
)
from tests.conftest import (
    FakeEmbedder,
    FakeEngine,
    chat_reply,
    doc_store,
    llm_client,
    make_hit,
    search_response,
)

DOCS = doc_store(
    ("db-mvcc-overview", "Multi-version concurrency control keeps multiple versions of each row so readers "
                         "see a consistent snapshot. PostgreSQL uses MVCC."),
    ("db-wal-overview", "Write-ahead logging records changes before data pages. It enables recovery."),
)
STRONG = [make_hit("db-mvcc-overview", matched=["mvcc", "snapshot"], cosine=0.86),
          make_hit("db-wal-overview", matched=["snapshot"], cosine=0.7, rrf=0.012, rank=2)]
WEAK = [make_hit("rust-ffi-practice", matched=[], cosine=0.52, rrf=0.008, rank=7)]


def run(engine: FakeEngine, question: str, llm=None) -> dict:
    deps = RagDeps(engine.client(), FakeEmbedder(), llm or llm_client(), DOCS)
    return asyncio.run(run_rag(build_rag_graph(deps), question))


def nodes(result):
    return [t["node"] for t in result["trace"]]


def test_strong_retrieval_goes_straight_to_generation():
    engine = FakeEngine(lambda p: search_response(STRONG, query_terms=["mvcc", "snapshot"]))
    result = run(engine, "mvcc snapshot")
    assert nodes(result) == ["retrieve", "grade_relevance", "generate_cited_answer"]
    assert result["rewritten_query"] is None
    grade = result["trace"][1]["detail"]
    assert grade["decision"] == "sufficient" and grade["confidence"] >= grade["threshold"]
    # retrieve used hybrid mode, top_k=5, with a query vector
    payload = engine.requests[-1][2]
    assert payload["mode"] == "hybrid" and payload["top_k"] == 5 and len(payload["query_vector"]) == 384


def test_weak_retrieval_triggers_one_rewrite_then_answers():
    def search(payload):
        if payload["query"] == "how does mvcc wrk":
            return search_response(WEAK, query_terms=["mvcc", "wrk"], expanded_terms=[
                {"query_term": "wrk", "expansions": [{"term": "work", "distance": 1}]}])
        return search_response(STRONG, query_terms=["mvcc", "snapshot"])

    engine = FakeEngine(search)
    result = run(engine, "how does mvcc wrk")
    assert nodes(result) == ["retrieve", "grade_relevance", "rewrite_query",
                             "retrieve", "grade_relevance", "generate_cited_answer"]
    assert result["trace"][1]["detail"]["decision"] == "rewrite"
    rewrite = result["trace"][2]["detail"]
    assert rewrite["strategy"] == "synonym_expansion"
    assert "multi-version concurrency control" in result["rewritten_query"]
    # second retrieval used the rewritten query
    assert engine.requests[-1][2]["query"] == result["rewritten_query"]
    assert result["mode"] == "extractive"
    assert "[1]" in result["answer"]


def test_rewrite_loop_is_bounded_to_one_retry():
    engine = FakeEngine(lambda p: search_response(WEAK, query_terms=["pizza"]))
    result = run(engine, "best pizza in naples")
    assert nodes(result).count("retrieve") == 2
    assert nodes(result).count("rewrite_query") == 1
    final_grade = result["trace"][4]["detail"]
    assert final_grade["decision"] == "sufficient" and "exhausted" in final_grade["reason"]
    # Off-topic context is declined instead of being stretched into an answer.
    assert result["mode"] == "no_context"
    assert not any(c["cited"] for c in result["citations"])


def test_extractive_fallback_citations_when_llm_unconfigured():
    engine = FakeEngine(lambda p: search_response(STRONG, query_terms=["mvcc", "snapshot"]))
    result = run(engine, "what is mvcc snapshot")
    assert result["mode"] == "extractive"
    gen = result["trace"][-1]["detail"]
    assert gen["fallback_reason"] == "llm_not_configured"
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", result["answer"])}
    assert cited and cited <= {c["index"] for c in result["citations"]}
    assert {c["index"] for c in result["citations"] if c["cited"]} == cited
    # Every extractive sentence is copied verbatim from a retrieved source.
    assert "Multi-version concurrency control keeps multiple versions" in result["answer"]
    assert result["citations"][0]["id"] == "db-mvcc-overview"
    assert "content" not in result["citations"][0]


def test_llm_error_falls_back_to_extractive():
    engine = FakeEngine(lambda p: search_response(STRONG, query_terms=["mvcc", "snapshot"]))
    llm = llm_client(lambda req: httpx.Response(429, json={"error": "quota"}), api_key="k")
    result = run(engine, "what is mvcc snapshot", llm=llm)
    assert result["mode"] == "extractive"
    assert result["trace"][-1]["detail"]["fallback_reason"] == "llm_rate_limited"
    assert "[1]" in result["answer"]


def test_llm_answer_without_valid_citations_is_rejected():
    engine = FakeEngine(lambda p: search_response(STRONG, query_terms=["mvcc", "snapshot"]))
    llm = llm_client(chat_reply("MVCC keeps versions. [7]"), api_key="k")  # [7] does not exist
    result = run(engine, "what is mvcc snapshot", llm=llm)
    assert result["mode"] == "extractive"
    assert result["trace"][-1]["detail"]["fallback_reason"] == "llm_uncited_or_invalid_citations"


def test_llm_answer_with_citations_is_used():
    engine = FakeEngine(lambda p: search_response(STRONG, query_terms=["mvcc", "snapshot"]))
    seen = []

    def handler(req):
        seen.append(req)
        return chat_reply("MVCC keeps multiple row versions so readers see a snapshot [1].")(req)

    result = run(engine, "what is mvcc snapshot", llm=llm_client(handler, api_key="secret"))
    assert result["mode"] == "llm"
    assert result["answer"].endswith("[1].")
    assert [c["cited"] for c in result["citations"]] == [True, False]
    assert seen[0].headers["Authorization"] == "Bearer secret"
    assert str(seen[0].url) == "https://llm.example/v1/chat/completions"
    prompt = json.loads(seen[0].content)["messages"][1]["content"]
    # Numbered grounding context carries the full stored passage, not the snippet.
    assert "[1] Db Mvcc Overview\nMulti-version concurrency control keeps" in prompt
    assert "[2] Db Wal Overview" in prompt


def test_llm_rewrite_used_when_configured():
    def search(payload):
        if payload["query"].startswith("how"):
            return search_response(WEAK, query_terms=["mvcc"])
        return search_response(STRONG, query_terms=["mvcc", "snapshot"])

    def handler(req):
        body = req.content.decode()
        if "rewrite search queries" in body:
            return chat_reply("multi-version concurrency control snapshot isolation")(req)
        return chat_reply("It keeps versions [1].")(req)

    result = run(FakeEngine(search), "how mvcc", llm=llm_client(handler, api_key="k"))
    assert result["rewritten_query"] == "multi-version concurrency control snapshot isolation"
    assert result["trace"][2]["detail"]["strategy"] == "llm"
    assert result["mode"] == "llm"


def test_keyword_coverage_counts_fuzzy_expansions():
    hits = [make_hit("a", matched=["raft", "elect"])]
    expanded = [{"query_term": "electon", "expansions": [{"term": "elect", "distance": 1}]}]
    assert keyword_coverage(["raft", "electon", "leadr"], expanded, hits) == 2 / 3
    assert keyword_coverage([], [], hits) == 0.0


def test_grade_signals_empty_hits():
    assert grade_signals([], ["x"], [])["confidence"] == 0.0


def test_deterministic_rewrite_fixes_typos_and_expands_acronyms():
    expanded = [{"query_term": "electon", "expansions": [{"term": "elect", "distance": 2}]},
                {"query_term": "cooking", "expansions": [{"term": "look", "distance": 2}]}]
    out = deterministic_rewrite("how does raft electon work with cooking", expanded)
    assert "elect" in out.split() and "consensus" in out.split()
    assert "look" not in out.split()  # first-letter heuristic blocks bogus corrections
    assert "how" not in out.split() and "does" not in out.split()


def test_extractive_answer_prefers_relevant_sentences():
    sources = [{"index": 1, "content": "Unrelated preamble here. MVCC keeps row versions for readers."},
               {"index": 2, "content": "WAL makes commits durable."}]
    answer, cited = extractive_answer("mvcc row versions", sources)
    assert answer.startswith("MVCC keeps row versions for readers. [1]")
    assert cited == {1}
