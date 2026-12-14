"""HTTP-level tests against the real FastAPI app with a fake engine."""

from tests.conftest import make_hit, search_response


def test_health_reports_engine_and_llm(make_client):
    body = make_client().get("/health").json()
    assert body["status"] == "ok"
    assert body["engine"] == {"status": "ok", "docs": 570}
    assert body["llm_configured"] is False


def test_hybrid_search_embeds_query_and_proxies_to_engine(make_client, fake_engine):
    client = make_client()
    resp = client.post("/api/search", json={"query": "mvcc snapshot", "mode": "hybrid", "top_k": 3,
                                            "alpha": 0.7, "category": "databases"})
    assert resp.status_code == 200
    body = resp.json()
    method, path, payload = fake_engine.requests[-1]
    assert (method, path) == ("POST", "/search")
    assert payload["query"] == "mvcc snapshot"
    assert payload["mode"] == "hybrid" and payload["top_k"] == 3 and payload["alpha"] == 0.7
    assert payload["category"] == "databases"
    assert len(payload["query_vector"]) == 384
    assert body["hits"][0]["id"] == "db-mvcc-overview"
    assert body["took_us"] == 420
    timing = body["timing"]
    assert timing["engine_took_us"] == 420
    assert timing["total_ms"] >= timing["engine_roundtrip_ms"] >= 0


def test_bm25_search_does_not_embed(make_client, fake_engine):
    make_client().post("/api/search", json={"query": "raft", "mode": "bm25"})
    payload = fake_engine.requests[-1][2]
    assert "query_vector" not in payload
    assert payload["mode"] == "bm25"


def test_vector_search_sends_vector(make_client, fake_engine):
    make_client().post("/api/search", json={"query": "how do nodes agree", "mode": "vector"})
    assert len(fake_engine.requests[-1][2]["query_vector"]) == 384


def test_search_validation_and_engine_error_mapping(make_client, fake_engine):
    client = make_client()
    assert client.post("/api/search", json={"query": "", "mode": "hybrid"}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "mode": "fuzzy"}).status_code == 422
    fake_engine.search_fn = lambda p: (_ for _ in ()).throw(RuntimeError("boom"))  # never reached

    def engine_rejects(request):
        import httpx
        return httpx.Response(400, json={"error": "query_vector has 3 dims, expected 384"})

    import httpx

    from src.engine_client import EngineClient
    client.app.state.engine = EngineClient("http://engine", transport=httpx.MockTransport(engine_rejects))
    resp = client.post("/api/search", json={"query": "x", "mode": "bm25"})
    assert resp.status_code == 400
    assert "384" in resp.json()["detail"]


def test_engine_unreachable_maps_to_503(make_client):
    import httpx

    from src.engine_client import EngineClient

    def down(request):
        raise httpx.ConnectError("refused")

    client = make_client()
    client.app.state.engine = EngineClient("http://engine", transport=httpx.MockTransport(down))
    resp = client.post("/api/search", json={"query": "x", "mode": "bm25"})
    assert resp.status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_autocomplete_and_stats_are_proxied(make_client, fake_engine):
    client = make_client()
    ac = client.get("/api/autocomplete", params={"q": "raf", "limit": 5}).json()
    assert ac["suggestions"][0]["text"] == "raft"
    method, path, _ = fake_engine.requests[-1]
    assert (method, path) == ("GET", "/autocomplete")
    stats = client.get("/api/stats").json()
    assert stats["doc_count"] == 570
    assert stats["api"]["max_user_docs"] == 100


def _doc(i=0):
    return {"title": f"Note {i}", "content": "Zanzibar stores relationship tuples for authorization."}


def test_ingest_embeds_and_indexes(make_client, fake_engine):
    client = make_client()
    body = client.post("/api/ingest", json={**_doc(), "tags": ["authz", " "]}).json()
    assert body["indexed"] is True and body["id"].startswith("user-")
    sent = fake_engine.batches[-1][0]
    assert sent["id"] == body["id"] and sent["category"] == "user" and sent["tags"] == ["authz"]
    assert len(sent["vector"]) == 384
    # Stored for RAG context.
    assert client.app.state.docs.get(body["id"]).content.startswith("Zanzibar")


def test_ingest_rate_limited_at_10_per_minute(make_client):
    client = make_client()
    codes = [client.post("/api/ingest", json=_doc(i)).status_code for i in range(11)]
    assert codes == [200] * 10 + [429]
    resp = client.post("/api/ingest", json=_doc(99))
    assert resp.status_code == 429
    assert int(resp.headers["Retry-After"]) >= 1


def test_ingest_caps_live_user_docs(make_client):
    client = make_client(max_user_docs=3, ingest_rate_limit=100)
    codes = [client.post("/api/ingest", json=_doc(i)).status_code for i in range(4)]
    assert codes == [200, 200, 200, 409]


def test_ingest_validation(make_client):
    client = make_client()
    assert client.post("/api/ingest", json={"title": "x", "content": "short"}).status_code == 422
    assert client.post("/api/ingest", json={**_doc(), "category": "cooking"}).status_code == 422


def test_rag_rate_limited_at_5_per_minute(make_client, fake_engine):
    fake_engine.search_fn = lambda p: search_response(
        [make_hit("db-mvcc-overview", matched=["mvcc"])], query_terms=["mvcc"])
    client = make_client()
    codes = [client.post("/api/rag", json={"question": "what is mvcc"}).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_rag_response_shape(make_client, fake_engine):
    fake_engine.search_fn = lambda p: search_response(
        [make_hit("db-mvcc-overview", matched=["mvcc"])], query_terms=["mvcc"])
    body = make_client().post("/api/rag", json={"question": "what is mvcc"}).json()
    assert set(body) >= {"answer", "citations", "trace", "rewritten_query", "mode"}
    assert [t["node"] for t in body["trace"]] == ["retrieve", "grade_relevance", "generate_cited_answer"]
    assert all({"node", "duration_ms", "detail"} <= set(t) for t in body["trace"])


def test_evals_endpoint_caches(make_client, fake_engine):
    client = make_client()
    first = client.get("/api/evals/run").json()
    n_requests = len(fake_engine.requests)
    second = client.get("/api/evals/run").json()
    assert first["cached"] is False and second["cached"] is True
    assert len(fake_engine.requests) == n_requests  # served from memory
    assert set(first["modes"]) == {"bm25", "vector", "hybrid"}
    assert client.get("/api/evals/run", params={"refresh": True}).json()["cached"] is False
