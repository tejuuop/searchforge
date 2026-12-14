"""SearchForge API (FastAPI, port 8000).

Run:  uv run uvicorn src.main:app --port 8000 --proxy-headers
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .config import CATEGORIES, Settings
from .corpus import DocStore, StoredDoc, fill_store, load_seed_corpus, seed_engine_if_empty
from .embeddings import Embedder, FastEmbedder
from .engine_client import EngineClient, EngineError
from .evals import EvalRunner
from .llm import LLMClient
from .rag_graph import RagDeps, build_rag_graph, run_rag
from .rate_limit import SlidingWindowRateLimiter, rate_limited

log = logging.getLogger("searchforge.api")
USER_CATEGORY = "user"


# ----------------------------------------------------------------------------
# Request models
# ----------------------------------------------------------------------------

class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    alpha: float = Field(0.5, ge=0.0, le=1.0)
    top_k: int = Field(10, ge=1, le=50)
    category: str | None = Field(None, max_length=40)


class IngestBody(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    content: str = Field(min_length=20, max_length=20_000)
    category: Literal["rust", "python", "distributed-systems", "databases", "ai-ml", "user"] = USER_CATEGORY
    tags: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, tags: list[str]) -> list[str]:
        return [t.strip()[:40] for t in tags if t.strip()]


class RagBody(BaseModel):
    question: str = Field(min_length=3, max_length=500)


# ----------------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------------

def create_app(
    settings: Settings | None = None,
    *,
    engine: EngineClient | None = None,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    docs: DocStore | None = None,
    seed_on_startup: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings = settings
        st.engine = engine or EngineClient(settings.engine_url)
        st.embedder = embedder or FastEmbedder(settings.embed_model, threads=settings.embed_threads)
        st.llm = llm or LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                                  timeout_s=settings.llm_timeout_s)
        st.docs = docs if docs is not None else DocStore()
        st.user_doc_ids = set()
        st.preexisting_user_docs = 0  # user docs already in a long-lived engine
        st.ingest_lock = asyncio.Lock()
        st.rag_limiter = SlidingWindowRateLimiter(settings.rag_rate_limit, settings.rate_window_s)
        st.ingest_limiter = SlidingWindowRateLimiter(settings.ingest_rate_limit, settings.rate_window_s)
        st.rag_graph = build_rag_graph(RagDeps(st.engine, st.embedder, st.llm, st.docs))
        st.evals = EvalRunner(st.engine, st.embedder)
        st.seed_status = {"status": "skipped"}
        background: list[asyncio.Task] = []
        if seed_on_startup:
            background.append(asyncio.create_task(_bootstrap(app)))
        try:
            yield
        finally:
            for task in background:
                task.cancel()
            await st.engine.aclose()
            await st.llm.aclose()

    app = FastAPI(title="SearchForge API", version="0.2.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["*"], expose_headers=["Retry-After"])

    @app.exception_handler(EngineError)
    async def engine_error_handler(_: Request, exc: EngineError) -> JSONResponse:
        status = exc.status_code if 400 <= exc.status_code < 600 else 502
        return JSONResponse({"detail": exc.message}, status_code=status)

    # ------------------------------------------------------------------ health
    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        st = request.app.state
        try:
            eng = await st.engine.health()
            engine_info: dict[str, Any] = {"status": "ok", "docs": eng.get("docs")}
        except EngineError as e:
            engine_info = {"status": "unreachable", "error": e.message}
        return {
            "status": "ok" if engine_info["status"] == "ok" else "degraded",
            "engine": engine_info,
            "seed": st.seed_status,
            "embedder_ready": getattr(st.embedder, "ready", True),
            "llm_configured": st.llm.enabled,
            "user_docs": live_user_docs(st),
        }

    # ------------------------------------------------------------------ search
    @app.post("/api/search")
    async def search(body: SearchBody, request: Request) -> dict[str, Any]:
        st = request.app.state
        started = time.perf_counter()
        payload: dict[str, Any] = {"query": body.query, "mode": body.mode, "alpha": body.alpha,
                                   "top_k": body.top_k}
        if body.category:
            payload["category"] = body.category
        embed_ms = 0.0
        if body.mode in ("vector", "hybrid"):
            t = time.perf_counter()
            payload["query_vector"] = await asyncio.to_thread(st.embedder.embed_query, body.query)
            embed_ms = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        resp = await st.engine.search(payload)
        engine_ms = (time.perf_counter() - t) * 1e3
        resp["timing"] = {
            "total_ms": round((time.perf_counter() - started) * 1e3, 2),
            "embed_ms": round(embed_ms, 2),
            "engine_roundtrip_ms": round(engine_ms, 2),
            "engine_took_us": resp.get("took_us"),
        }
        return resp

    @app.get("/api/autocomplete")
    async def autocomplete(request: Request, q: str = Query("", max_length=200),
                           limit: int = Query(8, ge=1, le=20)) -> dict[str, Any]:
        return await request.app.state.engine.autocomplete(q, limit)

    @app.get("/api/stats")
    async def stats(request: Request) -> dict[str, Any]:
        st = request.app.state
        resp = await st.engine.stats()
        resp["api"] = {
            "user_docs": live_user_docs(st),
            "max_user_docs": st.settings.max_user_docs,
            "embed_model": st.settings.embed_model,
            "llm_configured": st.llm.enabled,
            "llm_model": st.llm.model if st.llm.enabled else None,
        }
        return resp

    # ------------------------------------------------------------------ ingest
    @app.post("/api/ingest", dependencies=[Depends(rate_limited("ingest_limiter"))])
    async def ingest(body: IngestBody, request: Request) -> dict[str, Any]:
        st = request.app.state
        max_docs = st.settings.max_user_docs
        async with st.ingest_lock:  # serialize so the cap cannot be raced past
            if live_user_docs(st) >= max_docs:
                raise HTTPException(409, f"live user document limit reached ({max_docs})")
            new_id = f"user-{uuid.uuid4().hex[:12]}"
            t = time.perf_counter()
            vector = (await asyncio.to_thread(st.embedder.embed_documents,
                                              [f"{body.title}. {body.content}"]))[0]
            embed_ms = (time.perf_counter() - t) * 1e3
            doc = {"id": new_id, "title": body.title, "content": body.content, "category": body.category,
                   "tags": body.tags, "vector": vector}
            resp = await st.engine.index_batch([doc])
            st.user_doc_ids.add(new_id)
            st.docs.add(StoredDoc(id=new_id, title=body.title, content=body.content,
                                  category=body.category, tags=body.tags, year=None, source="user"))
        return {
            "id": new_id,
            "indexed": True,
            "user_docs": live_user_docs(st),
            "max_user_docs": max_docs,
            "total_docs": resp.get("total_docs"),
            "embed_ms": round(embed_ms, 2),
            "engine_took_us": resp.get("took_us"),
        }

    # ------------------------------------------------------------------ RAG
    @app.post("/api/rag", dependencies=[Depends(rate_limited("rag_limiter"))])
    async def rag(body: RagBody, request: Request) -> dict[str, Any]:
        return await run_rag(request.app.state.rag_graph, body.question.strip())

    # ------------------------------------------------------------------ evals
    @app.get("/api/evals/run")
    async def run_evals(request: Request, refresh: bool = False) -> dict[str, Any]:
        return await request.app.state.evals.run(refresh=refresh)

    @app.get("/api/categories")
    async def categories() -> dict[str, Any]:
        return {"categories": [*CATEGORIES, USER_CATEGORY]}

    return app


def live_user_docs(st: Any) -> int:
    return len(st.user_doc_ids) + st.preexisting_user_docs


async def _bootstrap(app: FastAPI) -> None:
    """Load the seed corpus text, push it into the engine if empty, warm the model."""
    st = app.state
    try:
        seed_docs = await asyncio.to_thread(load_seed_corpus, st.settings.seed_corpus_path)
    except (OSError, ValueError) as e:
        log.warning("seed corpus unavailable: %s", e)
        st.seed_status = {"status": "no_seed_corpus", "error": str(e)}
        seed_docs = []
    if seed_docs:
        fill_store(st.docs, seed_docs)
        try:
            st.seed_status = {"status": "pending"}
            st.seed_status = await seed_engine_if_empty(st.engine, seed_docs)
        except EngineError as e:
            log.error("seeding engine failed: %s", e.message)
            st.seed_status = {"status": "failed", "error": e.message}
        if st.seed_status.get("status") == "already_indexed":
            # The API restarted but the engine kept its live docs: count the extras
            # against the user-doc cap so a restart cannot be used to bypass it.
            st.preexisting_user_docs = max(0, st.seed_status["engine_docs"] - len(seed_docs))
        log.info("seed: %s", st.seed_status)
    del seed_docs  # drop the vectors; DocStore keeps text only
    warmup = getattr(st.embedder, "warmup", None)
    if warmup is not None:
        try:
            await asyncio.to_thread(warmup)
        except Exception as e:  # noqa: BLE001 - model download/IO failures shouldn't kill the app
            log.error("embedder warmup failed: %s", e)


app = create_app()
