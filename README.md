# SearchForge

**A from-scratch Rust hybrid search engine + Python agentic RAG studio.**

SearchForge combines a hand-built lexical/semantic search engine written in Rust (no `tantivy`, no `meilisearch`) with a FastAPI + LangGraph retrieval-augmented generation layer and a React dashboard for querying, ingesting, and inspecting rankings.

> 🚧 Work in progress. Benchmark numbers and live URLs will be added in Phase 4.

## Architecture

```
┌──────────────┐      HTTP       ┌──────────────────┐      HTTP       ┌───────────────────┐
│  web/        │ ──────────────▶ │  api-py/         │ ──────────────▶ │  engine-rs/       │
│  Vite+React  │                 │  FastAPI :8000   │                 │  Axum :8081       │
│  Tailwind    │ ◀────────────── │  fastembed       │ ◀────────────── │  BM25 + Trie      │
│  Recharts    │                 │  LangGraph agent │                 │  Cosine + RRF     │
└──────────────┘                 │  MCP server      │                 │  Snapshot loader  │
                                 └──────────────────┘                 └───────────────────┘
```

| Component | Stack | Responsibility |
|-----------|-------|----------------|
| `engine-rs/` | Rust, Axum | Tokenizer, inverted index, Okapi BM25 (`k1=1.5, b=0.75`), prefix Trie + Levenshtein (≤2) fuzzy matching, cosine similarity over 384-dim L2-normalized vectors, Reciprocal Rank Fusion (`k=60`, tunable `alpha`), binary snapshot storage |
| `api-py/` | Python 3.12, `uv`, FastAPI, `fastembed`, LangGraph, MCP | Query embedding (`BAAI/bge-small-en-v1.5`), agentic RAG routing, document ingestion, rate limiting, LLM calls with extractive fallback |
| `web/` | Vite, React, TypeScript, Tailwind, Recharts | Search UI, RAG chat with citations, score breakdown charts |

### Seed Corpus

~500–600 high-signal technical documents across five categories: `rust`, `python`, `distributed-systems`, `databases`, `ai-ml`. Embeddings and the index are precomputed into a snapshot so the engine boots in under 500 ms.

### LLM Configuration

Any OpenAI-compatible endpoint works:

```bash
LLM_BASE_URL=...   # e.g. Gemini or Groq OpenAI-compatible endpoint
LLM_API_KEY=...
LLM_MODEL=...
```

If no key is set (or the provider errors), `/api/rag` falls back to grounded extractive synthesis with `[1]`, `[2]` citations — so the demo always works at $0.

Rate limits (per IP): `/api/rag` 5 req/min, `/api/ingest` 10 req/min (max 100 live user docs).

### API Endpoints (`api-py`, port 8000)

| Endpoint | Description |
|----------|-------------|
| `GET /health` | API + engine status, seed status, LLM configured |
| `POST /api/search` | `{query, mode: bm25\|vector\|hybrid, alpha, top_k, category}` → hits + `timing` (end-to-end ms, embed ms, Rust `took_us`) |
| `GET /api/autocomplete?q=` | Trie prefix completion (proxied) |
| `GET /api/stats` | Index stats (proxied) + API config |
| `POST /api/ingest` | `{title, content, category?, tags?}` — 10 req/min/IP, max 100 live user docs |
| `POST /api/rag` | Self-correcting LangGraph RAG — 5 req/min/IP → `{answer, citations, trace, rewritten_query, mode}` |
| `GET /api/evals/run` | MRR / Recall@5 / Precision@5 / p95 latency for bm25 vs vector vs hybrid (cached; `?refresh=true`) |

## Local Quickstart

> Commands below are placeholders until each component lands.

```bash
# 1. Rust engine (port 8081)
cd engine-rs
cargo run --release

# 2. Python API (port 8000) — seeds the engine from data/seed_corpus.json if its index is empty
cd api-py
uv sync
uv run uvicorn src.main:app --port 8000 --proxy-headers

# (optional) rebuild the seed corpus + bge-small embeddings
uv run python scripts/build_seed_corpus.py

# (optional) MCP server exposing hybrid_search / ask_knowledge_base / get_index_stats
uv run python mcp_server.py            # stdio; set SEARCHFORGE_API_URL to target a deployment

# 3. Web UI (http://localhost:5173)
cd web
npm install
cp .env.example .env    # VITE_API_URL=http://localhost:8000 (trailing slashes are stripped)
npm run dev
```

### Checks

```bash
(cd engine-rs && cargo clippy -- -D warnings && cargo test)
(cd api-py && uv run ruff check . && uv run pytest)
(cd web && npm run build)
```

## Deployment

| Target | Service | URL |
|--------|---------|-----|
| Backend (engine + API, single container) | Render (free tier) | _TBD — Phase 4_ |
| Frontend | Vercel | _TBD — Phase 4_ |

The `Dockerfile` is a multi-stage build (`rust:1-slim` → `python:3.12-slim`) targeting <400 MB RAM; `start.sh` launches the engine and `uvicorn --proxy-headers`.

## Benchmarks

_TBD — Phase 4 (latency p50/p95, snapshot load time, memory footprint, retrieval quality)._

## License

_TBD_
