# SearchForge

[![CI](https://github.com/tejuuop/searchforge/actions/workflows/ci.yml/badge.svg)](https://github.com/tejuuop/searchforge/actions/workflows/ci.yml)

**A from-scratch Rust hybrid search engine + Python agentic RAG studio.**

SearchForge combines a hand-built lexical/semantic search engine written in Rust (no `tantivy`, no `meilisearch`) with a FastAPI + LangGraph retrieval-augmented generation layer and a React dashboard for querying, ingesting, and inspecting rankings.

| Retrieval (hybrid, 20-query golden set) | MRR | Recall@5 | Precision@5 | p95 latency |
|---|---|---|---|---|
| BM25 + bge-small vectors fused with RRF | **0.845** | **0.692** | **0.510** | **7.02 ms** |

Full breakdown in [Benchmarks](#benchmarks).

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
| `GET /api/autocomplete?q=` | Trie prefix completion, with a Levenshtein (≤2) typo fallback when nothing matches the prefix; each suggestion carries `distance` (proxied) |
| `GET /api/stats` | Index stats (proxied) + API config |
| `POST /api/ingest` | `{title, content, category?, tags?}` — 10 req/min/IP, max 100 live user docs |
| `POST /api/rag` | Self-correcting LangGraph RAG — 5 req/min/IP → `{answer, citations, trace, rewritten_query, mode}` |
| `GET /api/evals/run` | MRR / Recall@5 / Precision@5 / p95 latency for bm25 vs vector vs hybrid (cached; `?refresh=true`) |


## Local Quickstart

```bash
# 1. Rust engine (127.0.0.1:8081) — boots from engine-rs/data/index.bin if present
cd engine-rs
cargo run --release
# (optional) compile the seed corpus into a binary snapshot ahead of time
cargo run --release -- build-snapshot ../api-py/data/seed_corpus.json data/index.bin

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

### Docker

```bash
cp .env.example .env              # optional: add LLM_API_KEY, CORS_ORIGINS
docker compose up --build         # engine-rs (internal) + api-py :8000 + web :5173

# or the exact production image (engine + API in one container, as on Render)
docker build -t searchforge .
docker run --rm -p 8000:8000 --env-file .env searchforge
```

The root `Dockerfile` has two stages:

1. **`rust:1-slim`** compiles `engine-rs` with `--release --locked` (dependency layer cached separately) and strips the binary.
2. **`python:3.12-slim` + `uv`** installs the locked `api-py` deps (no dev deps, no PyTorch), downloads the `BAAI/bge-small-en-v1.5` ONNX model into `/app/models`, runs `scripts/build_seed_corpus.py` to embed the 570-doc corpus, and runs `engine-rs build-snapshot` to compile it into a binary index. At runtime `HF_HUB_OFFLINE=1` is set, so a container never touches the network to boot.

`start.sh` (LF line endings forced by `.gitattributes`) starts `engine-rs` bound to `127.0.0.1:8081` only, polls its `/health` over bash `/dev/tcp`, then starts `uvicorn src.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers --forwarded-allow-ips="*"`. `SIGTERM`/`SIGINT` are forwarded to both processes; if either one dies the other is stopped and the container exits non-zero so Render restarts it.

### Checks

```bash
(cd engine-rs && cargo clippy --all-targets -- -D warnings && cargo test)
(cd api-py && uv run ruff check . && uv run pytest)
(cd web && npm run build)
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same three checks as parallel jobs (`rust-check`, `python-check`, `web-build`) on every push and pull request.

## Deployment ($0: Render + Vercel)

| Target | Service | Config |
|--------|---------|--------|
| Backend (engine + API, single container) | Render free web service (512 MB) | `Dockerfile`, `render.yaml` |
| Frontend (static SPA) | Vercel Hobby | `web/` (Vite preset) |

### 1. Backend on Render

1. Push this repo to GitHub (`tejuuop/searchforge`).
2. In Render: **New → Blueprint** and select the repo. `render.yaml` defines a free Docker web service with `healthCheckPath: /health`.
   *(Manual alternative: **New → Web Service → Docker**, root directory empty, Dockerfile path `./Dockerfile`, instance type **Free**, health check path `/health`.)*
3. Set environment variables (see `.env.example`):
   - `LLM_API_KEY`: a Gemini (or Groq) key. Leave it empty to run at $0 with extractive, cited answers.
   - `LLM_BASE_URL` / `LLM_MODEL`: default to Gemini's OpenAI-compatible endpoint and `gemini-4-hydrogen`.
   - `CORS_ORIGINS`: your Vercel URL, e.g. `https://searchforge.vercel.app` (fill in after step 2 below).
4. Deploy. Render injects `$PORT`, which `start.sh` passes to uvicorn. Verify with `curl https://<service>.onrender.com/health` → `"status":"ok"`, `"docs":570`.

> Free instances sleep after ~15 min idle; the first request after that takes a cold start (image pull + boot). Boot itself is fast: the engine loads its snapshot in a few ms and the model is already on disk.

### 2. Frontend on Vercel

1. **Add New → Project**, import the repo, set **Root Directory** to `web`. Vercel detects Vite (`npm run build` → `dist`).
2. Add the env var `VITE_API_URL=https://<service>.onrender.com`. It's baked in at build time, so redeploy after changing it.
3. Deploy, then copy the Vercel URL into Render's `CORS_ORIGINS` and redeploy the backend.

## Benchmarks

Measured with `GET /api/evals/run?refresh=true` against the 570-doc seed corpus: 20 golden queries (acronym, typo and paraphrase kinds), graded multi-document relevance, k = 5. Latency is end-to-end inside the API (query embedding + engine round-trip), measured on a local native run (Windows, release build).

| Mode | MRR | Recall@5 | Precision@5 | p50 latency | p95 latency | p95 engine time |
|------|-----|----------|-------------|-------------|-------------|-----------------|
| BM25 | 0.874 | 0.692 | 0.540 | 1.30 ms | 1.72 ms | 596 µs |
| Vector (bge-small) | 0.875 | 0.642 | 0.470 | 5.88 ms | 6.76 ms | 502 µs |
| **Hybrid (RRF, α = 0.5)** | **0.845** | **0.692** | **0.510** | **5.90 ms** | **7.02 ms** | **553 µs** |

By query kind (Recall@5): hybrid matches the best single mode on acronyms (1.00) and beats both on paraphrases (0.354 vs 0.292 BM25 / 0.313 vector). On typos, BM25 with fuzzy expansion leads (0.917 vs 0.833 hybrid). Hybrid MRR trails slightly overall (0.845 vs 0.874), and the gap comes entirely from paraphrase queries (0.612 vs 0.685); on acronyms and typos all three modes reach MRR 1.0.

| Startup / footprint | Value |
|---|---|
| Snapshot build (`engine-rs build-snapshot`, 570 docs + 384-dim vectors) | 19 ms, 1.84 MB |
| Snapshot load at boot | 2.8 ms |
| Engine resident memory | ~11 MB |
| API worker resident memory (model loaded, after evals) | ~266 MB |
| Fuzzy autocomplete (`kubernets` → `kubernetes`) | < 0.5 ms |

## License

_TBD_
