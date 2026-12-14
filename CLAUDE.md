# SearchForge — Project Blueprint

SearchForge is a custom Rust hybrid search engine (lexical + semantic) paired with a Python agentic RAG studio and a React web UI.

## Monorepo Layout

- `engine-rs/` — Custom Rust search engine built **FROM SCRATCH** (NO `tantivy`, NO `meilisearch`, NO external search crates).
  - `tokenizer.rs` — text normalization and tokenization
  - `trie.rs` — prefix Trie + Levenshtein edit distance for autocomplete / fuzzy matching
  - `index.rs` — inverted index with posting lists + document/vector store
  - `scoring.rs` — Okapi BM25, cosine similarity, Reciprocal Rank Fusion
  - `storage.rs` — precomputed snapshot serialization / loading
  - `main.rs` — Axum HTTP server on port **8081**
- `api-py/` — Python 3.12 (managed with `uv`), FastAPI on port **8000**.
  - Dependencies: `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim ONNX), `langgraph`, `mcp` / `fastmcp`, `httpx`, `numpy`.
- `web/` — Vite + React + TypeScript + Tailwind CSS + Recharts.
- `.github/workflows/ci.yml` — Automated CI running Rust, Python, and Frontend checks.
- `Dockerfile` + `start.sh` — Single multi-stage container (`rust:1-slim` -> `python:3.12-slim`, **<400 MB RAM**) with a precomputed seed index snapshot and `uvicorn --proxy-headers` for the Render free tier.

## Non-Negotiable Constraints

1. **True From-Scratch Rust.** Implement by hand: tokenization, inverted index posting lists, Okapi BM25 (`k1=1.5`, `b=0.75`), prefix Trie + Levenshtein edit distance (`<= 2`), cosine similarity over L2-normalized 384-dim vectors, and Reciprocal Rank Fusion (`k=60`, configurable `alpha`).
2. **512 MB RAM ceiling.** Never install PyTorch or `sentence-transformers`. Use `fastembed` (`BAAI/bge-small-en-v1.5`). Keep the seed corpus to ~500–600 high-signal technical docs across 5 categories: `rust`, `python`, `distributed-systems`, `databases`, `ai-ml`.
3. **Precomputed startup snapshot.** `engine-rs` must load all docs + vectors in **<500 ms** at container boot.
4. **$0 LLM reliability.**
   - OpenAI-compatible config via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (defaulting to Gemini `gemini-4-hydrogen` / Groq).
   - Rate limits per IP: **5 req/min** on `/api/rag`, **10 req/min** on `/api/ingest` (max **100** live user docs).
   - If the key is missing or the LLM errors, fall back to grounded extractive synthesis with `[1]`, `[2]` citations.
5. **Checks before finishing each phase** (as applicable):
   - Rust: `cargo clippy -- -D warnings` + `cargo test`
   - Python: `uv run ruff check .` + `uv run pytest`
   - Frontend: `npm run build`
6. **End every phase** with a 5-bullet plain-English explanation of the data structures, ranking math, and agent routing implemented.
