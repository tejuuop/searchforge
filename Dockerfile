# syntax=docker/dockerfile:1
#
# SearchForge backend: Rust engine (127.0.0.1:8081, private) + FastAPI ($PORT, public)
# in one container for the Render free tier (512 MB RAM, steady state < 400 MB).
#
#   docker build -t searchforge .
#   docker run --rm -p 8000:8000 --env-file .env searchforge

# ---------------------------------------------------------------------------
# Stage 1: compile engine-rs in release mode
# ---------------------------------------------------------------------------
FROM rust:1-slim AS engine-build
WORKDIR /build/engine-rs

# Cache the dependency graph separately from the sources.
COPY engine-rs/Cargo.toml engine-rs/Cargo.lock ./
RUN mkdir src \
    && echo "fn main() {}" > src/main.rs \
    && touch src/lib.rs \
    && cargo build --release --locked \
    && rm -rf src

COPY engine-rs/src ./src
# Bump mtimes so cargo rebuilds our crate rather than reusing the stub.
RUN touch src/main.rs src/lib.rs \
    && cargo build --release --locked \
    && strip target/release/engine-rs

# ---------------------------------------------------------------------------
# Stage 2: Python runtime (uv) + baked model cache + precomputed index
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/api-py/.venv \
    FASTEMBED_CACHE_PATH=/app/models \
    INDEX_SNAPSHOT_PATH=/app/engine-rs/data/index.bin \
    PATH=/app/api-py/.venv/bin:$PATH

RUN useradd --create-home --uid 10001 searchforge
WORKDIR /app/api-py

# 1. Dependencies only (cached unless pyproject/uv.lock change).
COPY api-py/pyproject.toml api-py/uv.lock api-py/.python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Application code + corpus sources.
COPY api-py/src ./src
COPY api-py/scripts ./scripts
COPY api-py/mcp_server.py ./

# 3. Pre-download the bge-small ONNX model into the image (no network at boot).
RUN python -c "from fastembed import TextEmbedding; \
TextEmbedding(model_name='BAAI/bge-small-en-v1.5'); print('model cached')"

# 4. Rebuild the seed corpus (text + 384-dim embeddings) from source,
#    then compile it into the engine's binary snapshot.
COPY --from=engine-build /build/engine-rs/target/release/engine-rs /usr/local/bin/engine-rs
RUN python scripts/build_seed_corpus.py --out data/seed_corpus.json \
    && engine-rs build-snapshot data/seed_corpus.json "$INDEX_SNAPSHOT_PATH"

COPY --chmod=755 start.sh /app/start.sh
RUN chown -R searchforge:searchforge /app

# Runtime tuning for a 0.1-CPU / 512 MB instance: never touch the network for
# the model, keep ONNX Runtime to a small thread pool.
ENV HF_HUB_OFFLINE=1 \
    EMBED_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2 \
    PORT=8000

USER searchforge
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)" || exit 1

CMD ["/app/start.sh"]
