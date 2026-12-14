"""SearchForge MCP server (FastMCP): exposes the knowledge base to any MCP client.

Tools call the SearchForge HTTP API, so this process stays tiny (no ONNX model,
no index) and can point at a local or a deployed instance.

Run (stdio, for Claude Desktop / Claude Code / IDEs):
    uv run python mcp_server.py
Run over streamable HTTP instead:
    uv run python mcp_server.py --http --port 8765

Env: SEARCHFORGE_API_URL (default http://127.0.0.1:8000)
"""

from __future__ import annotations

import argparse
import os
from typing import Annotated, Any, Literal

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

API_URL = os.environ.get("SEARCHFORGE_API_URL", "http://127.0.0.1:8000").rstrip("/")

mcp = FastMCP(
    "SearchForge",
    instructions=(
        "SearchForge is a technical knowledge base (Rust, Python, distributed systems, databases, "
        "AI/ML) behind a from-scratch Rust hybrid search engine. Use hybrid_search to find documents, "
        "ask_knowledge_base for a cited answer, and get_index_stats for index size and health."
    ),
)


async def _call(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(base_url=API_URL, timeout=60.0) as client:
            resp = await client.request(method, path, **kwargs)
    except httpx.HTTPError as e:
        raise ToolError(f"SearchForge API unreachable at {API_URL}: {type(e).__name__}") from e
    if resp.status_code == 429:
        raise ToolError(f"rate limited by SearchForge; retry after {resp.headers.get('Retry-After', '60')}s")
    if resp.status_code >= 400:
        raise ToolError(f"SearchForge API error {resp.status_code}: {resp.text[:300]}")
    return resp.json()


@mcp.tool
async def hybrid_search(
    query: Annotated[str, Field(min_length=1, max_length=500, description="Search query")],
    mode: Annotated[Literal["hybrid", "bm25", "vector"], Field(
        description="hybrid = BM25 + vector fused with RRF; bm25 = lexical; vector = semantic")] = "hybrid",
    top_k: Annotated[int, Field(ge=1, le=20, description="Number of results")] = 5,
    category: Annotated[
        Literal["rust", "python", "distributed-systems", "databases", "ai-ml", "user"] | None,
        Field(description="Optional category filter"),
    ] = None,
    alpha: Annotated[float, Field(ge=0.0, le=1.0, description="RRF weight of BM25 (hybrid only)")] = 0.5,
) -> dict[str, Any]:
    """Search the SearchForge index and return ranked documents with score breakdowns."""
    body: dict[str, Any] = {"query": query, "mode": mode, "top_k": top_k, "alpha": alpha}
    if category:
        body["category"] = category
    resp = await _call("POST", "/api/search", json=body)
    return {
        "mode_used": resp.get("mode_used"),
        "total_hits": resp.get("total_hits"),
        "engine_took_us": resp.get("took_us"),
        "fuzzy_expansions": resp.get("expanded_terms", []),
        "results": [
            {
                "id": h["id"], "title": h["title"], "category": h["category"],
                "score": h["score"], "bm25_rank": h.get("bm25_rank"), "vector_rank": h.get("vector_rank"),
                "snippet": h.get("snippet", "").replace("<mark>", "**").replace("</mark>", "**"),
            }
            for h in resp.get("hits", [])
        ],
    }


@mcp.tool
async def ask_knowledge_base(
    question: Annotated[str, Field(min_length=3, max_length=500, description="Natural-language question")],
) -> dict[str, Any]:
    """Ask the self-correcting RAG agent; returns an answer with [n] citations and the agent trace."""
    resp = await _call("POST", "/api/rag", json={"question": question})
    return {
        "answer": resp.get("answer"),
        "mode": resp.get("mode"),
        "rewritten_query": resp.get("rewritten_query"),
        "citations": [
            {"index": c["index"], "id": c["id"], "title": c["title"], "cited": c.get("cited", False)}
            for c in resp.get("citations", [])
        ],
        "trace": [{"node": t["node"], "duration_ms": t["duration_ms"]} for t in resp.get("trace", [])],
    }


@mcp.tool
async def get_index_stats() -> dict[str, Any]:
    """Return document counts per category, vocabulary size, memory estimate and API config."""
    return await _call("GET", "/api/stats")


def main() -> None:
    parser = argparse.ArgumentParser(description="SearchForge MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        mcp.run(transport="http", host="127.0.0.1", port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
