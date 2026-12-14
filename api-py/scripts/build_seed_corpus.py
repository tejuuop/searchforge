"""Build `data/seed_corpus.json`: ~570 technical docs + 384-dim bge-small embeddings.

Usage (from api-py/):
    uv run python scripts/build_seed_corpus.py            # embed with fastembed
    uv run python scripts/build_seed_corpus.py --no-embed # text only (fast check)

Each hand-written concept in `scripts/corpus_data/` yields three documents
(overview / internals / practice), so retrieval has to pick the right facet,
and the eval golden set can measure Recall@5 over multi-document relevance.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.corpus_data import MODULES  # noqa: E402
from src.corpus import FACETS, doc_id  # noqa: E402
from src.embeddings import DEFAULT_MODEL, EMBED_DIM, FastEmbedder  # noqa: E402

FACET_TITLES = {
    "overview": "{name}",
    "internals": "{name}: How It Works",
    "practice": "{name}: Pitfalls and Production Practice",
}
MIN_DOCS, MAX_DOCS = 500, 600


def build_documents() -> list[dict]:
    docs: list[dict] = []
    for module in MODULES:
        for slug, name, tags, year, *facet_texts in module.CONCEPTS:
            assert len(facet_texts) == len(FACETS), f"{slug}: expected {len(FACETS)} facet texts"
            for facet, text in zip(FACETS, facet_texts, strict=True):
                docs.append({
                    "id": doc_id(module.PREFIX, slug, facet),
                    "title": FACET_TITLES[facet].format(name=name),
                    "content": " ".join(text.split()),
                    "category": module.CATEGORY,
                    "tags": [*tags, facet],
                    "year": year,
                })
    validate(docs)
    return docs


def validate(docs: list[dict]) -> None:
    ids = [d["id"] for d in docs]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate document ids")
    contents = [d["content"] for d in docs]
    if len(set(contents)) != len(contents):
        raise SystemExit("duplicate document contents")
    if not MIN_DOCS <= len(docs) <= MAX_DOCS:
        raise SystemExit(f"corpus has {len(docs)} docs, expected {MIN_DOCS}-{MAX_DOCS}")
    short = [d["id"] for d in docs if len(d["content"].split()) < 20]
    if short:
        raise SystemExit(f"documents too short to be useful: {short}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "seed_corpus.json")
    parser.add_argument("--no-embed", action="store_true", help="skip embeddings (text-only corpus)")
    args = parser.parse_args()

    docs = build_documents()
    by_cat: dict[str, int] = {}
    for d in docs:
        by_cat[d["category"]] = by_cat.get(d["category"], 0) + 1
    print(f"built {len(docs)} documents: {by_cat}")

    if not args.no_embed:
        embedder = FastEmbedder(DEFAULT_MODEL)
        t = time.perf_counter()
        # Title + body: facet docs share a concept name, so the title anchors them.
        vectors = embedder.embed_documents([f"{d['title']}. {d['content']}" for d in docs])
        print(f"embedded {len(vectors)} docs with {DEFAULT_MODEL} in {time.perf_counter() - t:.1f}s")
        for d, v in zip(docs, vectors, strict=True):
            d["vector"] = [round(x, 6) for x in v]

    payload = {
        "model": DEFAULT_MODEL,
        "dims": EMBED_DIM,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "count": len(docs),
        "categories": by_cat,
        "documents": docs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
