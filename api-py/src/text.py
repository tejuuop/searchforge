"""Lightweight text utilities for grading, rewriting and extractive synthesis.

The Rust engine owns real tokenization for ranking; this mirrors it loosely so
the Python agent can reason about term overlap without a round trip.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers him his how i if in into is it its itself just me more most my
    no nor not now of off on once only or other our out over own same she should so some such than
    that the their them then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your yours
    explain describe tell give show mean means using use used work works way ways get""".split()
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*[a-z0-9+#]|[a-z0-9]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_MARK_RE = re.compile(r"</?mark>")


def words(text: str) -> list[str]:
    """Lowercased word tokens (keeps tokens like `c++`, `k1`, `p95`)."""
    return _WORD_RE.findall(text.lower())


def stem(word: str) -> str:
    """Tiny suffix stripper: good enough for overlap scoring, not for ranking."""
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: len(word) - len(suffix)] + repl
    return word


def content_terms(text: str) -> list[str]:
    """Stemmed, stopword-free terms in order of first appearance (deduplicated)."""
    seen: dict[str, None] = {}
    for w in words(text):
        if w not in STOPWORDS and len(w) > 1:
            seen.setdefault(stem(w), None)
    return list(seen)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


def strip_marks(snippet: str) -> str:
    return _MARK_RE.sub("", snippet)
