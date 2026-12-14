"""Query/document embeddings with fastembed (BAAI/bge-small-en-v1.5, 384-dim ONNX).

No PyTorch: fastembed runs the model through ONNX Runtime on CPU. Every vector
is L2-normalized here so cosine similarity in the engine is a plain dot product.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import numpy as np

EMBED_DIM = 384
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def l2_normalize(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return `vector / ||vector||` as float32; reject zero or non-finite input."""
    v = np.asarray(vector, dtype=np.float32)
    if v.ndim != 1:
        raise ValueError(f"expected a 1-D vector, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("vector contains non-finite values")
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return v / norm


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    if np.any(norms == 0.0) or not np.all(np.isfinite(m)):
        raise ValueError("matrix contains a zero or non-finite row")
    return m / norms


class Embedder(Protocol):
    dim: int

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Thread-safe, lazily loaded fastembed wrapper.

    The ONNX model (~130 MB on disk, ~90 MB resident) is only loaded on first
    use, so importing this module or constructing the app stays cheap.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, *, model: Any | None = None,
                 threads: int | None = None):
        self.model_name = model_name
        self.dim = EMBED_DIM
        self._model = model
        self._threads = threads
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_name, threads=self._threads)
        return self._model

    def warmup(self) -> None:
        self.embed_query("warmup")

    def _finish(self, raw: Iterable[Any]) -> list[list[float]]:
        out = []
        for vec in raw:
            v = l2_normalize(vec)
            if v.shape[0] != self.dim:
                raise ValueError(f"model produced {v.shape[0]} dims, expected {self.dim}")
            out.append(v.tolist())
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._finish(self._get_model().query_embed([text]))[0]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 64) -> list[list[float]]:
        return self._finish(self._get_model().passage_embed(list(texts), batch_size=batch_size))
