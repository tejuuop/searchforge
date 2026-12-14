import numpy as np
import pytest

from src.embeddings import EMBED_DIM, FastEmbedder, l2_normalize, l2_normalize_rows


def test_l2_normalize_produces_unit_vector():
    v = l2_normalize([3.0, 4.0])
    assert v.dtype == np.float32
    assert np.allclose(v, [0.6, 0.8])
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-6)


def test_l2_normalize_is_idempotent_and_preserves_direction():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=EMBED_DIM)
    once = l2_normalize(raw)
    assert np.allclose(l2_normalize(once), once, atol=1e-6)
    # Cosine of normalized vectors is just the dot product.
    other = l2_normalize(rng.normal(size=EMBED_DIM))
    cosine = raw @ np.asarray(other) / (np.linalg.norm(raw) * np.linalg.norm(other))
    assert float(once @ other) == pytest.approx(cosine, abs=1e-5)


@pytest.mark.parametrize("bad", [[0.0, 0.0, 0.0], [1.0, float("nan")], [float("inf"), 1.0]])
def test_l2_normalize_rejects_zero_and_non_finite(bad):
    with pytest.raises(ValueError):
        l2_normalize(bad)


def test_l2_normalize_rows():
    m = l2_normalize_rows(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
    with pytest.raises(ValueError):
        l2_normalize_rows(np.array([[1.0, 1.0], [0.0, 0.0]]))


class _FakeModel:
    """Mimics fastembed.TextEmbedding: returns un-normalized float32 vectors."""

    def __init__(self, dim=EMBED_DIM):
        self.dim = dim
        self.seen = []

    def query_embed(self, texts):
        self.seen.extend(texts)
        return (np.full(self.dim, 2.0, dtype=np.float32) for _ in texts)

    def passage_embed(self, texts, batch_size=64):
        return (np.arange(1, self.dim + 1, dtype=np.float32) for _ in texts)


def test_fast_embedder_normalizes_model_output():
    emb = FastEmbedder(model=_FakeModel())
    q = emb.embed_query("raft consensus")
    docs = emb.embed_documents(["a", "b"])
    assert len(q) == EMBED_DIM
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-6)
    assert all(np.linalg.norm(d) == pytest.approx(1.0, abs=1e-6) for d in docs)
    assert len(docs) == 2


def test_fast_embedder_rejects_wrong_dimension():
    emb = FastEmbedder(model=_FakeModel(dim=128))
    with pytest.raises(ValueError, match="128 dims"):
        emb.embed_query("x")


def test_fast_embedder_is_lazy():
    emb = FastEmbedder()
    assert emb.ready is False  # constructing must not download/load the ONNX model
