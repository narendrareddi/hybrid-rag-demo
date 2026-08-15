import numpy as np

from hybrid_rag_demo.embeddings import DeterministicFakeEmbedder


def test_embed_returns_correct_shape():
    embedder = DeterministicFakeEmbedder(dimension=16)
    vectors = embedder.embed(["hello world", "goodbye world", "a third string"])
    assert vectors.shape == (3, 16)


def test_embed_is_deterministic():
    embedder = DeterministicFakeEmbedder(dimension=16)
    v1 = embedder.embed(["same text"])
    v2 = embedder.embed(["same text"])
    np.testing.assert_array_equal(v1, v2)


def test_embed_produces_normalized_vectors():
    embedder = DeterministicFakeEmbedder(dimension=16)
    vectors = embedder.embed(["some text here"])
    norm = np.linalg.norm(vectors[0])
    assert abs(norm - 1.0) < 1e-5


def test_different_text_yields_different_vectors():
    embedder = DeterministicFakeEmbedder(dimension=16)
    vectors = embedder.embed(["completely different topic", "another unrelated sentence"])
    assert not np.array_equal(vectors[0], vectors[1])
