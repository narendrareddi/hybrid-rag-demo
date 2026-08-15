"""Embedding providers.

`EmbeddingProvider` is the interface the rest of the system depends on.
`SentenceTransformerEmbedder` is the real implementation used at runtime.
`DeterministicFakeEmbedder` is a test double: fast, offline, no model
download, used by the test suite so CI never needs network access or a
~90MB model pull. Both satisfy the same interface, so swapping one for the
other (or later, an OpenAI/Bedrock embedder) never touches calling code.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class EmbeddingProvider(Protocol):
    dimension: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dimension) float32 array of embeddings."""
        ...


class SentenceTransformerEmbedder:
    """Real semantic embedder backed by a local sentence-transformers model.

    The model is downloaded from the Hugging Face Hub on first use and
    cached locally by the library afterwards. Requires the optional
    `sentence-transformers` dependency (see pyproject.toml [semantic] extra).
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised via integration, not unit tests
            raise ImportError(
                "sentence-transformers is not installed. Install it with "
                "`pip install -e '.[semantic]'` to use SentenceTransformerEmbedder."
            ) from exc

        self._model = SentenceTransformer(model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class DeterministicFakeEmbedder:
    """Offline test double: hashes each text into a fixed-size dense vector.

    Not semantically meaningful -- it does NOT capture similarity between
    related-but-differently-worded text the way a real model would. It
    exists purely so retrieval/fusion/filtering logic can be unit tested
    deterministically and fast, without a model download. Semantic-quality
    assertions belong in a separate integration test gated behind a real
    SentenceTransformerEmbedder, not in the offline unit suite.
    """

    def __init__(self, dimension: int = 32):
        self.dimension = dimension

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # Repeat/truncate the digest to fill the vector, then map bytes
            # into [-1, 1] so cosine similarity behaves sanely.
            raw = (digest * ((self.dimension // len(digest)) + 1))[: self.dimension]
            vectors[i] = np.frombuffer(bytes(raw), dtype=np.uint8).astype(np.float32) / 127.5 - 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms
