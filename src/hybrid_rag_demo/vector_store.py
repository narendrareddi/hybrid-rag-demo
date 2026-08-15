"""Thin wrapper around a Chroma collection.

Embeddings are always computed by an `EmbeddingProvider` and passed in
explicitly -- this store never calls out to an embedding function itself,
so swapping embedding providers never requires touching this class, and
querying it never triggers a surprise model download.
"""

from __future__ import annotations

import chromadb
import numpy as np
from pydantic import BaseModel

from hybrid_rag_demo.ingestion import Chunk


class VectorSearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict
    distance: float


class ChromaVectorStore:
    def __init__(self, collection_name: str = "hybrid_rag_demo", persist_dir: str | None = None):
        self._client = (
            chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.Client()
        )
        # Cosine distance so scores are comparable regardless of embedder scale.
        self._collection = self._client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            self._collection.name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks and embeddings must have the same length")
        # Chroma metadata values must be primitives; flatten list fields (e.g. tags).
        metadatas = [
            {**c.metadata, "tags": ",".join(c.metadata.get("tags", []))} for c in chunks
        ]
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[VectorSearchHit]:
        result = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where,
        )
        if not result["ids"] or not result["ids"][0]:
            return []

        hits = []
        for i, chunk_id in enumerate(result["ids"][0]):
            metadata = result["metadatas"][0][i]
            hits.append(
                VectorSearchHit(
                    chunk_id=chunk_id,
                    doc_id=metadata.get("doc_id", ""),
                    text=result["documents"][0][i],
                    metadata=metadata,
                    distance=result["distances"][0][i],
                )
            )
        return hits

    def count(self) -> int:
        return self._collection.count()
