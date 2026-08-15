"""Hybrid retrieval: BM25 (lexical) + Chroma dense vectors, fused with
Reciprocal Rank Fusion (RRF).

RRF is used instead of a hand-tuned weighted sum of scores because BM25
scores and cosine distances live on incomparable scales -- RRF only needs
each retriever's *rank ordering*, which sidesteps that problem entirely and
is a well-established, low-maintenance fusion method.
"""

from __future__ import annotations

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from hybrid_rag_demo.embeddings import EmbeddingProvider
from hybrid_rag_demo.ingestion import Chunk, Document
from hybrid_rag_demo.vector_store import ChromaVectorStore

RRF_K = 60  # standard smoothing constant from the original RRF paper


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict
    fused_score: float
    sparse_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    def __init__(self, embedder: EmbeddingProvider, vector_store: ChromaVectorStore):
        self.embedder = embedder
        self.vector_store = vector_store
        self._chunks_by_id: dict[str, Chunk] = {}
        self._documents_by_id: dict[str, Document] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_chunk_ids: list[str] = []

    def index(self, documents: list[Document], chunks: list[Chunk]) -> None:
        self._documents_by_id = {d.doc_id: d for d in documents}
        self._chunks_by_id = {c.chunk_id: c for c in chunks}

        tokenized = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_chunk_ids = [c.chunk_id for c in chunks]

        embeddings = self.embedder.embed([c.text for c in chunks])
        self.vector_store.reset()
        self.vector_store.upsert(chunks, embeddings)

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        if self._bm25 is None:
            raise RuntimeError("index() must be called before search()")

        allowed_ids: set[str] | None = None
        if metadata_filter:
            allowed_ids = {
                cid
                for cid, chunk in self._chunks_by_id.items()
                if _matches_filter(chunk.metadata, metadata_filter)
            }
            if not allowed_ids:
                return []

        # --- sparse side: BM25 over the whole corpus, then filter+rank ---
        # Only chunks with a strictly positive score have any lexical overlap
        # with the query at all -- a zero-score chunk is not a "weak match",
        # it's "no match", and must not receive a rank. Ranking every tied
        # zero-score chunk via a stable sort would let it compete in RRF on
        # equal footing with genuine matches, which defeats the point of the
        # sparse signal entirely.
        sparse_scores = self._bm25.get_scores(_tokenize(query))
        sparse_ranked = sorted(
            (
                (chunk_id, score)
                for chunk_id, score in zip(self._bm25_chunk_ids, sparse_scores)
                if score > 0 and (allowed_ids is None or chunk_id in allowed_ids)
            ),
            key=lambda pair: pair[1],
            reverse=True,
        )
        sparse_rank_of = {chunk_id: rank for rank, (chunk_id, _) in enumerate(sparse_ranked, start=1)}

        # --- dense side: Chroma handles the metadata filter natively ---
        where = _to_chroma_where(metadata_filter) if metadata_filter else None
        query_embedding = self.embedder.embed([query])[0]
        dense_hits = self.vector_store.query(
            query_embedding, top_k=max(top_k * 4, 20), where=where
        )
        dense_rank_of = {hit.chunk_id: rank for rank, hit in enumerate(dense_hits, start=1)}

        # --- fuse via RRF over the union of both candidate sets ---
        fused_scores = reciprocal_rank_fusion([sparse_rank_of, dense_rank_of])
        fused: list[RetrievedChunk] = []
        for chunk_id, score in fused_scores.items():
            chunk = self._chunks_by_id[chunk_id]
            fused.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    fused_score=score,
                    sparse_rank=sparse_rank_of.get(chunk_id),
                    dense_rank=dense_rank_of.get(chunk_id),
                )
            )

        fused.sort(key=lambda r: r.fused_score, reverse=True)
        return fused[:top_k]

    def get_full_document(self, doc_id: str) -> Document | None:
        return self._documents_by_id.get(doc_id)


def reciprocal_rank_fusion(rank_lists: list[dict[str, int]], k: int = RRF_K) -> dict[str, float]:
    """Fuse multiple {item_id: rank} mappings into a single {item_id: score}
    mapping via Reciprocal Rank Fusion. An item absent from a given ranking
    (i.e. not a real match under that retriever) contributes nothing from
    that ranking rather than being assigned a synthetic worst-case rank.

    Pulled out as a standalone, embedder-independent function so the fusion
    math itself can be unit tested with contrived rank dictionaries, without
    needing a real or fake embedder to produce a particular ranking.
    """
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for item_id, rank in ranks.items():
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _matches_filter(metadata: dict, metadata_filter: dict) -> bool:
    for key, value in metadata_filter.items():
        field = metadata.get(key)
        if isinstance(field, list):
            if value not in field:
                return False
        elif field != value:
            return False
    return True


def _to_chroma_where(metadata_filter: dict) -> dict:
    """Chroma stores `tags` as a flattened comma string, so route that field
    through a substring-style equality check separately from other fields."""
    clauses = [{k: v} for k, v in metadata_filter.items() if k != "tags"]
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) > 1:
        return {"$and": clauses}
    return {}
