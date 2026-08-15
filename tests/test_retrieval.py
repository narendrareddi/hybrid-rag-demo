from pathlib import Path

import pytest

from hybrid_rag_demo.embeddings import DeterministicFakeEmbedder
from hybrid_rag_demo.ingestion import load_and_chunk
from hybrid_rag_demo.retrieval import HybridRetriever, reciprocal_rank_fusion
from hybrid_rag_demo.vector_store import ChromaVectorStore

SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


@pytest.fixture
def retriever():
    embedder = DeterministicFakeEmbedder(dimension=32)
    store = ChromaVectorStore(collection_name="test-retrieval")
    r = HybridRetriever(embedder, store)
    documents, chunks = load_and_chunk(SAMPLE_DOCS_DIR)
    r.index(documents, chunks)
    return r


def test_search_finds_lexically_matching_document(retriever):
    # "surveyor" is a distinctive term that only appears in the claims procedure doc,
    # so BM25 alone should surface it even with a semantically meaningless embedder.
    results = retriever.search("surveyor inspection", top_k=3)
    doc_ids = [r.doc_id for r in results]
    assert "doc-002" in doc_ids


def test_search_respects_metadata_filter(retriever):
    results = retriever.search("coverage", top_k=10, metadata_filter={"category": "claims"})
    assert all(r.metadata["category"] == "claims" for r in results)


def test_search_with_impossible_filter_returns_empty(retriever):
    results = retriever.search("coverage", top_k=10, metadata_filter={"category": "nonexistent"})
    assert results == []


def test_strong_lexical_match_surfaces_in_fused_results():
    # "war risk endorsement confiscation" overlaps heavily and near-exclusively
    # with doc-004's three chunks -- it should be well represented in the
    # fused top-k even with a dense signal (the fake embedder) that carries
    # no real semantic information about this query.
    embedder = DeterministicFakeEmbedder(dimension=32)
    store = ChromaVectorStore(collection_name="test-fusion")
    r = HybridRetriever(embedder, store)
    documents, chunks = load_and_chunk(SAMPLE_DOCS_DIR)
    r.index(documents, chunks)

    results = r.search("war risk endorsement confiscation", top_k=5)
    doc_ids = [res.doc_id for res in results]
    assert "doc-004" in doc_ids

    top_bm25_chunk = next(res for res in results if res.chunk_id == "doc-004::chunk-0")
    assert top_bm25_chunk.sparse_rank == 1


def test_chunks_with_no_lexical_overlap_get_no_sparse_rank():
    embedder = DeterministicFakeEmbedder(dimension=32)
    store = ChromaVectorStore(collection_name="test-no-overlap")
    r = HybridRetriever(embedder, store)
    documents, chunks = load_and_chunk(SAMPLE_DOCS_DIR)
    r.index(documents, chunks)

    results = r.search("war risk endorsement confiscation", top_k=20)
    # doc-005 (underwriting submission checklist) shares no vocabulary with
    # this query at all, unlike doc-001 which legitimately mentions
    # "war/confiscation risks" in its exclusions paragraph -- so doc-005 is
    # the genuine zero-overlap case to check tie-breaking doesn't leak a rank.
    doc_005_results = [res for res in results if res.doc_id == "doc-005"]
    assert all(res.sparse_rank is None for res in doc_005_results)


class TestReciprocalRankFusion:
    """Pure fusion-math tests -- deliberately embedder-independent, so they
    verify RRF's actual behavior instead of depending on a fake embedder's
    incidental (and semantically meaningless) output."""

    def test_item_ranked_first_in_both_lists_wins(self):
        sparse = {"a": 1, "b": 2, "c": 3}
        dense = {"a": 1, "b": 3, "c": 2}
        scores = reciprocal_rank_fusion([sparse, dense])
        assert max(scores, key=scores.get) == "a"

    def test_dual_hit_beats_single_hit_at_the_same_rank(self):
        # "a" is #1 in both rankings; "b" is #1 in only one and absent from
        # the other. The dual hit should score strictly higher.
        sparse = {"a": 1, "b": 2}
        dense = {"a": 1}
        scores = reciprocal_rank_fusion([sparse, dense])
        assert scores["a"] > scores["b"]

    def test_item_absent_from_a_ranking_gets_no_contribution_from_it(self):
        sparse = {"a": 1}
        dense = {}
        scores = reciprocal_rank_fusion([sparse, dense])
        assert scores["a"] == 1.0 / (60 + 1)

    def test_custom_k_changes_the_score_but_not_the_ordering(self):
        sparse = {"a": 1, "b": 2}
        dense = {"a": 1, "b": 2}
        default_scores = reciprocal_rank_fusion([sparse, dense])
        custom_scores = reciprocal_rank_fusion([sparse, dense], k=10)
        assert default_scores["a"] != custom_scores["a"]
        assert (default_scores["a"] > default_scores["b"]) == (
            custom_scores["a"] > custom_scores["b"]
        )


def test_get_full_document_returns_full_text(retriever):
    document = retriever.get_full_document("doc-001")
    assert document is not None
    assert "Hull All-Risk" in document.title
    assert len(document.full_text) > 200


def test_get_full_document_missing_id_returns_none(retriever):
    assert retriever.get_full_document("doc-does-not-exist") is None
