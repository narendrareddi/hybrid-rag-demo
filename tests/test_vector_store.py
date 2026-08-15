from hybrid_rag_demo.embeddings import DeterministicFakeEmbedder
from hybrid_rag_demo.ingestion import Chunk
from hybrid_rag_demo.vector_store import ChromaVectorStore


def _make_chunks():
    return [
        Chunk(
            chunk_id="doc-a::chunk-0",
            doc_id="doc-a",
            chunk_index=0,
            text="hull all-risk coverage insures physical damage to the aircraft",
            metadata={"doc_id": "doc-a", "category": "policy-definitions", "tags": ["hull"]},
        ),
        Chunk(
            chunk_id="doc-b::chunk-0",
            doc_id="doc-b",
            chunk_index=0,
            text="filing a claim requires a surveyor inspection within three days",
            metadata={"doc_id": "doc-b", "category": "claims", "tags": ["claims"]},
        ),
    ]


def test_upsert_and_query_roundtrip():
    embedder = DeterministicFakeEmbedder(dimension=16)
    store = ChromaVectorStore(collection_name="test-roundtrip")
    chunks = _make_chunks()
    embeddings = embedder.embed([c.text for c in chunks])

    store.upsert(chunks, embeddings)
    assert store.count() == 2

    query_embedding = embedder.embed([chunks[0].text])[0]
    hits = store.query(query_embedding, top_k=2)
    assert hits[0].chunk_id == "doc-a::chunk-0"  # exact-text query should self-match first


def test_query_respects_metadata_filter():
    embedder = DeterministicFakeEmbedder(dimension=16)
    store = ChromaVectorStore(collection_name="test-filter")
    chunks = _make_chunks()
    embeddings = embedder.embed([c.text for c in chunks])
    store.upsert(chunks, embeddings)

    query_embedding = embedder.embed(["something about coverage"])[0]
    hits = store.query(query_embedding, top_k=5, where={"category": "claims"})

    assert all(h.metadata["category"] == "claims" for h in hits)
    assert len(hits) == 1


def test_reset_clears_the_collection():
    embedder = DeterministicFakeEmbedder(dimension=16)
    store = ChromaVectorStore(collection_name="test-reset")
    chunks = _make_chunks()
    embeddings = embedder.embed([c.text for c in chunks])
    store.upsert(chunks, embeddings)
    assert store.count() == 2

    store.reset()
    assert store.count() == 0
