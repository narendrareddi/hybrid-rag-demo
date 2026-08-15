from hybrid_rag_demo.generation import ExtractiveAnswerGenerator
from hybrid_rag_demo.retrieval import RetrievedChunk


def _make_retrieved_chunk(chunk_id="doc-001::chunk-0", doc_id="doc-001"):
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text="Hull All-Risk coverage insures the aircraft's physical structure.",
        metadata={"category": "policy-definitions"},
        fused_score=0.9,
        sparse_rank=1,
        dense_rank=1,
    )


def test_generate_returns_top_chunk_as_answer():
    generator = ExtractiveAnswerGenerator()
    result = generator.generate("What is Hull All-Risk?", [_make_retrieved_chunk()])

    assert result.answer == _make_retrieved_chunk().text
    assert result.generator == "extractive-fallback"
    assert len(result.citations) == 1
    assert result.citations[0].doc_id == "doc-001"


def test_generate_with_no_chunks_returns_no_results_message():
    generator = ExtractiveAnswerGenerator()
    result = generator.generate("unanswerable question", [])

    assert "No relevant passages" in result.answer
    assert result.citations == []
