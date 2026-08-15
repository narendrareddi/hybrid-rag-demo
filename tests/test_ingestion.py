from pathlib import Path

from hybrid_rag_demo.ingestion import chunk_document, load_and_chunk, parse_markdown_file

SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def test_parse_markdown_file_reads_frontmatter():
    doc = parse_markdown_file(SAMPLE_DOCS_DIR / "doc-001-hull-all-risk.md")
    assert doc.doc_id == "doc-001"
    assert doc.category == "policy-definitions"
    assert "Hull All-Risk" in doc.title
    assert len(doc.full_text) > 0


def test_chunk_document_merges_short_paragraphs():
    doc = parse_markdown_file(SAMPLE_DOCS_DIR / "doc-001-hull-all-risk.md")
    chunks = chunk_document(doc, min_chunk_chars=200)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.doc_id == doc.doc_id
        assert chunk.metadata["category"] == doc.category
    # No chunk should be a bare heading with nothing merged into it.
    assert all(len(c.text) > 20 for c in chunks)


def test_load_and_chunk_covers_all_sample_docs():
    documents, chunks = load_and_chunk(SAMPLE_DOCS_DIR)

    assert len(documents) == 5
    doc_ids = {d.doc_id for d in documents}
    assert doc_ids == {"doc-001", "doc-002", "doc-003", "doc-004", "doc-005"}
    assert len(chunks) >= len(documents)
    assert all(c.doc_id in doc_ids for c in chunks)
