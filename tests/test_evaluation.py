import math
from pathlib import Path

from hybrid_rag_demo.embeddings import DeterministicFakeEmbedder
from hybrid_rag_demo.evaluation import (
    load_eval_set,
    precision_at_k,
    recall_at_k,
    run_evaluation,
)
from hybrid_rag_demo.ingestion import load_and_chunk
from hybrid_rag_demo.retrieval import HybridRetriever
from hybrid_rag_demo.vector_store import ChromaVectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS_DIR = REPO_ROOT / "data" / "sample_docs"
EVAL_SET_PATH = REPO_ROOT / "data" / "eval" / "eval_set.json"


def test_recall_at_k_perfect_match():
    assert recall_at_k(["a", "b"], ["a", "b"]) == 1.0


def test_recall_at_k_partial_match():
    assert recall_at_k(["a"], ["a", "b"]) == 0.5


def test_recall_at_k_no_relevant_docs_returns_zero():
    assert recall_at_k(["a", "b"], []) == 0.0


def test_precision_at_k_computes_correctly():
    assert math.isclose(precision_at_k(["a", "b", "c"], ["a"]), 1 / 3)


def test_load_eval_set_parses_json():
    cases = load_eval_set(EVAL_SET_PATH)
    assert len(cases) >= 5
    assert all(case.relevant_doc_ids for case in cases)


def test_run_evaluation_produces_reasonable_recall():
    embedder = DeterministicFakeEmbedder(dimension=32)
    store = ChromaVectorStore(collection_name="test-eval")
    retriever = HybridRetriever(embedder, store)
    documents, chunks = load_and_chunk(SAMPLE_DOCS_DIR)
    retriever.index(documents, chunks)

    eval_cases = load_eval_set(EVAL_SET_PATH)
    report = run_evaluation(retriever, eval_cases, k=5)

    assert report.k == 5
    assert 0.0 <= report.mean_recall_at_k <= 1.0
    assert len(report.cases) == len(eval_cases)
    # BM25 alone (even with a meaningless dense embedder) should find most
    # single-document answers via lexical overlap with the query.
    assert report.mean_recall_at_k > 0.4
