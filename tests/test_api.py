"""API-level tests. Runs against the real app with whatever providers config.py
resolves in this environment -- with no GEMINI_API_KEY set in CI, that means
the rule-based/extractive offline fallbacks, which is exactly what we want
for a hermetic test suite.
"""

from fastapi.testclient import TestClient

from hybrid_rag_demo.api import app

client = TestClient(app)


def test_config_endpoint_never_leaks_api_key():
    response = client.get("/config")
    assert response.status_code == 200
    body = response.json()
    assert "gemini_api_key" not in body
    assert "api_key" not in str(body).lower()


def test_ingest_endpoint_indexes_sample_docs():
    response = client.post("/ingest")
    assert response.status_code == 200
    assert response.json()["chunks_indexed"] > 0


def test_query_endpoint_returns_analysis_and_answer():
    response = client.post("/query", json={"question": "What is Hull All-Risk coverage?"})
    assert response.status_code == 200
    body = response.json()
    assert body["analysis"]["intent"] == "definition"
    assert len(body["retrieved_chunks"]) > 0
    assert body["answer"]["answer"]


def test_query_endpoint_respects_category_filter():
    response = client.post(
        "/query", json={"question": "coverage", "category": "claims", "top_k": 5}
    )
    assert response.status_code == 200
    body = response.json()
    assert all(c["metadata"]["category"] == "claims" for c in body["retrieved_chunks"])


def test_get_document_returns_full_text():
    response = client.get("/documents/doc-001")
    assert response.status_code == 200
    assert "Hull All-Risk" in response.json()["title"]


def test_get_document_missing_returns_404():
    response = client.get("/documents/doc-does-not-exist")
    assert response.status_code == 404


def test_eval_endpoint_returns_report():
    response = client.get("/eval?k=5")
    assert response.status_code == 200
    body = response.json()
    assert body["k"] == 5
    assert "mean_recall_at_k" in body
