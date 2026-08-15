"""FastAPI service exposing the hybrid RAG pipeline.

Endpoints
---------
POST /ingest              re-index the sample document set
POST /query                run the full pipeline: query understanding -> hybrid retrieval -> answer generation
GET  /documents/{doc_id}   full-document retrieval mode
GET  /eval                 run the evaluation harness and return Recall@K / Precision@K
GET  /config                report which providers are active (no secrets)
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from hybrid_rag_demo.config import settings
from hybrid_rag_demo.evaluation import EvalReport, load_eval_set, run_evaluation
from hybrid_rag_demo.generation import GeneratedAnswer
from hybrid_rag_demo.pipeline import RAGPipeline
from hybrid_rag_demo.query_understanding import QueryAnalysis
from hybrid_rag_demo.retrieval import RetrievedChunk

pipeline = RAGPipeline(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    pipeline.ingest_directory()
    yield


app = FastAPI(
    title="Hybrid RAG Demo",
    description=(
        "Hybrid (BM25 + dense) retrieval with metadata filtering, full-document "
        "retrieval, LLM-backed query understanding, and grounded answer generation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    category: str | None = None
    doc_type: str | None = None


class QueryResponse(BaseModel):
    analysis: QueryAnalysis
    retrieved_chunks: list[RetrievedChunk]
    answer: GeneratedAnswer


class IngestResponse(BaseModel):
    chunks_indexed: int


@app.get("/config")
def get_config() -> dict:
    """Reports which providers are active. Never returns the API key itself."""
    return {
        "gemini_enabled": settings.gemini_enabled,
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.embedding_model,
        "query_understanding_provider": type(pipeline.query_understanding).__name__,
        "answer_generator_provider": type(pipeline.answer_generator).__name__,
        "embedder_provider": type(pipeline.embedder).__name__,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    count = pipeline.ingest_directory()
    return IngestResponse(chunks_indexed=count)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    metadata_filter = {
        k: v
        for k, v in {"category": request.category, "doc_type": request.doc_type}.items()
        if v is not None
    }
    analysis, retrieved, answer = pipeline.query(
        request.question, top_k=request.top_k, metadata_filter=metadata_filter
    )
    return QueryResponse(analysis=analysis, retrieved_chunks=retrieved, answer=answer)


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    document = pipeline.retriever.get_full_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return document.model_dump()


@app.get("/eval", response_model=EvalReport)
def evaluate(k: int = Query(default=5, ge=1, le=20)) -> EvalReport:
    eval_cases = load_eval_set(settings.eval_set_path)
    return run_evaluation(pipeline.retriever, eval_cases, k=k)
