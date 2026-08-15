"""Retrieval evaluation: Recall@K and Precision@K against a small labeled
eval set of (query, expected relevant doc_ids).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from hybrid_rag_demo.retrieval import HybridRetriever


class EvalCase(BaseModel):
    query: str
    relevant_doc_ids: list[str]
    metadata_filter: dict | None = None


class EvalCaseResult(BaseModel):
    query: str
    relevant_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    recall_at_k: float
    precision_at_k: float


class EvalReport(BaseModel):
    k: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    cases: list[EvalCaseResult]


def load_eval_set(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    if not relevant_doc_ids:
        return 0.0
    hits = len(set(retrieved_doc_ids) & set(relevant_doc_ids))
    return hits / len(set(relevant_doc_ids))


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    if not retrieved_doc_ids:
        return 0.0
    hits = len(set(retrieved_doc_ids) & set(relevant_doc_ids))
    return hits / len(retrieved_doc_ids)


def run_evaluation(retriever: HybridRetriever, eval_cases: list[EvalCase], k: int = 5) -> EvalReport:
    results: list[EvalCaseResult] = []
    for case in eval_cases:
        retrieved = retriever.search(case.query, top_k=k, metadata_filter=case.metadata_filter)
        retrieved_doc_ids = [r.doc_id for r in retrieved]
        results.append(
            EvalCaseResult(
                query=case.query,
                relevant_doc_ids=case.relevant_doc_ids,
                retrieved_doc_ids=retrieved_doc_ids,
                recall_at_k=recall_at_k(retrieved_doc_ids, case.relevant_doc_ids),
                precision_at_k=precision_at_k(retrieved_doc_ids, case.relevant_doc_ids),
            )
        )

    mean_recall = sum(r.recall_at_k for r in results) / len(results) if results else 0.0
    mean_precision = sum(r.precision_at_k for r in results) / len(results) if results else 0.0

    return EvalReport(
        k=k,
        mean_recall_at_k=mean_recall,
        mean_precision_at_k=mean_precision,
        cases=results,
    )
