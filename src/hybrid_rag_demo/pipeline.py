"""Wires ingestion, embedding, retrieval, query understanding, and
generation into a single pipeline, selecting real vs. offline-fallback
providers based on configuration.
"""

from __future__ import annotations

import logging

from hybrid_rag_demo.config import Settings
from hybrid_rag_demo.embeddings import DeterministicFakeEmbedder, EmbeddingProvider
from hybrid_rag_demo.generation import (
    AnswerGenerator,
    ExtractiveAnswerGenerator,
    GeminiAnswerGenerator,
)
from hybrid_rag_demo.ingestion import load_and_chunk
from hybrid_rag_demo.query_understanding import (
    GeminiQueryUnderstanding,
    QueryUnderstandingProvider,
    RuleBasedQueryUnderstanding,
)
from hybrid_rag_demo.retrieval import HybridRetriever, RetrievedChunk
from hybrid_rag_demo.vector_store import ChromaVectorStore

logger = logging.getLogger("hybrid_rag_demo")


def build_embedder(settings: Settings) -> EmbeddingProvider:
    try:
        from hybrid_rag_demo.embeddings import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        logger.info("using SentenceTransformerEmbedder (%s)", settings.embedding_model)
        return embedder
    except ImportError:
        logger.warning(
            "sentence-transformers not installed; falling back to "
            "DeterministicFakeEmbedder. Install the [semantic] extra for real embeddings."
        )
        return DeterministicFakeEmbedder()


def build_query_understanding(settings: Settings) -> QueryUnderstandingProvider:
    if settings.gemini_enabled:
        logger.info("using GeminiQueryUnderstanding (%s)", settings.gemini_model)
        return GeminiQueryUnderstanding(settings.gemini_api_key, settings.gemini_model)
    logger.info("GEMINI_API_KEY not set; using RuleBasedQueryUnderstanding")
    return RuleBasedQueryUnderstanding()


def build_answer_generator(settings: Settings) -> AnswerGenerator:
    if settings.gemini_enabled:
        logger.info("using GeminiAnswerGenerator (%s)", settings.gemini_model)
        return GeminiAnswerGenerator(settings.gemini_api_key, settings.gemini_model)
    logger.info("GEMINI_API_KEY not set; using ExtractiveAnswerGenerator")
    return ExtractiveAnswerGenerator()


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider | None = None,
        query_understanding: QueryUnderstandingProvider | None = None,
        answer_generator: AnswerGenerator | None = None,
    ):
        self.settings = settings
        self.embedder = embedder or build_embedder(settings)
        self.query_understanding = query_understanding or build_query_understanding(settings)
        self.answer_generator = answer_generator or build_answer_generator(settings)
        self.vector_store = ChromaVectorStore(persist_dir=settings.chroma_persist_dir)
        self.retriever = HybridRetriever(self.embedder, self.vector_store)
        self._indexed = False

    def ingest_directory(self, directory=None) -> int:
        directory = directory or self.settings.sample_docs_dir
        documents, chunks = load_and_chunk(directory)
        self.retriever.index(documents, chunks)
        self._indexed = True
        return len(chunks)

    def query(self, question: str, top_k: int | None = None, metadata_filter: dict | None = None):
        if not self._indexed:
            raise RuntimeError("No documents indexed yet -- call ingest_directory() first")

        analysis = self.query_understanding.analyze(question)
        effective_top_k = top_k or analysis.suggested_top_k

        entity_filter = dict(metadata_filter or {})
        retrieved: list[RetrievedChunk] = self.retriever.search(
            question, top_k=effective_top_k, metadata_filter=entity_filter or None
        )
        answer = self.answer_generator.generate(question, retrieved)
        return analysis, retrieved, answer
