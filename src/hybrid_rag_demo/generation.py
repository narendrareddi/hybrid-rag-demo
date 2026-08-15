"""Answer synthesis over retrieved chunks.

`GeminiAnswerGenerator` produces a real, cited natural-language answer.
`ExtractiveAnswerGenerator` is the offline fallback (and what the unit
tests exercise): no LLM call, just returns the top chunk with a citation,
so the API stays usable end-to-end even without GEMINI_API_KEY set.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from hybrid_rag_demo.retrieval import RetrievedChunk


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str | None = None


class GeneratedAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    generator: str


class AnswerGenerator(Protocol):
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer: ...


class ExtractiveAnswerGenerator:
    """Offline fallback: no synthesis, just the best-matching chunk plus
    a citation. Honest about its own limits rather than pretending to
    summarize."""

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        if not chunks:
            return GeneratedAnswer(
                answer="No relevant passages were found for this query.",
                citations=[],
                generator="extractive-fallback",
            )
        top = chunks[0]
        return GeneratedAnswer(
            answer=top.text,
            citations=[Citation(chunk_id=top.chunk_id, doc_id=top.doc_id)],
            generator="extractive-fallback",
        )


class GeminiAnswerGenerator:
    """Synthesizes a grounded answer from retrieved chunks using Gemini.
    Requires GEMINI_API_KEY."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        if not chunks:
            return GeneratedAnswer(
                answer="No relevant passages were found for this query.",
                citations=[],
                generator="gemini",
            )

        context_blocks = "\n\n".join(
            f"[{i + 1}] (doc={c.doc_id}, chunk={c.chunk_id})\n{c.text}"
            for i, c in enumerate(chunks)
        )
        prompt = (
            "Answer the question using ONLY the numbered context passages below. "
            "Cite passages inline like [1], [2]. If the passages don't contain "
            "the answer, say so explicitly rather than guessing.\n\n"
            f"Context:\n{context_blocks}\n\nQuestion: {query}"
        )
        response = self._client.models.generate_content(model=self._model, contents=prompt)
        return GeneratedAnswer(
            answer=response.text,
            citations=[Citation(chunk_id=c.chunk_id, doc_id=c.doc_id) for c in chunks],
            generator="gemini",
        )
