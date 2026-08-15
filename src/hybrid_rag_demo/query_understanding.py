"""LLM-powered query understanding: intent classification, entity
extraction, and retrieval-strategy selection -- with a fully offline
fallback so the service degrades gracefully without an API key.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Protocol

from pydantic import BaseModel, Field


class QueryIntent(str, Enum):
    DEFINITION = "definition"
    PROCEDURE = "procedure"
    COMPARISON = "comparison"
    LOOKUP = "lookup"
    GENERAL = "general"


class QueryAnalysis(BaseModel):
    query: str
    intent: QueryIntent
    entities: dict[str, list[str]] = Field(default_factory=dict)
    suggested_top_k: int = 5
    reasoning: str = ""


class QueryUnderstandingProvider(Protocol):
    def analyze(self, query: str) -> QueryAnalysis: ...


# --- Adaptive retrieval strategy: intent -> retrieval knobs -----------------

def suggested_top_k_for_intent(intent: QueryIntent) -> int:
    return {
        QueryIntent.DEFINITION: 3,   # one good definition chunk is usually enough
        QueryIntent.PROCEDURE: 6,    # procedures span multiple steps/chunks
        QueryIntent.COMPARISON: 6,   # need chunks covering each side being compared
        QueryIntent.LOOKUP: 3,       # targeted, usually one document
        QueryIntent.GENERAL: 5,
    }[intent]


# --- Offline default: fully rule-based, zero dependencies -------------------

_POLICY_NUMBER_PATTERN = re.compile(r"\b(?:policy|claim)[\s#-]*([A-Z0-9-]{4,})\b", re.IGNORECASE)
_DATE_PATTERN = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b"
)


class RuleBasedQueryUnderstanding:
    """Offline query understanding used when GEMINI_API_KEY is not set, and
    in the unit test suite. Deliberately simple pattern matching -- the
    point is graceful degradation, not matching an LLM's accuracy."""

    def analyze(self, query: str) -> QueryAnalysis:
        lowered = query.lower()

        if any(w in lowered for w in ("compare", "vs", "versus", "difference between")):
            intent = QueryIntent.COMPARISON
        elif any(w in lowered for w in ("how do i", "how to", "steps", "procedure", "process for")):
            intent = QueryIntent.PROCEDURE
        elif any(w in lowered for w in ("what is", "what are", "define", "definition of", "meaning of")):
            intent = QueryIntent.DEFINITION
        elif _POLICY_NUMBER_PATTERN.search(query):
            intent = QueryIntent.LOOKUP
        else:
            intent = QueryIntent.GENERAL

        entities: dict[str, list[str]] = {}
        policy_matches = _POLICY_NUMBER_PATTERN.findall(query)
        if policy_matches:
            entities["policy_or_claim_number"] = policy_matches
        date_matches = _DATE_PATTERN.findall(query)
        if date_matches:
            entities["date"] = date_matches

        return QueryAnalysis(
            query=query,
            intent=intent,
            entities=entities,
            suggested_top_k=suggested_top_k_for_intent(intent),
            reasoning="rule-based keyword match (offline fallback)",
        )


# --- Real implementation: Gemini structured output --------------------------

class ExtractedEntity(BaseModel):
    """A single extracted entity as a (type, value) pair.

    Gemini's Developer API structured-output mode only supports a
    restricted OpenAPI schema subset, and open-ended keyed objects aren't
    in it -- Vertex/Enterprise mode allows that shape, Developer API mode
    doesn't. A flat list of fixed-shape objects sidesteps this entirely,
    and gets regrouped into QueryAnalysis.entities (a dict) on our side
    after the call returns.
    """

    type: str = Field(
        description="Entity category, e.g. 'policy_or_claim_number', 'date', 'aircraft_type'"
    )
    value: str


class _LLMExtraction(BaseModel):
    """Narrower schema handed to Gemini -- only the fields the model should
    actually infer. `suggested_top_k` is deliberately excluded and computed
    deterministically afterwards; asking a model to invent a retrieval
    parameter adds variance for no benefit."""

    intent: QueryIntent
    entities: list[ExtractedEntity] = Field(default_factory=list)
    reasoning: str = ""


def group_entities(entities: list[ExtractedEntity]) -> dict[str, list[str]]:
    """Regroup Gemini's flat (type, value) entity list into the
    dict[str, list[str]] shape QueryAnalysis.entities uses everywhere else
    in the app. Pulled out as a standalone function so this mapping is
    unit-testable without a live Gemini call."""
    grouped: dict[str, list[str]] = {}
    for entity in entities:
        grouped.setdefault(entity.type, []).append(entity.value)
    return grouped


class GeminiQueryUnderstanding:
    """Uses Gemini's structured-output mode to classify intent and extract
    entities in a single call. Requires GEMINI_API_KEY."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        from google import genai  # imported lazily so the package stays optional

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def analyze(self, query: str) -> QueryAnalysis:
        from google.genai import types

        prompt = (
            "Classify the intent of this insurance-domain question and extract "
            "any entities present (policy/claim numbers, dates, aircraft types). "
            f"Question: {query}"
        )
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_LLMExtraction,
            ),
        )
        extraction: _LLMExtraction = response.parsed

        return QueryAnalysis(
            query=query,
            intent=extraction.intent,
            entities=group_entities(extraction.entities),
            suggested_top_k=suggested_top_k_for_intent(extraction.intent),
            reasoning=extraction.reasoning or "gemini structured output",
        )