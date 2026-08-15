# Hybrid RAG Demo

A hybrid retrieval-augmented generation pipeline over a small aerospace-insurance
knowledge base: BM25 lexical search + dense semantic search, fused with
Reciprocal Rank Fusion, with native metadata filtering, full-document retrieval,
LLM-backed query understanding, and grounded answer generation.

Everything runs offline out of the box (no API key required) and upgrades
automatically to real embeddings and a real LLM when you provide credentials.

## Why hybrid, and why this fusion method

Pure semantic search misses exact terms it hasn't learned to associate
(policy codes, precise regulatory terms). Pure keyword search misses
paraphrases and synonyms. This pipeline runs both and fuses the results
with **Reciprocal Rank Fusion (RRF)** rather than a hand-tuned weighted sum —
BM25 scores and cosine distances live on incomparable scales, so blending
raw scores requires constant retuning as the corpus changes. RRF only
needs each retriever's rank ordering, which is stable and requires no
tuning.

## Architecture

```
                         Question
                            │
                            ▼
              ┌─────────────────────────┐
              │  Query Understanding     │  Gemini (structured output) or
              │  intent + entities        │  rule-based fallback (offline)
              └─────────────┬─────────────┘
                            │ intent → adaptive top_k
                            ▼
              ┌─────────────────────────┐
        ┌─────┤   Hybrid Retriever        ├─────┐
        │     └─────────────────────────┘     │
        ▼                                        ▼
  BM25 (lexical)                        Chroma (dense, cosine)
  in-memory, whole corpus          sentence-transformers embeddings,
                                    native `where` metadata filter
        │                                        │
        └──────────────► RRF fusion ◄─────────────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │   Answer Generation       │  Gemini (grounded, cited) or
              │                            │  extractive fallback (offline)
              └─────────────────────────┘
```

Full-document retrieval bypasses chunk-level search entirely via
`GET /documents/{doc_id}` — useful when the agent already knows which
document it needs and wants the complete text rather than a fragment.

## Design decisions & trade-offs

- **Every LLM-touching component has a working offline fallback.**
  `RuleBasedQueryUnderstanding` and `ExtractiveAnswerGenerator` mean the
  service is fully functional — and fully unit-testable in CI — with zero
  API keys. `RAGPipeline` picks the real provider automatically the moment
  `GEMINI_API_KEY` is set; no code changes required.
- **Embeddings and vector storage are decoupled.** `ChromaVectorStore`
  never computes embeddings itself; it only ever receives vectors that an
  `EmbeddingProvider` already produced. Swapping `SentenceTransformerEmbedder`
  for an OpenAI/Bedrock embedder later touches one file, not the retriever
  or the store.
- **Tests use a `DeterministicFakeEmbedder`, not the real model.** The real
  semantic embedder downloads ~90MB from Hugging Face on first use — fine
  at runtime, wrong for a CI suite that should run in seconds, offline,
  every time. The fake embedder is hash-based (not semantically meaningful)
  so retrieval-logic tests assert on lexical/structural behavior (BM25
  matches, metadata filtering, RRF fusion, full-document lookup) rather
  than on semantic quality, which belongs in a separate integration check
  against the real model.
- **RRF over a tuned weighted blend**, as above — fewer knobs, no rescaling
  needed when the corpus or embedder changes.
- **Chroma's native `where` filter for the dense side, manual filtering for
  BM25** — Chroma already does efficient metadata-filtered ANN search, so
  there's no reason to reimplement it; BM25 has no such native filter, so
  the sparse side filters the candidate set before scoring.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate          # .venv\Scripts\activate on Windows
pip install -e ".[dev]"            # offline mode: rule-based + extractive fallbacks

# Optional upgrades:
pip install -e ".[semantic]"       # real sentence-transformers embeddings
pip install -e ".[llm]"            # real Gemini query understanding + generation

cp .env.example .env               # then fill in GEMINI_API_KEY if using [llm]

pytest                              # full offline test suite
uvicorn hybrid_rag_demo.api:app --reload   # run the service on http://localhost:8000
```

Once running, `GET /config` reports which providers are actually active —
useful for confirming whether a request went through Gemini or the
rule-based fallback.

## API

| Endpoint | What it does |
|---|---|
| `POST /ingest` | Load and index `data/sample_docs/` |
| `POST /query` | `{"question": "...", "category": "claims"}` → intent analysis, retrieved chunks, grounded answer |
| `GET /documents/{doc_id}` | Full-document retrieval, bypassing chunk search |
| `GET /eval?k=5` | Runs `data/eval/eval_set.json` through the retriever, returns Recall@K / Precision@K |
| `GET /config` | Reports active providers (never the API key itself) |

Example query:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I file a claim for hull damage?"}'
```

## Testing

The full suite (`pytest`) runs offline: fake embeddings, in-memory Chroma,
rule-based query understanding, extractive generation. No network calls,
no API key needed, runs in well under a second. `test_api.py` exercises
the actual FastAPI app end-to-end through `TestClient`, including a check
that `/config` never leaks the API key into a response body.

## Possible extensions

- Swap the offline eval set for a larger, harder-negative-mined set once
  the corpus grows past a handful of documents.
- Add response caching keyed on (question, filters) to cut duplicate
  Gemini calls during iterative agent use.
- Persist Chroma to disk (`CHROMA_PERSIST_DIR`) and add an incremental
  `PUT /documents/{doc_id}` for updating a single document without a full
  re-ingest.

## License

MIT — see `LICENSE`.
