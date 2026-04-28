# Adaptive Knowledge Copilot — Claude Instructions

## Project Overview

Build a production-grade Adaptive AI Knowledge System that demonstrates AI systems engineering,
not just LLM usage. The system answers questions over documents using multiple retrieval
strategies, makes decisions about which strategy to use, scores confidence, and produces
measurable evaluation results comparing all strategies.

Single-line objective:
> A RAG system that selects retrieval strategy at query-time, scores answer confidence, and
> exposes evaluation metrics — engineered to demonstrate production AI systems thinking.

---

## Architecture

### Ingestion Pipeline
```
PDF/Text
  → pdfplumber extraction
  → SemanticChunker (~400 tokens, 50 overlap)
  → Embedder → Qdrant (dense vectors)
  → BM25Indexer (sparse)
  → Claude metadata extraction → SQLite (entities, section_type, keywords)
```

### Query Pipeline
```
User Query
  → QueryClassifier (rule-based: factual | analytical | entity-lookup)
  → Route: RAG | Structured | Hybrid
  → CrossEncoderReranker (top-10 → top-5)
  → ConfidenceGate (threshold: 0.6)
      [Low] → AgentLoop: query rewrite → retry (max 2)
      [High] → Claude Generation (grounding prompt + prompt caching)
  → GuardrailChecker (answer grounded in retrieved context?)
  → Response {answer, sources, strategy, confidence, latency_ms, retry_count}
```

---

## Tech Stack

| Component       | Tool                                                        |
|-----------------|-------------------------------------------------------------|
| Vector DB       | Qdrant (Docker)                                             |
| Sparse search   | rank_bm25                                                   |
| Embeddings      | nomic-embed-text via Ollama (default) / text-embedding-3-small (OpenAI) |
| Re-ranker       | cross-encoder/ms-marco-MiniLM-L-6-v2                       |
| Metadata store  | SQLite + sqlite-utils                                       |
| LLM (generation)| gemma2:9b via Ollama (default) / claude-sonnet-4-6 (API)   |
| LLM (utility)   | gemma2:9b via Ollama (default) / claude-haiku-4-5 (API)    |
| Evaluation      | RAGAS                                                       |
| Logging         | structlog (structured JSON)                                 |
| API             | FastAPI + Pydantic v2                                       |
| UI              | Streamlit                                                   |
| Testing         | pytest + pytest-asyncio                                     |

---

## Project Phases

### Phase 1 — Foundation
- Loader (PDF + text)
- SemanticChunker
- Embedder → Qdrant
- Baseline RAG (vector search → Claude generation)
- Test set: 25 Q&A pairs
- RAGAS baseline score

### Phase 2 — Intelligence
- BM25 sparse index
- Hybrid search (RRF fusion)
- CrossEncoder re-ranker
- Contextual retrieval (Claude prepends chunk context before embedding)
- Claude metadata extraction → SQLite
- Structured retrieval (metadata filter + vector search)
- RAGAS benchmark: RAG vs Hybrid vs Structured

### Phase 3 — Control Layer
- QueryClassifier (rule-based routing)
- ConfidenceScorer
- GuardrailChecker
- AgentLoop (query rewrite + retry, max 2)
- Final benchmark table

### Phase 4 — API + UI
- FastAPI endpoints: /ingest, /query, /metrics, /health
- Pydantic response models
- Streamlit dashboard (strategy used, confidence, sources, latency)

### Phase 5 — Evaluation + README
- Full RAGAS evaluation run across all strategies
- Benchmark comparison table
- README: architecture, decisions, trade-offs, failure cases, known limitations

---

## Coding Standards

- All config values live in `config/settings.py` — no hardcoded strings, numbers, or URLs
- Pydantic v2 models for all inputs/outputs and internal data structures
- Type hints on every function signature
- Structured JSON logging via structlog on every major operation
- No LangChain for core retrieval logic — write BM25 fusion and re-ranking explicitly
- Unit tests for all retrieval components before marking a phase complete

---

## Git Commit Protocol

After completing each phase or significant sub-task, Claude will:

1. Summarize what was built/changed
2. Propose a commit message using Conventional Commits format:
   ```
   feat(phase-name): short description of what was added
   ```
   Examples:
   - `feat(ingestion): add semantic chunker with 400-token target`
   - `feat(retrieval): implement BM25 + RRF hybrid search`
   - `fix(confidence): handle edge case when no chunks retrieved`
3. **Wait for explicit user approval before running git commit**
4. Stage only relevant files — never `git add -A` blindly
5. Never use `--no-verify`, `--force`, or amend published commits

---

## Testing Protocol

After each phase:
1. Run `pytest tests/ -v` and report results
2. Fix all failures before proceeding to the next phase
3. Do not mark a phase complete until all tests pass
4. Note test coverage gaps in log.md

---

## Log Protocol

After every meaningful change, append to `log.md`:
```
## YYYY-MM-DD — Phase N: <Phase Name>
### Added
- ...
### Changed
- ...
### Notes
- ...
```

---

## Model Assignment Rules

### Backend Switching (via `.env`)

Two env vars control everything:
- `LLM_BACKEND=ollama` → all LLM calls use local Ollama (free, for dev/testing)
- `LLM_BACKEND=claude` → all LLM calls use Anthropic API (for final benchmarks + demo)
- `EMBEDDING_BACKEND=ollama` → embeddings via nomic-embed-text locally (768 dim)
- `EMBEDDING_BACKEND=openai` → embeddings via text-embedding-3-small (1536 dim)

**Default is fully local (ollama + ollama) — no API keys needed to develop.**

### Inside the Application

| Task | Ollama backend | Claude backend | Setting |
|---|---|---|---|
| Answer generation | `gemma2:9b` | `claude-sonnet-4-6` | `settings.active_chat_model` |
| Metadata extraction | `gemma2:9b` | `claude-haiku-4-5-20251001` | `settings.active_utility_model` |
| Query rewriting (agent) | `gemma2:9b` | `claude-haiku-4-5-20251001` | `settings.active_utility_model` |
| Embeddings | `nomic-embed-text` | `text-embedding-3-small` | `settings.active_embedding_model` |

Never hardcode model names in module code — always use `settings.active_*` properties.

### Claude Code Session Model (for coding work)

| Task | Model |
|---|---|
| Standard implementation (Phases 1–2, 4) | Sonnet 4.6 (default) |
| Complex logic: agent loop, RRF fusion, confidence scoring (Phase 3) | Switch to Opus 4.7 |
| Writing the README (Phase 5) | Switch to Opus 4.7 |
| Simple config edits, boilerplate fixes | Haiku 4.5 |

Claude will say "switch to Opus for this" before tackling Phase 3 and Phase 5 tasks.

---

## Key Engineering Decisions

Document each of these in the README with "why this over alternatives":

1. **Semantic chunking** over fixed-size: preserves sentence boundaries
2. **Hybrid search (RRF)**: BM25 handles exact terms, dense handles semantics
3. **Cross-encoder re-ranker**: more accurate than bi-encoder, acceptable latency cost
4. **Rule-based classifier**: transparent, debuggable, no extra LLM call
5. **Confidence gate at 0.6**: tunable, fail-safe over hallucination
6. **Prompt caching**: reduces cost on repeated context passages
7. **Contextual retrieval**: chunk context summary prepended before embedding

---

## Failure Cases to Implement and Demo

1. Out-of-domain query → confidence gate triggers → returns "Insufficient context"
2. Ambiguous query → agent retry → query decomposition
3. Exact-term lookup → BM25 outperforms dense → hybrid wins
4. Broad analytical query → dense embedding wins → routing decides correctly

---

## Environment Variables

Defined in `.env` (never committed). See `.env.example` for required keys:
- `ANTHROPIC_API_KEY`
- `OPENAI_API_KEY`
- `QDRANT_URL`
- `QDRANT_COLLECTION_NAME`
- `SQLITE_DB_PATH`
- `LOG_LEVEL`
- `CONFIDENCE_THRESHOLD`
- `TOP_K_RETRIEVE`
- `TOP_K_RERANK`
