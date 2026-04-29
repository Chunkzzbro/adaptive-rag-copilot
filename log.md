# Change Log

---

## 2026-04-28 — Project Initialization

### Added
- Git repository initialized
- Full folder structure created: ingestion/, retrieval/, generation/, evaluation/, agent/, api/, ui/, config/, data/, tests/, logs/
- CLAUDE.md — Claude working instructions, architecture, coding standards, git protocol, testing protocol
- project_state.md — Phase-by-phase task checklist
- project.md — Finalized project specification
- log.md — This file
- requirements.txt — All dependencies pinned
- .env.example — Required environment variables
- .gitignore — Python + env + data exclusions
- config/settings.py — Pydantic settings with all config values
- All module stub files with class/method signatures

### Notes
- Build order: Phase 1 (Foundation) → Phase 2 (Intelligence) → Phase 3 (Control) → Phase 4 (API+UI) → Phase 5 (Eval+README)
- Do not start Phase 2 until Phase 1 tests pass
- Git commits require explicit user approval before running

---

## 2026-04-28 — Phase 1: Foundation Implementation

### Added
- `ingestion/loader.py` — implemented `_load_pdf` (pdfplumber, page-by-page) and `_load_text` (utf-8)
- `ingestion/chunker.py` — implemented `SemanticChunker`: sentence-boundary regex split, merge-to-target with overlap carry
- `ingestion/embedder.py` — implemented OpenAI batch embedding, Qdrant collection auto-creation, UUID5 point IDs
- `retrieval/dense.py` — implemented Qdrant cosine similarity search
- `generation/generator.py` — implemented context builder and Claude API call with ephemeral prompt caching on system prompt
- `generation/guardrails.py` — implemented stop-word-filtered token overlap check (threshold 0.3)
- `evaluation/confidence.py` — implemented mean chunk score + top chunk similarity, sigmoid normalization for logits
- `evaluation/metrics.py` — implemented RAGAS evaluation (faithfulness, answer_relevancy, context_precision)
- `evaluation/runner.py` — implemented benchmark table printer
- `config/logging_config.py` — structlog JSON renderer setup
- `pipeline.py` — Phase 1 orchestrator wiring ingest + query path end-to-end
- `data/documents/ai_fundamentals.txt` — sample document (9 sections covering core AI/RAG topics)
- `data/test_set/test_set.json` — 15 Q&A pairs with ground truth (factual, analytical, comparative)
- `pytest.ini` — test runner configuration

### Notes
- User must: (1) copy .env.example → .env and fill API keys, (2) start Qdrant via Docker before running
- Prompt caching on system prompt reduces cost on repeated queries within the same session
- Confidence scorer uses Qdrant cosine scores (0-1) for Phase 1; will use cross-encoder logits from Phase 2

---

## 2026-04-29 — Phase 5: Evaluation + README

### Added
- `README.md` — portfolio-quality README covering:
  - Hero / objective ("AI systems engineering, not LLM usage")
  - Architecture (ingestion + query pipelines as ASCII diagrams)
  - Quick-start (5-minute setup) + run instructions for both backends
  - Retrieval strategies table (when each wins, mechanism)
  - Confidence gate explanation
  - Engineering decisions table (12 choices vs alternatives, with rationale)
  - **Failure cases observed during real usage** (8 distinct symptoms, each with root cause and fix) — this is the headline section, written from first-hand experience during Phase 4 debugging
  - Observability examples (sample structlog JSON, /metrics output)
  - Smoke-test benchmark table (Phase 3 pipeline, 4 representative queries)
  - Project structure
  - Known limitations (cross-encoder is factoid-trained, Mistral 7B is poor at query rewriting, etc.)
  - Future work
  - Stack table (local vs production)

### Notes
- RAGAS full evaluation run deferred: requires Anthropic/OpenAI API key for the judge model; `evaluation/runner.py` is wired and ready, one command produces the table once a key is provided
- README written to be readable cold by a hiring manager — explicit "what this demonstrates" bullets at the top, failure-case section showing the system's edge handling, honest limitations rather than glossing
- The sample document used in the smoke benchmark is the in-repo `data/documents/ai_fundamentals.txt` (gitignored from the user's actual data), 9 sections covering core AI/RAG topics — sufficient for demonstrating routing, agent retry, and out-of-domain rejection without needing a corpus

---

## 2026-04-29 — Phase 4: Bug Fixes from Real-World Use

After deploying the API + UI and running queries against actual user PDFs (a 7-page
job description and a 91-page project report), several real-world failure modes
surfaced. Each fix below was driven by a specific observed failure.

### Changed
- `ingestion/chunker.py` — hard-split threshold tightened from `2× target_tokens` to `1× target_tokens`. **Why:** dense PDF content (tables, code blocks, math, URLs) tokenizes 2-3× higher than our `words / 0.75` estimate, so a "400-token" chunk could become 1500+ tokens for the embedding model. The old 2× cap let oversized chunks slip through and overflow `nomic-embed-text`'s 2048-token Ollama context.
- `ingestion/embedder.py` — defensive 3000-char cap (`_MAX_EMBED_CHARS`) applied per-text in `_embed_batch` and `embed_query`. Belt-and-suspenders for the chunker fix above.
- `ingestion/metadata_extractor.py` — defensive 6000-char cap (`_MAX_CHUNK_CHARS`) before formatting `METADATA_EXTRACTION_PROMPT`. Same rationale, different LLM (Mistral 7B has a 4096-token Ollama default).
- `pipeline.py` — `Phase3Pipeline.ingest(extract_metadata: bool = True)`. Metadata extraction is only used by structured retrieval and dominates ingestion latency on local Mistral (~5s/chunk). Skipping it makes large-doc ingestion practical.
- `pipeline.py` — `Phase3Pipeline.__init__` auto-loads the saved BM25 pickle on startup if it exists, so hybrid/structured queries work after server restarts without requiring re-ingestion.
- `pipeline.py` — give-up branch now surfaces `agent_result.chunks` (the last-attempt chunks) as `sources`. **Why:** when the agent gave up, the UI showed zero sources and users had no way to inspect what was retrieved — making it impossible to distinguish "PDF extraction failed" from "cross-encoder rejected relevant chunks". With chunks visible, users can verify the data is indexed correctly.
- `agent/loop.py` — `AgentLoop.run()` now tracks `last_chunks` across iterations and returns them in `AgentResult.chunks` when giving up (was `[]`).
- `retrieval/structured.py` — `_extract_entities` filters out a frozenset of common sentence-initial capitalized words (`What`, `Who`, `Tell`, `Give`, `Define`, etc.). **Why:** without this, queries like "What is the role?" yielded `entities=["What"]`, which either matched nothing (fell back to dense — fine) or worse, matched garbage chunks where Mistral's metadata extraction had stored "What" as an "entity" of a chunk during ingestion (narrowing search to a wrong chunk).
- `api/main.py` — `/ingest` accepts `extract_metadata: bool = Form(True)` form field; `UPLOAD_DIR` is created defensively in the endpoint (not just lifespan), so the test client (which skips lifespan) doesn't need special setup
- `ui/app.py` — sidebar checkbox "Extract metadata via LLM" (default off — fast path); query error display now surfaces the response body's `detail` instead of just the status line, so users see what actually went wrong
- `.gitignore` — added `data/qdrant/`, `data/uploads/` (runtime artifacts)

### Added
- `tests/test_ingestion.py` — `test_oversized_unbroken_text_is_hard_split` — locks the chunker contract that no chunk exceeds `target_tokens + overlap_tokens` even for a 2000-word block with no sentence punctuation
- `tests/test_phase2.py` — `test_question_words_are_not_entities` and `test_real_entities_survive_alongside_question_words` — locks the question-word filter behavior
- `tests/test_phase3.py` — `test_reranker_is_called_per_iteration_when_provided`, `test_reranker_skipped_when_chunks_empty` — locks the reranker-inside-loop integration
- `tests/test_phase4.py` — `test_ingest_with_metadata_disabled` — verifies the `extract_metadata=false` form param flows through

### Test Results
- **75/75 passing** (no regressions; 4 new tests added across the fix wave)

### Real-World Issues Caught and Fixed
| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | `Ingest failed: 500 — input length exceeds context length` on a 91-page PDF | Chunker hard-split at 2× target_tokens let dense PDF chunks reach embedder at 1500+ real tokens | Tightened to 1× + defensive char cap in embedder |
| 2 | Same error after retry | Metadata extractor crashing on long chunk text | Defensive char cap in metadata extractor |
| 3 | Agent gave up; UI showed empty sources; user had no debug visibility | `AgentLoop` wiped chunks on give-up; pipeline returned `sources: []` | Track + surface last-attempt chunks on give-up |
| 4 | Hybrid/structured queries failed with `BM25 index not loaded` after server restart | Sparse retriever needs explicit `load_index()` call on init | Auto-load saved BM25 pickle in `Phase3Pipeline.__init__` |
| 5 | Structured retrieval narrowed to wrong chunks for queries like "What is the role?" | `_extract_entities` treated "What" as a real entity due to capitalisation | Stop-word filter on capitalized terms |
| 6 | Streamlit showed only `"500 Server Error"` with no detail | UI used `r.raise_for_status()` which strips response body | Show `r.json()["detail"]` instead |

### Notes
- The cross-encoder (`ms-marco-MiniLM-L-6-v2`) is trained on MS MARCO factoid retrieval and scores summary-style queries (e.g. "tell me about the role", "give me a rundown") near zero. This is a model-level limitation, not a bug. Workaround: use specific factoid phrasing, or force a strategy via the UI dropdown to bypass the confidence gate.
- Local query rewriting via Mistral 7B is poor — observed rewrites like *"Detail the characteristics and duties associated with a Specific Job Role (please specify the job role in your response)"* actively make queries worse. Phase 5 README will note this and recommend Claude Haiku for the utility-model role in production.

---

## 2026-04-29 — Phase 4: API + UI

### Added
- `api/metrics.py` — `MetricsTracker`: thread-safe in-memory list of query records; `summary()` computes total / avg-confidence / avg-latency / avg-retries / strategy breakdown / low-confidence-rate / grounded-rate / gave-up-rate
- `api/main.py` — full FastAPI implementation:
  - `/health` returns active backend, chat model, embedding model, Qdrant mode
  - `/ingest` accepts PDF/TXT upload, validates extension, saves to `data/uploads/`, calls `Phase3Pipeline.ingest()`
  - `/query` accepts query + optional strategy override, calls pipeline, records to MetricsTracker
  - `/metrics` returns aggregated MetricsSummary
  - Lifespan context manager loads `Phase3Pipeline` and `MetricsTracker` once at startup; dependency-injected via `Depends` so tests can override
- `ui/app.py` — fully wired Streamlit dashboard:
  - Sidebar: strategy override, file uploader (POST /ingest), backend health caption
  - Main: query input, top-line metrics (strategy, confidence, latency, retries), status chips (grounded / agent-success / rewritten), answer panel, expandable sources
  - System Metrics expander: total / avg / rates + strategy breakdown bar chart
- `tests/test_phase4.py` — 15 new tests covering all 4 endpoints (TestClient with dependency overrides + fake pipeline) plus MetricsTracker unit tests

### Changed
- `api/models.py` — `QueryResponse` adds `gave_up` and `final_query` fields (matching Phase3Pipeline output); `MetricsSummary` adds `avg_retry_count`, `grounded_rate`, `gave_up_rate`; `QueryRequest.strategy` typed as `Literal["rag", "hybrid", "structured"]` for validation; new `HealthResponse` model
- `pipeline.py` — `Phase3Pipeline.query(strategy_override=)` supports forced one-shot strategy: bypasses classifier + agent retry, runs retrieve → rerank → generate directly. New `_query_direct` helper
- `.gitignore` — adds `data/qdrant/` and `data/uploads/` (runtime-only artifacts)

### Test Results

#### Unit Tests — `pytest tests/ -v`
- **71/71 passed** (0 failures)
- Phase 1: 24, Phase 2: 21, Phase 3: 11, Phase 4: 15 — no regressions
- Phase 4 tests use FastAPI `TestClient` with `dependency_overrides` to inject a `_FakePipeline` — tests don't load cross-encoder, don't hit Ollama, don't touch Qdrant

#### End-to-End API Smoke Test
Started `uvicorn api.main:app --port 8765`, lifespan completed in ~48s (loaded Phase3Pipeline = embedder + Qdrant + cross-encoder + sparse + reranker)

| Endpoint | Method | Result |
|---|---|---|
| `/health` | GET | `{status: ok, llm_backend: ollama, chat_model: mistral:7b, embedding_model: nomic-embed-text, qdrant_mode: local}` |
| `/metrics` (empty) | GET | `total_queries: 0`, all rates 0.0 |
| `/query` (forced rag) | POST | Coherent RAG answer about retrieval-augmented generation; latency 20.9s; confidence 0.595 |
| `/metrics` (after 1) | GET | `total_queries: 1, avg_confidence: 0.595, avg_latency_ms: 20952.4, strategy_breakdown: {rag:1}, low_confidence_rate: 1.0, grounded_rate: 1.0` |

### Notes
- Strategy override (`request.strategy`) bypasses both QueryRouter classifier AND AgentLoop retry — single-shot direct retrieval. This is the expected behavior for "force this specific strategy" testing
- The forced-rag query returned confidence 0.595 (just below the 0.6 gate), which would have triggered the agent loop in auto mode; with override, the system honestly returns the result and the metrics expose it as low_confidence_rate=1.0
- Lifespan startup is slow (~48s) because Phase3Pipeline initializes both Qdrant client and cross-encoder model. This is one-time at server boot, not per-request
- UI talks to API at `http://localhost:8000` — user starts both: `uvicorn api.main:app` then `streamlit run ui/app.py`

---

## 2026-04-29 — Phase 3: Control Layer

### Added
- `pipeline.py` — `Phase3Pipeline`: orchestrates router → agent loop → generator → guardrail; ingest builds Qdrant + BM25 + metadata SQLite in one pass
- `tests/test_phase3.py` — 11 new unit tests:
  - QueryRouter dispatch (entity/analytical/general → correct retriever)
  - AgentLoop: high-confidence first-try, low-confidence retry-and-succeed, persistent low-confidence give-up, no-rewrite-on-final-attempt, borderline-threshold success, reranker-called-per-iteration, reranker-skipped-when-empty, strategy-recorded-on-give-up
- `smoke_test_phase3.py` — end-to-end exercise of all 3 strategies + agent retry + give-up paths

### Changed
- `agent/loop.py` — `AgentResult` now includes `strategy` and `confidence` fields (previously only had chunks/final_query/retry_count/gave_up); `AgentLoop.__init__` accepts an optional `reranker`
- `agent/loop.py` — **architectural fix:** reranker now runs **inside** each agent-loop iteration (route → rerank → score), not after the loop. This makes confidence scoring consistent across strategies — RRF fusion scores (~0.03 range) are not comparable to Qdrant cosine scores (~0.6 range), so without per-iteration reranking, hybrid queries got falsely-low confidence and triggered unnecessary retries. With cross-encoder logits, all strategies score on the same scale.
- `pipeline.py` — `Phase3Pipeline` passes reranker into AgentLoop; removed duplicate post-loop rerank call

### Audit Notes (already-complete stubs reviewed and validated)
- `retrieval/classifier.py` — rule-based classifier was complete in Phase 1 stub: ENTITY_SIGNALS regex (`what is`, `who is`, `define`, `definition of`, `meaning of`) → structured; ANALYTICAL_SIGNALS (`compare`, `relationship`, `difference`, `how does`, `why does`, `analyze`, `summarize`, `explain`) → hybrid; short queries (≤6 tokens) → hybrid; else → rag
- `retrieval/router.py` — dispatches to {rag: dense, hybrid: hybrid, structured: structured} based on classifier output
- `agent/loop.py` core retry logic — verified semantics: `while retry_count <= max_agent_retries` runs 3 attempts when max=2 (initial + 2 retries); rewriting suppressed on final attempt to avoid wasted LLM calls
- `evaluation/confidence.py` — `_normalize` handles both [0,1] cosine scores and out-of-range cross-encoder logits (sigmoid)

### Test Results

#### Unit Tests — `pytest tests/ -v`
- **56/56 passed** (0 failures)
- Phase 1: 24/24, Phase 2: 21/21, Phase 3: 11/11 — no regressions

#### End-to-End Smoke Test — `python smoke_test_phase3.py`

Document ingested: 5 chunks → Qdrant (768-dim) + BM25 pickle + metadata SQLite (5 rows extracted via `mistral:7b`)

| # | Query | Strategy | Retries | Confidence | Grounded | Latency | Notes |
|---|---|---|---|---|---|---|---|
| 1 | What is retrieval-augmented generation? | structured | 0 | 0.770 | ✓ | 20.6s | entity-lookup signal → structured retriever |
| 2 | Compare semantic chunking with fixed-size chunking | hybrid | 0 | 0.684 | ✓ | 21.5s | analytical signal → hybrid; cross-encoder rerank fixes prior 0.032 false-low |
| 3 | Large language models can suffer from hallucination... | rag → hybrid | 3 (gave up) | 0.008 | ✗ | 35.0s | cross-encoder honestly low — no hallucination content; agent rewrote twice, gave up |
| 4 | What is the population of Mars in 2070? | structured → rag | 3 (gave up) | 0.0 | ✗ | 27.8s | out-of-domain query; cross-encoder = 0.0; correct rejection |

**Backend:** `LLM_BACKEND=ollama / mistral:7b`, `EMBEDDING_BACKEND=ollama / nomic-embed-text`

### Notes
- Architectural validation: Q2 (hybrid) went from confidence=0.032 (pre-fix, RRF scores treated as confidence) to confidence=0.684 (post-fix, cross-encoder logits) — single-iteration success instead of unnecessary retry
- Q3 demonstrates **honest failure**: cross-encoder finds no exact match for hallucination content, agent retries with rewrites, gives up. This is more correct than Phase 1's behaviour where raw cosine scores produced false confidence on tangentially-related chunks
- Q4 demonstrates **out-of-domain rejection**: agent loop correctly returns FALLBACK_RESPONSE; the cross-encoder gives 0.0 even after rewrites
- Routing dynamism: agent loop's rewrites can change classifier-assigned strategy across attempts (Q3 went rag → rag → hybrid as queries were rewritten)
- Phase 3 implementation complete; RAGAS benchmark deferred to Phase 5 (needs API key for judge)

---

## 2026-04-28 — Phase 2: Intelligence

### Added
- `retrieval/sparse.py` — `SparseRetriever`: `build_index` (BM25Okapi on tokenized chunks), `save_index` / `load_index` (pickle to `data/bm25_index.pkl`), `_search` (BM25 scores → sort → `RetrievedChunk` list; zero-score results excluded)
- `retrieval/hybrid.py` — `HybridRetriever._reciprocal_rank_fusion`: standard RRF (score = Σ 1/(k+rank+1), k=60); deduplicates by chunk_id, overlap chunks score higher than single-list hits
- `ingestion/metadata_extractor.py` — `store()` (sqlite-utils upsert to `chunks` table with JSON-serialised lists); `_parse_response()` (regex JSON extraction + fallback to default `ChunkMetadata` on parse error)
- `retrieval/structured.py` — `_extract_entities()` (regex: quoted phrases + capitalized words, no LLM call); `_filter_by_metadata()` (SQLite LIKE query on entities + keywords columns; graceful fallback if DB missing); `_vector_search_on_candidates()` (Qdrant `query_points` with `MatchAny` filter on candidate IDs, falls back to unfiltered if no candidates)
- `ingestion/embedder.py` — `embed_and_store(contextual=False)`: optional contextual retrieval mode; calls utility LLM to prepend a one-sentence context summary to each chunk text before embedding
- `pipeline.py` — `Phase2Pipeline`: wires embedder → dense + sparse + hybrid + structured + reranker + metadata extractor; `ingest()` builds BM25 index and extracts/stores metadata in one pass; `query(strategy=)` dispatches to hybrid/structured/rag, optionally reranks
- `tests/test_phase2.py` — 21 new unit tests (BM25 build/search/edge-cases, RRF formula/dedup/overlap/empty-list, metadata parse, entity extraction)

### Notes
- `CrossEncoderReranker` was already fully implemented in the stub — no changes needed
- Contextual retrieval is opt-in (`contextual=True` at ingest time) — adds one LLM call per chunk, skip for dev speed
- RAGAS benchmark (RAG vs Hybrid vs Structured) deferred until Phase 2 end-to-end smoke test runs successfully
- BM25 index is `.pkl` (gitignored), rebuilt on each ingest run

### Test Results
- **45/45 passed** (0 failures)
- Phase 1 tests: 24/24 still green — no regressions
- Phase 2 new tests: 21/21 (BM25: 6, RRF: 7, MetadataExtractor: 4, StructuredEntityExtraction: 4)

---

## 2026-04-28 — Phase 1: Smoke Test + Bug Fixes

### Added
- `smoke_test.py` — end-to-end smoke test script: ingests `ai_fundamentals.txt`, runs 3 queries, prints confidence / grounded / latency / answer preview

### Changed
- `config/settings.py` — added `QDRANT_MODE` (default: `local`) and `QDRANT_LOCAL_PATH` (default: `data/qdrant`) to support file-based Qdrant without Docker
- `ingestion/embedder.py` — `QdrantClient` now uses `path=` when `QDRANT_MODE=local`, `url=` when `remote`
- `retrieval/dense.py` — three fixes:
  1. `QdrantClient` init accepts optional `qdrant_client` param to reuse an existing instance (required in local mode — portalocker only allows one file lock per process)
  2. `qdrant.search()` → `qdrant.query_points()` (qdrant-client 1.17.1 removed the old method)
  3. Added `page: int = 0` field to `RetrievedChunk` and extracted it from payload — `generator.py` referenced `c.page` but the dataclass was missing the field
- `pipeline.py` — passes `embedder.qdrant` to `DenseRetriever` to share the single client instance
- `.env` + `.env.example` — Qdrant section updated to `QDRANT_MODE=local` default; Docker URL commented out

### Test Results

#### Unit Tests — `pytest tests/ -v`
- **24/24 passed** (0 failures, 1 unrelated warning: `asyncio_mode` config key)
- `tests/test_evaluation.py` — 3/3 (ConfidenceScorer: empty chunks, range, high-score)
- `tests/test_generation.py` — 7/7 (GuardrailChecker: grounded/ungrounded/empty; Prompts: context/system/fallback)
- `tests/test_ingestion.py` — 7/7 (DocumentLoader: txt/unsupported/missing/directory; SemanticChunker: returns chunks/unique IDs/preserves source)
- `tests/test_retrieval.py` — 7/7 (QueryClassifier: entity/definition/analytical/short/general/reason/confidence-range)

#### End-to-End Smoke Test — `python smoke_test.py`
Document ingested: `data/documents/ai_fundamentals.txt` → **5 chunks** stored in Qdrant local (768-dim, nomic-embed-text)

| Query | Confidence | Grounded | Latency (ms) | Notes |
|---|---|---|---|---|
| What is retrieval-augmented generation? | 0.602 | ✓ | 12,765 | Just above threshold (0.6) |
| How does semantic chunking preserve sentence boundaries? | 0.698 | ✓ | 8,508 | Strong semantic match |
| What are the main components of a RAG pipeline? | 0.513 | ✓ | 6,034 | Below threshold — confidence gate will trigger retry in Phase 3 |

**Backend used:** `LLM_BACKEND=ollama`, `mistral:7b`, `EMBEDDING_BACKEND=ollama`, `nomic-embed-text`

### Notes
- Query 3 confidence (0.513) is intentionally below the 0.6 threshold — this is the Phase 3 AgentLoop trigger case working as designed
- Latency 6–13s is expected for Mistral 7B on CPU; Phase 4 demo will use Claude API (sub-2s)
- RAGAS baseline score deferred: requires `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` for the RAGAS judge model; will record alongside Phase 2 benchmarks
- Phase 1 complete — all tasks checked off, no blocking issues

---

## 2026-04-28 — Dual Backend Support (Ollama + Claude/OpenAI)

### Changed
- `config/settings.py` — added `LLM_BACKEND`, `EMBEDDING_BACKEND` env vars; Ollama settings (base URL, model names, embed dim); `active_*` properties so modules never hardcode model names; made API keys optional (default "")
- `generation/generator.py` — removed hardcoded Anthropic client from `__init__`; added `_call_anthropic()` (Claude + prompt caching) and `_call_ollama()` (OpenAI-compatible); dispatches on `settings.llm_backend`
- `ingestion/embedder.py` — detects backend in `__init__`, configures OpenAI SDK with either OpenAI or Ollama base URL; uses `settings.active_embedding_model` and `settings.active_embedding_dim`
- `ingestion/metadata_extractor.py` — removed hardcoded Anthropic client; added `_call_anthropic()` and `_call_ollama()` for metadata extraction
- `agent/loop.py` — removed hardcoded Anthropic client; query rewriting now dispatches on `settings.llm_backend`
- `.env.example` — rewritten with default local (Ollama) config; API keys commented out as optional
- `CLAUDE.md` — updated model assignment rules for dual-backend system
- `project.md` — updated tech stack table to show dev vs production columns

### Notes
- Default is fully local: `LLM_BACKEND=ollama`, `EMBEDDING_BACKEND=ollama` — no API keys needed to develop
- Switch to `LLM_BACKEND=claude` only for final benchmarks and demo
- Ollama uses OpenAI-compatible API (`/v1`) so no new SDK dependency was needed
- Note: switching embedding backend changes vector dim (768 vs 1536) — Qdrant collection must be recreated if switching mid-project

---
