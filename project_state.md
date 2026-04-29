# Project State

## Current Phase
**Phase 5 — Evaluation + README** (In Progress)

---

## Phase 1: Foundation
- [x] Git repository initialized
- [x] Folder structure + all stub files created
- [x] requirements.txt finalized
- [x] .env.example created
- [x] config/settings.py complete
- [x] ingestion/loader.py — PDF + text loading
- [x] ingestion/chunker.py — semantic chunker (~400 tokens)
- [x] ingestion/embedder.py — embed + store to Qdrant
- [x] Qdrant running — file-based local mode (no Docker needed)
- [x] retrieval/dense.py — vector search
- [x] generation/prompts.py — prompt templates
- [x] generation/generator.py — baseline RAG generation (Claude) with prompt caching
- [x] generation/guardrails.py — answer grounding check
- [x] evaluation/confidence.py — confidence scorer
- [x] evaluation/metrics.py — RAGAS evaluator
- [x] evaluation/runner.py — benchmark runner + table printer
- [x] pipeline.py — Phase 1 orchestrator
- [x] config/logging_config.py — structlog setup
- [x] data/documents/ai_fundamentals.txt — sample document (9 topics, ~1500 words)
- [x] data/test_set/test_set.json — 15 Q&A pairs with ground truth
- [x] .env file configured (LLM_BACKEND=ollama, mistral:7b, nomic-embed-text, QDRANT_MODE=local)
- [x] tests/test_ingestion.py — 7/7 passing
- [x] tests/test_retrieval.py — 7/7 passing
- [x] tests/test_generation.py — 7/7 passing
- [x] tests/test_evaluation.py — 3/3 passing
- [x] Phase 1 end-to-end smoke test — 3/3 queries, all grounded, confidence gate verified
- [ ] RAGAS baseline score — deferred to Phase 2 (requires API key for judge model)
- [ ] Phase 1 committed (with user approval)

---

## Phase 2: Intelligence
- [x] retrieval/sparse.py — BM25 index (build, save, load, search)
- [x] retrieval/hybrid.py — RRF fusion (dense + BM25, k=60)
- [x] retrieval/reranker.py — cross-encoder re-ranker (was complete in stub)
- [x] ingestion/embedder.py updated — contextual retrieval (opt-in, LLM context prepend)
- [x] ingestion/metadata_extractor.py — store() + _parse_response() implemented
- [x] retrieval/structured.py — SQLite filter + Qdrant MatchAny vector search
- [x] pipeline.py — Phase2Pipeline wiring all components
- [ ] RAGAS benchmark: RAG vs Hybrid vs Structured comparison table
- [x] Phase 2 tests passing — 45/45 (21 new Phase 2 tests)
- [ ] Phase 2 committed (with user approval)

---

## Phase 3: Control Layer
- [x] retrieval/classifier.py — rule-based query classifier (entity / analytical / general signals)
- [x] retrieval/router.py — routes classifier output to dense / hybrid / structured retrievers
- [x] agent/loop.py — query rewrite + retry loop (max 2 retries → 3 total attempts); reranker runs inside each iteration
- [x] pipeline.py — Phase3Pipeline orchestrates router → agent loop → generation → guardrail
- [x] Reranker moved inside agent loop for cross-strategy confidence comparability (architectural fix)
- [ ] Final benchmark table (all strategies, all metrics) — deferred to Phase 5 (needs API judge)
- [x] Phase 3 tests passing — 56/56 (11 new Phase 3 tests)
- [x] End-to-end smoke test verified all paths (success / retry-then-succeed / give-up)
- [ ] Phase 3 committed (with user approval)

---

## Phase 4: API + UI
- [x] api/models.py — Pydantic v2 models for all req/resp + Literal strategy validation
- [x] api/main.py — FastAPI with lifespan + dependency injection: /ingest, /query, /metrics, /health
- [x] api/metrics.py — thread-safe MetricsTracker + summary calculation
- [x] ui/app.py — Streamlit dashboard with strategy override, ingestion, top-line metrics, sources, /metrics panel
- [x] Strategy override on Phase3Pipeline.query() — direct one-shot path bypassing router + agent loop
- [x] Phase 4 tests passing — 71/71 (15 new Phase 4 tests)
- [x] End-to-end API smoke test — lifespan startup, /health, /query (real Mistral generation), /metrics aggregation verified
- [ ] Phase 4 committed (with user approval)

---

## Phase 5: Evaluation + README
- [ ] Full RAGAS evaluation run — deferred (requires API key for judge model; runner ready)
- [x] Smoke-test benchmark table captured (4 representative queries × Phase 3 pipeline) — recorded in README + log.md
- [x] README.md — architecture, decisions, observed failure cases with root causes, limitations, future work
- [ ] Phase 5 committed (with user approval)
- [ ] GitHub remote set + initial push

---

## Completed Phases
- **Phase 1 — Foundation** (2026-04-28) — 24/24 tests passing, smoke test verified end-to-end
- **Phase 2 — Intelligence** (2026-04-28) — 45/45 tests passing (BM25, RRF, structured, reranker, contextual)
- **Phase 3 — Control Layer** (2026-04-29) — 56/56 tests passing, all 4 query paths verified (success / retry-success / out-of-domain rejection / honest give-up)
- **Phase 4 — API + UI** (2026-04-29) — 71/71 tests passing, all 4 endpoints + Streamlit dashboard verified end-to-end with real Phase3Pipeline

---

## Last Updated
2026-04-29 — Phase 4 complete, pending commit
