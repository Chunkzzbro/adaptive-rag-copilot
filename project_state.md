# Project State

## Current Phase
**Phase 2 — Intelligence** (Up Next)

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
- [ ] retrieval/sparse.py — BM25 index
- [ ] retrieval/hybrid.py — RRF fusion (dense + BM25)
- [ ] retrieval/reranker.py — cross-encoder re-ranker
- [ ] ingestion/embedder.py updated — contextual retrieval (Claude context prepend)
- [ ] ingestion/metadata_extractor.py — Claude metadata extraction
- [ ] retrieval/structured.py — SQLite filter + vector search
- [ ] RAGAS benchmark: RAG vs Hybrid vs Structured comparison table
- [ ] Phase 2 tests passing
- [ ] Phase 2 committed (with user approval)

---

## Phase 3: Control Layer
- [ ] retrieval/classifier.py — rule-based query classifier
- [ ] retrieval/router.py — routing logic
- [ ] agent/loop.py — query rewrite + retry loop (max 2)
- [ ] Final benchmark table (all strategies, all metrics)
- [ ] Phase 3 tests passing
- [ ] Phase 3 committed (with user approval)

---

## Phase 4: API + UI
- [ ] api/models.py — Pydantic request/response models
- [ ] api/main.py — FastAPI: /ingest, /query, /metrics, /health
- [ ] ui/app.py — Streamlit dashboard
- [ ] Observability: /metrics endpoint with latency + strategy stats
- [ ] Phase 4 tests passing
- [ ] Phase 4 committed (with user approval)

---

## Phase 5: Evaluation + README
- [ ] Full RAGAS evaluation run (all strategies, full test set)
- [ ] Benchmark comparison table finalized
- [ ] README.md — architecture, decisions, trade-offs, failure cases, limitations
- [ ] Phase 5 committed (with user approval)

---

## Completed Phases
- **Phase 1 — Foundation** (2026-04-28) — 24/24 tests passing, smoke test verified end-to-end

---

## Last Updated
2026-04-28 — Phase 1 complete
