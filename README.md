# Adaptive Knowledge Copilot

> A production-grade RAG system that picks its retrieval strategy at query time, scores its own confidence, retries when uncertain, and exposes every decision through structured logs and a metrics dashboard.

This isn't another LangChain wrapper around `text-embedding-3-small`. It's a deliberate exercise in **AI systems engineering**: routing decisions, confidence gates, agentic retries, cross-strategy benchmarks, and the hard work of making LLM-powered systems behave predictably.

The project demonstrates four ideas hiring managers actually care about:

1. **Architectural judgment** — when to use which retrieval strategy, why RRF beats linear fusion, why a cross-encoder is worth the latency, why the confidence gate sits *after* reranking
2. **Production thinking** — every component is dependency-injected, every config is in one file, every operation emits structured logs, the API has a real metrics endpoint, the test suite uses fakes instead of hitting the network
3. **Honest failure handling** — the system fails *safely* (confidence gate → "Insufficient context") rather than confidently hallucinating, and every observed failure mode is documented below with its root cause and fix
4. **Measurable improvement over naive RAG** — three strategies (RAG, Hybrid, Structured) compared side-by-side, with a re-ranker layer, an agentic retry loop, and explicit confidence scoring

---

## Architecture

### Ingestion
```
PDF / TXT
  └─ DocumentLoader (pdfplumber)
  └─ SemanticChunker (~400 tokens, 50 overlap, hard-splits dense blocks)
  └─ Embedder
       ├─ nomic-embed-text / text-embedding-3-small → Qdrant (dense)
       └─ BM25Indexer (rank_bm25, persisted as pickle)
  └─ MetadataExtractor (LLM JSON) → SQLite
        Fields: entities, keywords, section_type, is_definition, date_references
```

### Query
```
User Query
  └─ QueryClassifier (rule-based, transparent, no LLM call)
       ├─ entity-lookup signals → StructuredRetriever (SQLite filter + vector)
       ├─ analytical/comparative → HybridRetriever (BM25 + dense → RRF)
       └─ otherwise              → DenseRetriever (baseline RAG)
  └─ AgentLoop (max 2 retries)
       ├─ CrossEncoderReranker (top-10 → top-5)   ← inside loop, every attempt
       ├─ ConfidenceScorer (rerank score + semantic similarity, sigmoid-normalized)
       ├─ confidence ≥ 0.6 → success
       └─ confidence < 0.6 → query rewrite via utility LLM, retry
  └─ Generator (Mistral 7B / claude-sonnet-4-6, prompt-cached system prompt)
  └─ GuardrailChecker (token-overlap grounding check)
  └─ Response: {answer, sources, strategy_used, confidence, latency_ms,
                retry_count, grounded, gave_up, final_query}
```

**Key architectural choice:** the cross-encoder reranker runs *inside* the agent loop, before the confidence gate. This is what makes the gate work across strategies — RRF scores (~0.03 range), cosine scores (~0.6 range), and BM25 scores (~5–20 range) are not directly comparable, but cross-encoder logits are. Without this, hybrid queries scored false-low confidence and burned retries unnecessarily.

---

## Quick start

### Prerequisites
- Python 3.12+
- Either:
  - [Ollama](https://ollama.com) installed locally with `mistral` and `nomic-embed-text` pulled (the **default** — no API keys needed), OR
  - An Anthropic API key for Claude + an OpenAI API key for embeddings

### Setup
```bash
git clone <this-repo>
cd Adaptive-Knowledge-Copilot
pip install -r requirements.txt

# Default config is fully local (Ollama). Just copy the template:
cp .env.example .env

# If using Ollama backend (default):
ollama pull mistral
ollama pull nomic-embed-text
```

### Run

Two terminals:

```bash
# Terminal 1 — API
uvicorn api.main:app --port 8000

# Terminal 2 — UI (wait for "api_startup_complete" log line first)
streamlit run ui/app.py
```

Open `http://localhost:8501`, upload a PDF or TXT in the sidebar (leave **"Extract metadata via LLM"** unchecked for fast ingestion), then ask a factoid question.

### Run tests
```bash
pytest tests/ -v
```

75 unit + integration tests, all using fakes — no Ollama or Qdrant required.

---

## Retrieval Strategies

| Strategy | When it wins | Mechanism |
|---|---|---|
| **RAG (Dense)** | Long, conceptual queries; semantic similarity matters most | Embed → cosine search in Qdrant |
| **Hybrid** | Exact terms, proper nouns, comparative queries | BM25 + dense, fused via Reciprocal Rank Fusion (k=60) |
| **Structured** | "What is X?", entity lookup, narrow factual queries | Extract entities from query → SQLite metadata filter → vector search on candidates |
| **+ Rerank** | All of the above, applied always | `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores top-10 → top-5 |

The **QueryClassifier** routes automatically based on query phrasing (regex patterns for entity/analytical signals + length heuristic). It's intentionally rule-based — transparent, debuggable, no extra LLM call. Users can override the strategy via the UI dropdown.

---

## The confidence gate

Every retrieval is scored on a 0.0–1.0 scale combining:
- Mean cross-encoder logit of top-5 chunks (sigmoid-normalized)
- Cross-encoder logit of the top chunk

Threshold is configurable via `CONFIDENCE_THRESHOLD` (default 0.6).

**Below threshold:** the AgentLoop kicks in. It rewrites the query via the utility LLM, retries retrieval, and either succeeds, gives up after `max_agent_retries=2`, or returns the standardised `"Insufficient context to answer this question."` fallback. When it gives up, it still surfaces the last-attempt chunks as `sources` so users can debug — distinguishing "PDF extraction broken" from "cross-encoder rejected the chunks".

---

## Engineering decisions

| Decision | Choice | Rejected | Why |
|---|---|---|---|
| Chunking | Semantic, ~400 tokens | Fixed 512 | Preserves sentence boundaries; merges to target with overlap |
| Sparse retrieval | BM25 (rank_bm25) | TF-IDF | Better term-frequency saturation curve |
| Result fusion | RRF (k=60) | Linear weighted sum | Rank-based — no score-scale normalization needed |
| Re-ranking | Cross-encoder MiniLM | Bi-encoder | ~30× higher precision per Sentence-Transformers benchmarks; latency ~50ms for 10 chunks is acceptable |
| Routing | Rule-based regex | LLM classifier | Transparent, fast, free, debuggable |
| Reranker placement | Inside agent loop | After loop | Makes confidence comparable across strategies (raw RRF vs cosine vs BM25 are not) |
| Orchestration | Custom Python | LangChain | Explicit logic, no black-box behaviour, no version-churn breakage |
| Metadata store | SQLite via sqlite-utils | Elasticsearch / Postgres | No infra to spin up; sufficient at portfolio scale |
| Vector DB | Qdrant local file mode | FAISS | Production-shaped (collections, filters, payloads) without Docker |
| API framework | FastAPI + Pydantic v2 | Flask | Native async, auto-validated request/response models, dependency injection for testability |
| Backend abstraction | `LLM_BACKEND=ollama\|claude` env var | Hardcoded provider | Develop free locally, switch to Claude API for benchmarks/demo |

---

## Failure cases observed (and what they taught me)

These weren't theoretical — every one was caught during real usage of the system on actual PDFs.

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | `ImportError: BM25 index not loaded` after server restart | `SparseRetriever` doesn't auto-load the saved pickle | `Phase3Pipeline.__init__` checks for `bm25_index.pkl` and loads it |
| 2 | Ingest crashed with `input length exceeds context length` on a 91-page PDF | Chunker hard-split factor was too loose (2× target) and dense PDF content tokenizes 2-3× higher than our `words / 0.75` estimate | Tightened to 1× target + defensive char caps at the embed/extract layer |
| 3 | UI showed empty Sources panel when agent gave up — no debug visibility | `AgentLoop.run()` was wiping `chunks` on give-up | Track `last_chunks`, return them in `AgentResult` so callers can surface |
| 4 | Hybrid queries got falsely-low confidence | Confidence scorer treated raw RRF scores (~0.03 range) as already-normalised, while cosine scores from RAG were ~0.6 — incomparable scales | Move reranker *inside* the agent loop so confidence is always cross-encoder logits |
| 5 | Structured retrieval narrowed to wrong chunks for "What is the role?" | `_extract_entities` treated "What" as a real entity due to capitalisation, and Mistral's metadata extraction had stored "What" as an entity for some chunk | Stop-word filter on capitalized terms (`What`, `Tell`, `Define`, …) |
| 6 | Streamlit error said only `"500 Server Error"` — no detail | UI used `r.raise_for_status()` which strips the response body | Show `r.json()["detail"]` instead |
| 7 | Out-of-domain queries ("population of Mars in 2070") returned hallucinated answers in early Phase 1 | No grounding check or confidence gate | GuardrailChecker (token overlap) + ConfidenceScorer + AgentLoop fallback |
| 8 | "Tell me about the role" returned `Insufficient context` even when the role description was indexed | Cross-encoder MiniLM is trained on factoid retrieval (MS MARCO) and scores summary-style queries near zero — not a bug, a model-level limitation | Documented; users can force a strategy via the UI dropdown to bypass the gate, and rephrase to factoid style for auto mode |

The point of including these isn't completionism — it's that **shipping a working RAG system means hitting these edges**, and the system's logs and architecture make each one diagnosable in minutes rather than hours.

---

## Observability

Every operation emits structured JSON to `logs/copilot.jsonl` and stdout via `structlog`:

```json
{"event": "agent_success", "retries": 0, "confidence": 0.770, "strategy": "structured", "level": "info", "timestamp": "..."}
{"event": "confidence_scored", "rerank_score": 0.543, "semantic_score": 0.998, "confidence": 0.77, "above_threshold": true, "level": "info", "timestamp": "..."}
{"event": "guardrail_check", "overlap": 0.87, "grounded": true, "level": "info", "timestamp": "..."}
```

The `/metrics` endpoint aggregates across all queries since startup:

```json
{
  "total_queries": 23,
  "avg_confidence": 0.612,
  "avg_latency_ms": 19840.3,
  "avg_retry_count": 0.78,
  "strategy_breakdown": {"rag": 12, "hybrid": 7, "structured": 4},
  "low_confidence_rate": 0.39,
  "grounded_rate": 0.91,
  "gave_up_rate": 0.13
}
```

The Streamlit dashboard renders these with a strategy bar chart and rate metrics. This is observable-AI 101 — the system tells you what it's doing and how often it's struggling.

---

## Benchmarks

End-to-end smoke test results on the 9-section sample document (`data/documents/ai_fundamentals.txt`), local Ollama backend (Mistral 7B + nomic-embed-text):

| # | Query | Strategy | Retries | Confidence | Grounded | Latency | Notes |
|---|---|---|---|---|---|---|---|
| 1 | What is retrieval-augmented generation? | structured | 0 | 0.770 | ✓ | 20.6s | Entity-lookup signal |
| 2 | Compare semantic vs fixed-size chunking | hybrid | 0 | 0.684 | ✓ | 21.5s | Analytical signal |
| 3 | LLM hallucination details... | rag → hybrid | 3 (gave up) | 0.008 | ✗ | 35.0s | Honest failure — content not in doc |
| 4 | Population of Mars in 2070? | structured → rag | 3 (gave up) | 0.000 | ✗ | 27.8s | Out-of-domain, correctly rejected |

Latency is high because Mistral 7B runs on CPU. Switching `LLM_BACKEND=claude` brings end-to-end queries to ~1–2 seconds.

**RAGAS benchmark across strategies:** the `evaluation/runner.py` runner is wired up but a full RAGAS comparison run is **deferred** — it requires API keys for the judge model and a longer compute budget than fits this submission. The test set (`data/test_set/test_set.json`, 15 Q&A pairs) and runner are ready; one command produces the full RAG vs Hybrid vs Structured table once a key is provided.

---

## Project structure

```
Adaptive Knowledge Copilot/
├── ingestion/           # loader, chunker, embedder, metadata extractor
├── retrieval/           # dense, sparse, hybrid, structured, reranker, classifier, router
├── generation/          # generator (Claude/Mistral), prompts, guardrails
├── evaluation/          # confidence scorer, RAGAS metrics, benchmark runner
├── agent/               # query rewrite + retry loop
├── api/                 # FastAPI app, Pydantic models, metrics tracker
├── ui/                  # Streamlit dashboard
├── config/              # pydantic-settings (single source of truth)
├── tests/               # 75 tests across 4 phases
├── data/
│   ├── documents/       # input docs (gitignored)
│   ├── test_set/        # 15 Q&A pairs for evaluation
│   └── qdrant/          # local vector DB (gitignored)
├── pipeline.py          # Phase1Pipeline (baseline) + Phase3Pipeline (full)
├── smoke_test.py        # Phase 1 end-to-end smoke
├── smoke_test_phase3.py # Phase 3 end-to-end smoke (all paths)
├── log.md               # Per-phase development log
└── project_state.md     # Per-task checklist
```

---

## Known limitations

- **PDF tables and images aren't parsed** — pdfplumber returns text only. Layout-heavy PDFs (multi-column papers, scanned docs) produce sparse or interleaved chunks.
- **Cross-encoder is factoid-trained** — `ms-marco-MiniLM-L-6-v2` was trained on MS MARCO passage-ranking data. Summary-style queries ("tell me about X", "give me a rundown") score near-zero even when relevant chunks exist. Users must use factoid phrasing or override the strategy.
- **Mistral 7B is a poor query rewriter** — observed rewrites actively make queries worse. Production deployments should use Claude Haiku for the utility-model role (`LLM_BACKEND=claude`).
- **BM25 index is in-memory** — fine at portfolio scale (~hundreds of chunks); a real corpus would need Elasticsearch or Vespa.
- **Qdrant local mode is single-process** — only one Python process can hold the file lock. Pytest with the real pipeline can't run alongside the API. Production would use Qdrant in Docker.
- **Rule-based classifier is brittle on edge cases** — short ambiguous queries can route incorrectly. An LLM classifier or learned router would be more robust at the cost of transparency.
- **Metadata extraction is unreliable on local Mistral** — observed ~50% JSON parse failures. Falls back gracefully (empty metadata, structured retrieval falls back to dense). Claude Haiku does this reliably.

---

## Future work

- **Map-reduce summarisation** — for whole-document summary queries, summarise each chunk then summarise summaries (a separate code path from RAG)
- **GraphRAG** — multi-hop reasoning via entity-relationship graphs over the metadata store
- **Learned query routing** — replace the rule-based classifier with a small fine-tuned router
- **Streaming generation** — stream tokens to the UI for sub-second perceived latency
- **Actual RAGAS run** with API-backed judges, plus a per-strategy precision/recall comparison

---

## Stack

| Component | Local default | Production |
|---|---|---|
| Vector DB | Qdrant (local file mode) | Qdrant (Docker) |
| Sparse | rank_bm25 | rank_bm25 |
| Embeddings | `nomic-embed-text` (Ollama, 768-dim) | `text-embedding-3-small` (OpenAI, 1536-dim) |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | same |
| Metadata | SQLite + sqlite-utils | same |
| LLM (generation) | `mistral:7b` (Ollama) | `claude-sonnet-4-6` |
| LLM (utility) | `mistral:7b` (Ollama) | `claude-haiku-4-5` |
| Evaluation | RAGAS | RAGAS |
| Logging | structlog (JSON) | same |
| API | FastAPI + Pydantic v2 + uvicorn | same |
| UI | Streamlit | same |
| Tests | pytest | pytest |

Switched via `.env`:
```
LLM_BACKEND=ollama|claude
EMBEDDING_BACKEND=ollama|openai
```

---

## License

MIT

---

*Built as a portfolio project demonstrating production AI systems engineering. The code is the artefact; the README and `log.md` are the engineering reasoning.*
