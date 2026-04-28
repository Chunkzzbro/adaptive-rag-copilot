# Adaptive Knowledge Copilot — Project Specification

## Objective

Build an Adaptive AI Knowledge System that answers questions over documents by dynamically
choosing retrieval strategies, reducing hallucinations, exposing reasoning and confidence, and
demonstrating measurable improvement over naive RAG.

**Evaluator signal:** "I can design, build, and reason about AI systems that are reliable,
controllable, and production-oriented."

---

## System Architecture

### Ingestion Pipeline
```
PDF / Text Files
  └─ DocumentLoader (pdfplumber)
  └─ SemanticChunker (~400 tokens, 50 overlap)
  └─ Embedder
       ├─ text-embedding-3-small → Qdrant (dense vectors)
       └─ BM25Indexer (sparse, stored as pickle)
  └─ MetadataExtractor (Claude) → SQLite
       Fields: entities, section_type, keywords, is_definition, date_references
```

### Query Pipeline
```
User Query
  └─ QueryClassifier (rule-based)
       ├─ entity-lookup    → StructuredRetriever (SQLite filter + vector)
       ├─ factual/narrow   → DenseRetriever (RAG)
       └─ analytical/broad → HybridRetriever (BM25 + dense → RRF)
  └─ CrossEncoderReranker (top-10 → top-5)
  └─ ConfidenceScorer
       ├─ score >= 0.6 → Generator
       └─ score < 0.6  → AgentLoop (max 2 retries)
                          ├─ QueryRewriter → retry retrieval
                          └─ still low → "Insufficient context" response
  └─ Generator (claude-sonnet-4-6, prompt caching, grounding prompt)
  └─ GuardrailChecker (answer grounded in retrieved context?)
  └─ Response
       {answer, sources, strategy_used, confidence, latency_ms, retry_count}
```

---

## Retrieval Strategies

### 1. Baseline RAG
- Embed query → cosine search in Qdrant → top-k chunks → generate
- Baseline for all comparisons

### 2. Hybrid Search
- BM25 score (keyword) + dense score (semantic) → Reciprocal Rank Fusion
- Better for: exact terms, proper nouns, codes, short factual queries

### 3. Structured Retrieval
- Metadata filter (entity match, section_type) + vector search
- Better for: "what does X mean?", "find all mentions of Y", entity-centric queries

### 4. Contextual Retrieval (applied during ingestion)
- Before embedding, prepend a Claude-generated context summary to each chunk
- Increases retrieval precision across all strategies

---

## Confidence Scoring

Computed from:
- Mean cross-encoder score of top-5 reranked chunks
- Semantic similarity between query and top chunk

Output: float 0.0–1.0
Threshold: 0.6 (configurable via CONFIDENCE_THRESHOLD env var)

Below threshold: AgentLoop triggers (max 2 retries, then fallback response)

---

## Evaluation Framework

Test set: 25 handcrafted Q&A pairs with ground truth answers (data/test_set/)

RAGAS metrics per strategy:
- **Faithfulness** — does the answer only use retrieved context?
- **Answer Relevance** — does the answer address the question?
- **Context Precision** — are retrieved chunks actually relevant?

Benchmark table (to be filled in during Phase 2-3):

| Strategy         | Faithfulness | Answer Relevance | Context Precision | Avg Latency |
|------------------|--------------|------------------|-------------------|-------------|
| Baseline RAG     | —            | —                | —                 | —           |
| Hybrid           | —            | —                | —                 | —           |
| Hybrid + Rerank  | —            | —                | —                 | —           |
| Structured       | —            | —                | —                 | —           |

---

## Observability

Every query logged as structured JSON (structlog) to logs/copilot.jsonl:
```json
{
  "timestamp": "...",
  "query": "...",
  "strategy_used": "hybrid",
  "confidence": 0.74,
  "retrieval_latency_ms": 120,
  "generation_latency_ms": 980,
  "total_latency_ms": 1100,
  "retry_count": 0,
  "chunks_retrieved": 10,
  "chunks_after_rerank": 5
}
```

GET /metrics endpoint returns aggregated stats per strategy.

---

## Failure Cases (Demonstrated)

| Scenario              | System Behavior                          |
|-----------------------|------------------------------------------|
| Out-of-domain query   | Confidence < 0.6 → "Insufficient context"|
| Ambiguous query       | AgentLoop rewrites query → retry         |
| Exact-term lookup     | BM25 score wins → hybrid routes correctly|
| Broad analytical      | Dense embedding wins → routing decides   |
| Context overload      | Re-ranker filters noise before generation|

---

## Engineering Decisions

| Decision          | Choice                   | Rejected           | Reason                                  |
|-------------------|--------------------------|--------------------|------------------------------------------|
| Chunking          | Semantic (~400 tokens)   | Fixed 512 tokens   | Preserves sentence boundaries            |
| Sparse retrieval  | BM25 (rank_bm25)         | TF-IDF             | Better term frequency weighting          |
| Result fusion     | RRF                      | Linear combination | Rank-based, no score normalization needed|
| Re-ranking        | Cross-encoder            | Bi-encoder         | Higher precision, acceptable latency     |
| Routing           | Rule-based               | LLM classifier     | Transparent, fast, no extra API call     |
| Orchestration     | Custom                   | LangChain          | Explicit logic, no black boxes           |
| Metadata store    | SQLite                   | Elasticsearch      | No infrastructure overhead at this scale |
| Vector DB         | Qdrant                   | FAISS              | Production-grade, built-in hybrid search |

---

## Tech Stack

| Component     | Dev (local, free)                      | Production (API)                  |
|---------------|----------------------------------------|-----------------------------------|
| Vector DB     | Qdrant (Docker)                        | Qdrant (Docker)                   |
| Sparse        | rank_bm25                              | rank_bm25                         |
| Embeddings    | nomic-embed-text via Ollama (768 dim)  | text-embedding-3-small (1536 dim) |
| Re-ranker     | cross-encoder/ms-marco-MiniLM-L-6-v2  | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Metadata      | SQLite + sqlite-utils                  | SQLite + sqlite-utils             |
| LLM generation| gemma2:9b via Ollama                   | claude-sonnet-4-6 (Anthropic)     |
| LLM utility   | gemma2:9b via Ollama                   | claude-haiku-4-5 (Anthropic)      |
| Evaluation    | RAGAS                                  | RAGAS                             |
| Logging       | structlog (JSON)                       | structlog (JSON)                  |
| API           | FastAPI + Pydantic v2                  | FastAPI + Pydantic v2             |
| UI            | Streamlit                              | Streamlit                         |
| Tests         | pytest + pytest-asyncio                | pytest + pytest-asyncio           |

**Switched via `.env`:** `LLM_BACKEND=ollama|claude` and `EMBEDDING_BACKEND=ollama|openai`

---

## Build Order

| Phase | Focus                                      | Completion Signal               |
|-------|--------------------------------------------|---------------------------------|
| 1     | Foundation: ingestion + baseline RAG       | RAGAS baseline score            |
| 2     | Intelligence: hybrid + structured + rerank | Benchmark table (partial)       |
| 3     | Control: routing + confidence + agent loop | Full benchmark table            |
| 4     | API + UI                                   | Working FastAPI + Streamlit     |
| 5     | Evaluation + README                        | Published benchmark, README done|

---

## Folder Structure

```
Adaptive Knowledge Copilot/
├── ingestion/
│   ├── loader.py           # PDF + text document loading
│   ├── chunker.py          # Semantic chunker
│   ├── embedder.py         # Embed + store to Qdrant + BM25
│   └── metadata_extractor.py  # Claude extraction → SQLite
├── retrieval/
│   ├── dense.py            # Vector search (Qdrant)
│   ├── sparse.py           # BM25 index
│   ├── hybrid.py           # RRF fusion
│   ├── reranker.py         # Cross-encoder re-ranker
│   ├── structured.py       # SQLite filter + vector
│   ├── classifier.py       # Rule-based query classifier
│   └── router.py           # Routes query to correct retriever
├── generation/
│   ├── prompts.py          # Prompt templates
│   ├── generator.py        # Claude generation with caching
│   └── guardrails.py       # Answer grounding check
├── evaluation/
│   ├── confidence.py       # Confidence scorer
│   ├── metrics.py          # RAGAS evaluation
│   └── runner.py           # Benchmark runner
├── agent/
│   └── loop.py             # Query rewrite + retry loop
├── api/
│   ├── models.py           # Pydantic request/response models
│   └── main.py             # FastAPI app
├── ui/
│   └── app.py              # Streamlit dashboard
├── config/
│   └── settings.py         # All config via pydantic-settings
├── data/
│   ├── documents/          # Input documents (gitignored)
│   └── test_set/           # 25 Q&A pairs for evaluation
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_evaluation.py
├── logs/                   # Structured JSON logs (gitignored)
├── CLAUDE.md
├── project.md
├── project_state.md
├── log.md
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Known Limitations (to document in README)

- PDF tables and images not parsed (pdfplumber text-only)
- GraphRAG not implemented (multi-hop reasoning out of scope — noted as future work)
- BM25 index is in-memory; large corpora would need a dedicated search engine
- Rule-based classifier is brittle on ambiguous edge-case queries

---

## Deliverables

1. Working FastAPI backend
2. Streamlit UI (strategy used, confidence, sources, latency visible)
3. RAGAS benchmark table comparing all strategies
4. Structured JSON logs queryable via /metrics
5. README: architecture diagram, decisions, trade-offs, failure cases, limitations
