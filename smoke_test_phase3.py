"""Phase 3 smoke test: ingest → route → agent loop → rerank → generate → guardrail."""
from pipeline import Phase3Pipeline

# Designed to exercise different routing strategies + agent loop:
QUERIES = [
    # Should route to "structured" (entity-lookup signal: "what is")
    "What is retrieval-augmented generation?",
    # Should route to "hybrid" (analytical signal: "compare")
    "Compare semantic chunking with fixed-size chunking",
    # Should route to "rag" (long general query)
    "Large language models can suffer from hallucination when prompted with questions outside their training distribution and require grounding through external knowledge sources",
    # Out-of-domain — likely to trigger agent retry / give-up
    "What is the population of Mars in 2070?",
]

def main():
    print("=" * 72)
    print("PHASE 3 SMOKE TEST — full control layer (router + agent loop + reranker)")
    print("=" * 72)

    print("\n[1/2] Initialising Phase3Pipeline + ingesting sample document...")
    pipe = Phase3Pipeline()
    chunk_count = pipe.ingest("data/documents/ai_fundamentals.txt")
    print(f"      Ingested {chunk_count} chunks (BM25 + Qdrant + metadata SQLite)\n")

    print("[2/2] Running queries...\n")
    for i, q in enumerate(QUERIES, 1):
        print(f"  Query {i}: {q[:80]}{'...' if len(q) > 80 else ''}")
        result = pipe.query(q)
        print(f"  Strategy   : {result['strategy_used']}")
        print(f"  Retries    : {result['retry_count']}")
        print(f"  Confidence : {result['confidence']}")
        print(f"  Grounded   : {result['grounded']}")
        print(f"  Gave up    : {result.get('gave_up', False)}")
        print(f"  Latency    : {result['latency_ms']} ms")
        if result.get("final_query") and result["final_query"] != q:
            print(f"  Rewritten  : {result['final_query'][:80]}")
        ans = result["answer"]
        print(f"  Answer     : {ans[:200]}{'...' if len(ans) > 200 else ''}")
        print()

    print("=" * 72)
    print("PHASE 3 SMOKE TEST COMPLETE")
    print("=" * 72)

if __name__ == "__main__":
    main()
