"""Phase 1 smoke test: ingest sample doc → run 3 queries → print results."""
import json
from pipeline import Phase1Pipeline

QUERIES = [
    "What is retrieval-augmented generation?",
    "How does semantic chunking preserve sentence boundaries?",
    "What are the main components of a RAG pipeline?",
]

def main():
    print("=" * 60)
    print("PHASE 1 SMOKE TEST")
    print("=" * 60)

    print("\n[1/2] Initialising pipeline and ingesting sample document...")
    pipe = Phase1Pipeline()
    chunk_count = pipe.ingest("data/documents/ai_fundamentals.txt")
    print(f"      Ingested {chunk_count} chunks\n")

    print("[2/2] Running queries...\n")
    for i, q in enumerate(QUERIES, 1):
        print(f"  Query {i}: {q}")
        result = pipe.query(q)
        print(f"  Confidence : {result['confidence']}")
        print(f"  Grounded   : {result['grounded']}")
        print(f"  Latency    : {result['latency_ms']} ms")
        print(f"  Sources    : {len(result['sources'])} chunks retrieved")
        print(f"  Answer     : {result['answer'][:200]}{'...' if len(result['answer']) > 200 else ''}")
        print()

    print("=" * 60)
    print("SMOKE TEST COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
