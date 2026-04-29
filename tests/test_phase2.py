"""Phase 2 unit tests: BM25, RRF fusion, metadata extractor, structured entity extraction."""
import json
import pytest

from retrieval.dense import RetrievedChunk
from retrieval.sparse import SparseRetriever
from retrieval.hybrid import HybridRetriever, RRF_K
from ingestion.metadata_extractor import MetadataExtractor, ChunkMetadata
from retrieval.structured import StructuredRetriever


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk(chunk_id: str, text: str, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text=text, source="test.txt", score=score, metadata={})


class _FakeChunk:
    """Minimal ingestion Chunk stand-in for index building."""
    def __init__(self, chunk_id, text):
        self.chunk_id = chunk_id
        self.text = text
        self.source = "test.txt"
        self.page = 0
        self.metadata = {}


# ---------------------------------------------------------------------------
# BM25 / SparseRetriever
# ---------------------------------------------------------------------------

class TestSparseRetriever:
    def setup_method(self):
        self.retriever = SparseRetriever()
        self.chunks = [
            _FakeChunk("c1", "transformer models use attention mechanisms"),
            _FakeChunk("c2", "retrieval augmented generation combines search and llm"),
            _FakeChunk("c3", "semantic chunking preserves sentence boundaries"),
        ]
        self.retriever.build_index(self.chunks)

    def test_build_index_sets_bm25(self):
        assert self.retriever.bm25 is not None

    def test_build_index_stores_chunks(self):
        assert len(self.retriever.chunks) == 3

    def test_search_returns_relevant_chunk(self):
        results = self.retriever._search("attention transformer", top_k=3)
        assert len(results) > 0
        chunk_ids = [r.chunk_id for r in results]
        assert "c1" in chunk_ids

    def test_search_returns_empty_for_no_match(self):
        results = self.retriever._search("xyzzy frobnicator", top_k=3)
        assert results == []

    def test_retrieve_raises_without_index(self):
        r = SparseRetriever()
        with pytest.raises(RuntimeError, match="not loaded"):
            r.retrieve("any query")

    def test_retrieved_chunk_has_correct_fields(self):
        results = self.retriever._search("retrieval augmented", top_k=1)
        assert len(results) == 1
        c = results[0]
        assert c.chunk_id == "c2"
        assert c.score > 0
        assert c.source == "test.txt"


# ---------------------------------------------------------------------------
# RRF Fusion / HybridRetriever
# ---------------------------------------------------------------------------

class TestRRFFusion:
    def setup_method(self):
        self.hybrid = HybridRetriever.__new__(HybridRetriever)

    def test_rrf_combines_results_from_both_lists(self):
        dense = [_make_chunk("a", "text a"), _make_chunk("b", "text b")]
        sparse = [_make_chunk("b", "text b"), _make_chunk("c", "text c")]
        result = self.hybrid._reciprocal_rank_fusion(dense, sparse, top_k=3)
        ids = [r.chunk_id for r in result]
        assert "a" in ids
        assert "b" in ids
        assert "c" in ids

    def test_rrf_deduplicates_chunk_ids(self):
        dense = [_make_chunk("a", "text"), _make_chunk("b", "text")]
        sparse = [_make_chunk("a", "text"), _make_chunk("b", "text")]
        result = self.hybrid._reciprocal_rank_fusion(dense, sparse, top_k=5)
        ids = [r.chunk_id for r in result]
        assert len(ids) == len(set(ids))

    def test_rrf_top_k_is_respected(self):
        dense = [_make_chunk(f"d{i}", "x") for i in range(10)]
        sparse = [_make_chunk(f"s{i}", "x") for i in range(10)]
        result = self.hybrid._reciprocal_rank_fusion(dense, sparse, top_k=5)
        assert len(result) <= 5

    def test_rrf_overlap_chunk_scores_higher(self):
        # "shared" appears rank-1 in both lists → highest RRF score
        dense = [_make_chunk("shared", "x"), _make_chunk("only_dense", "x")]
        sparse = [_make_chunk("shared", "x"), _make_chunk("only_sparse", "x")]
        result = self.hybrid._reciprocal_rank_fusion(dense, sparse, top_k=3)
        assert result[0].chunk_id == "shared"

    def test_rrf_score_formula(self):
        dense = [_make_chunk("a", "x")]
        sparse = [_make_chunk("a", "x")]
        result = self.hybrid._reciprocal_rank_fusion(dense, sparse, top_k=1)
        expected = round(2.0 / (RRF_K + 1), 6)
        assert abs(result[0].score - expected) < 1e-5

    def test_rrf_empty_sparse_returns_dense(self):
        dense = [_make_chunk("a", "x"), _make_chunk("b", "x")]
        result = self.hybrid._reciprocal_rank_fusion(dense, [], top_k=5)
        assert len(result) == 2

    def test_rrf_empty_dense_returns_sparse(self):
        sparse = [_make_chunk("a", "x")]
        result = self.hybrid._reciprocal_rank_fusion([], sparse, top_k=5)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# MetadataExtractor — _parse_response
# ---------------------------------------------------------------------------

class TestMetadataExtractor:
    def setup_method(self):
        self.extractor = MetadataExtractor()

    def test_parse_valid_json(self):
        raw = json.dumps({
            "entities": ["BERT", "GPT"],
            "keywords": ["attention", "transformer"],
            "section_type": "explanation",
            "is_definition": False,
            "date_references": ["2017"],
        })
        result = self.extractor._parse_response(raw, "c1")
        assert result.chunk_id == "c1"
        assert "BERT" in result.entities
        assert result.section_type == "explanation"
        assert result.is_definition is False
        assert "2017" in result.date_references

    def test_parse_json_embedded_in_text(self):
        raw = 'Sure! Here is the JSON:\n{"entities": ["RAG"], "keywords": ["retrieval"], "section_type": "general", "is_definition": true, "date_references": []}'
        result = self.extractor._parse_response(raw, "c2")
        assert "RAG" in result.entities
        assert result.is_definition is True

    def test_parse_invalid_json_returns_default(self):
        result = self.extractor._parse_response("not json at all", "c3")
        assert result.chunk_id == "c3"
        assert result.entities == []
        assert result.section_type == "general"

    def test_parse_missing_keys_use_defaults(self):
        result = self.extractor._parse_response('{"entities": ["X"]}', "c4")
        assert result.keywords == []
        assert result.date_references == []
        assert result.is_definition is False


# ---------------------------------------------------------------------------
# StructuredRetriever — _extract_entities
# ---------------------------------------------------------------------------

class TestStructuredEntityExtraction:
    def setup_method(self):
        self.retriever = StructuredRetriever.__new__(StructuredRetriever)

    def test_extracts_capitalized_words(self):
        entities = self.retriever._extract_entities("What is BERT used for?")
        assert "BERT" in entities

    def test_extracts_quoted_phrases(self):
        entities = self.retriever._extract_entities('Tell me about "attention mechanism"')
        assert "attention mechanism" in entities

    def test_returns_empty_for_lowercase_query(self):
        entities = self.retriever._extract_entities("what is retrieval augmented generation")
        assert entities == []

    def test_deduplicates_entities(self):
        entities = self.retriever._extract_entities("BERT BERT transformer")
        assert entities.count("BERT") == 1

    def test_question_words_are_not_entities(self):
        """Sentence-initial question/imperative words must not be treated as entities."""
        entities = self.retriever._extract_entities("What is the role about?")
        assert "What" not in entities
        entities = self.retriever._extract_entities("Tell me about the responsibilities")
        assert "Tell" not in entities

    def test_real_entities_survive_alongside_question_words(self):
        entities = self.retriever._extract_entities("What is Cognizant offering for the role?")
        assert "Cognizant" in entities
        assert "What" not in entities
