import pytest
from evaluation.confidence import ConfidenceScorer
from retrieval.dense import RetrievedChunk


class TestConfidenceScorer:
    def setup_method(self):
        self.scorer = ConfidenceScorer()

    def test_empty_chunks_returns_zero(self):
        score = self.scorer.score("any query", [])
        assert score == 0.0

    def test_score_in_valid_range(self):
        chunks = [
            RetrievedChunk(
                chunk_id="1",
                text="Relevant text about the topic.",
                source="test.txt",
                score=0.85,
                metadata={},
            )
        ]
        score = self.scorer.score("topic query", chunks)
        assert 0.0 <= score <= 1.0

    def test_high_score_chunk_gives_higher_confidence(self):
        high_score_chunk = [
            RetrievedChunk(
                chunk_id="1", text="Highly relevant text.", source="test.txt", score=0.95, metadata={}
            )
        ]
        low_score_chunk = [
            RetrievedChunk(
                chunk_id="2", text="Barely relevant text.", source="test.txt", score=0.2, metadata={}
            )
        ]
        high = self.scorer.score("query", high_score_chunk)
        low = self.scorer.score("query", low_score_chunk)
        assert high >= low
