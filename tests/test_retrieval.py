import pytest
from retrieval.classifier import QueryClassifier


class TestQueryClassifier:
    def setup_method(self):
        self.clf = QueryClassifier()

    def test_entity_lookup_routes_to_structured(self):
        result = self.clf.classify("What is a transformer model?")
        assert result.strategy == "structured"

    def test_definition_routes_to_structured(self):
        result = self.clf.classify("Define attention mechanism")
        assert result.strategy == "structured"

    def test_analytical_routes_to_hybrid(self):
        result = self.clf.classify("Compare BERT and GPT architectures")
        assert result.strategy == "hybrid"

    def test_short_query_routes_to_hybrid(self):
        result = self.clf.classify("BERT pre-training")
        assert result.strategy == "hybrid"

    def test_general_query_routes_to_rag(self):
        result = self.clf.classify(
            "Large language models are trained on massive text corpora using autoregressive objectives"
        )
        assert result.strategy == "rag"

    def test_result_has_reason(self):
        result = self.clf.classify("What is GPT?")
        assert result.reason
        assert len(result.reason) > 0

    def test_confidence_in_valid_range(self):
        result = self.clf.classify("How does backpropagation work?")
        assert 0.0 <= result.confidence <= 1.0
