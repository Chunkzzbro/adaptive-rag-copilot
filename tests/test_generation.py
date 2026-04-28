import pytest
from generation.guardrails import GuardrailChecker
from generation.prompts import SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE, FALLBACK_RESPONSE
from retrieval.dense import RetrievedChunk


class TestGuardrailChecker:
    def setup_method(self):
        self.checker = GuardrailChecker()

    def test_grounded_answer_passes(self):
        chunks = [
            RetrievedChunk(
                chunk_id="1",
                text="Neural networks are computing systems inspired by biological neural networks.",
                source="test.txt",
                score=0.9,
                metadata={},
            )
        ]
        answer = "Neural networks are computing systems inspired by biological neural networks."
        assert self.checker.is_grounded(answer, chunks) is True

    def test_ungrounded_answer_fails(self):
        chunks = [
            RetrievedChunk(
                chunk_id="1",
                text="The weather today is sunny.",
                source="test.txt",
                score=0.9,
                metadata={},
            )
        ]
        answer = "Quantum computing uses superposition and entanglement principles."
        assert self.checker.is_grounded(answer, chunks) is False

    def test_empty_chunks_fails(self):
        assert self.checker.is_grounded("Any answer", []) is False

    def test_empty_answer_fails(self):
        chunks = [
            RetrievedChunk(
                chunk_id="1", text="Some context", source="test.txt", score=0.9, metadata={}
            )
        ]
        assert self.checker.is_grounded("", chunks) is False


class TestPrompts:
    def test_rag_prompt_contains_context(self):
        prompt = RAG_PROMPT_TEMPLATE.format(context="test context", question="test question")
        assert "test context" in prompt
        assert "test question" in prompt

    def test_system_prompt_is_not_empty(self):
        assert len(SYSTEM_PROMPT) > 0

    def test_fallback_response_is_not_empty(self):
        assert len(FALLBACK_RESPONSE) > 0
