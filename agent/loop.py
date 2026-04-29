from dataclasses import dataclass
from typing import List

import structlog

from retrieval.dense import RetrievedChunk
from generation.prompts import QUERY_REWRITE_PROMPT, FALLBACK_RESPONSE
from evaluation.confidence import ConfidenceScorer
from config.settings import settings

log = structlog.get_logger()


@dataclass
class AgentResult:
    chunks: List[RetrievedChunk]
    final_query: str
    strategy: str
    confidence: float
    retry_count: int
    gave_up: bool


class AgentLoop:
    def __init__(self, router, confidence_scorer: ConfidenceScorer, reranker=None):
        """
        reranker: optional CrossEncoderReranker. When provided, chunks are reranked
        inside each loop iteration so confidence scoring is consistent across
        strategies (raw RRF / cosine / BM25 scores otherwise have incomparable scales).
        """
        self.router = router
        self.scorer = confidence_scorer
        self.reranker = reranker

    def run(self, query: str) -> AgentResult:
        current_query = query
        retry_count = 0
        last_strategy = "unknown"
        last_confidence = 0.0
        last_chunks: List[RetrievedChunk] = []

        while retry_count <= settings.max_agent_retries:
            chunks, strategy = self.router.route(current_query)

            if self.reranker and chunks:
                chunks = self.reranker.rerank(current_query, chunks)

            confidence = self.scorer.score(current_query, chunks)
            last_strategy = strategy
            last_confidence = confidence
            last_chunks = chunks

            if confidence >= settings.confidence_threshold:
                log.info(
                    "agent_success",
                    retries=retry_count,
                    confidence=round(confidence, 3),
                    strategy=strategy,
                )
                return AgentResult(
                    chunks=chunks,
                    final_query=current_query,
                    strategy=strategy,
                    confidence=confidence,
                    retry_count=retry_count,
                    gave_up=False,
                )

            if retry_count < settings.max_agent_retries:
                current_query = self._rewrite_query(current_query)
                log.info(
                    "agent_retry",
                    attempt=retry_count + 1,
                    rewritten_query=current_query[:60],
                    last_confidence=round(confidence, 3),
                )

            retry_count += 1

        log.warning(
            "agent_gave_up",
            original_query=query[:60],
            retries=retry_count,
            best_confidence=round(last_confidence, 3),
        )
        return AgentResult(
            # Return the last-attempt chunks (not empty) so callers can surface
            # what was retrieved for debugging — the answer remains the
            # FALLBACK_RESPONSE, but visibility into chunk content matters when
            # the cross-encoder scored everything zero.
            chunks=last_chunks,
            final_query=current_query,
            strategy=last_strategy,
            confidence=last_confidence,
            retry_count=retry_count,
            gave_up=True,
        )

    def _rewrite_query(self, query: str) -> str:
        prompt = QUERY_REWRITE_PROMPT.format(query=query)
        if settings.llm_backend == "claude":
            return self._call_anthropic(prompt)
        return self._call_ollama(prompt)

    def _call_anthropic(self, prompt: str) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.claude_utility_model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    def _call_ollama(self, prompt: str) -> str:
        from openai import OpenAI
        client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
        response = client.chat.completions.create(
            model=settings.ollama_utility_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
        )
        return response.choices[0].message.content.strip()
