from dataclasses import dataclass
from typing import List

import structlog

from .prompts import SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE, FALLBACK_RESPONSE
from retrieval.dense import RetrievedChunk
from config.settings import settings

log = structlog.get_logger()


@dataclass
class GenerationResult:
    answer: str
    sources: List[dict]
    input_tokens: int
    output_tokens: int
    cache_hit: bool


class Generator:
    def generate(self, query: str, chunks: List[RetrievedChunk]) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer=FALLBACK_RESPONSE,
                sources=[],
                input_tokens=0,
                output_tokens=0,
                cache_hit=False,
            )
        context = self._build_context(chunks)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=query)

        result = (
            self._call_anthropic(prompt)
            if settings.llm_backend == "claude"
            else self._call_ollama(prompt)
        )

        log.info(
            "generation_complete",
            backend=settings.llm_backend,
            model=settings.active_chat_model,
            query=query[:60],
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_hit=result.cache_hit,
        )
        return result

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        parts = [
            f"[{i}] Source: {c.source} (page {c.page})\n{c.text}"
            for i, c in enumerate(chunks, 1)
        ]
        return "\n\n---\n\n".join(parts)

    def _call_anthropic(self, prompt: str) -> GenerationResult:
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env or switch LLM_BACKEND=ollama.")
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.claude_model,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )
        usage = response.usage
        cache_hit = getattr(usage, "cache_read_input_tokens", 0) > 0
        return GenerationResult(
            answer=response.content[0].text,
            sources=[],
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_hit=cache_hit,
        )

    def _call_ollama(self, prompt: str) -> GenerationResult:
        from openai import OpenAI
        client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
        response = client.chat.completions.create(
            model=settings.ollama_chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1024,
        )
        usage = response.usage
        return GenerationResult(
            answer=response.choices[0].message.content,
            sources=[],
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cache_hit=False,
        )
