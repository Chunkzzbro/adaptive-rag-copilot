from dataclasses import dataclass, field
from typing import List

import structlog

from .chunker import Chunk
from config.settings import settings

log = structlog.get_logger()


@dataclass
class ChunkMetadata:
    chunk_id: str
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    section_type: str = "general"
    is_definition: bool = False
    date_references: List[str] = field(default_factory=list)


class MetadataExtractor:
    def extract(self, chunks: List[Chunk]) -> List[ChunkMetadata]:
        results: List[ChunkMetadata] = []
        for chunk in chunks:
            metadata = self._extract_chunk(chunk)
            results.append(metadata)
        log.info("metadata_extracted", count=len(results), backend=settings.llm_backend)
        return results

    def store(self, metadata_list: List[ChunkMetadata]) -> None:
        raise NotImplementedError

    def _extract_chunk(self, chunk: Chunk) -> ChunkMetadata:
        text = self._call_llm(chunk.text)
        return self._parse_response(text, chunk.chunk_id)

    def _call_llm(self, text: str) -> str:
        from generation.prompts import METADATA_EXTRACTION_PROMPT
        prompt = METADATA_EXTRACTION_PROMPT.format(text=text)

        if settings.llm_backend == "claude":
            return self._call_anthropic(prompt)
        return self._call_ollama(prompt)

    def _call_anthropic(self, prompt: str) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.claude_utility_model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def _call_ollama(self, prompt: str) -> str:
        from openai import OpenAI
        client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
        response = client.chat.completions.create(
            model=settings.ollama_utility_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return response.choices[0].message.content

    def _parse_response(self, response_text: str, chunk_id: str) -> ChunkMetadata:
        raise NotImplementedError
