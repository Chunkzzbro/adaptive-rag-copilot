import json
import re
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
        import sqlite_utils
        from pathlib import Path
        Path(settings.sqlite_db_path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite_utils.Database(settings.sqlite_db_path)
        rows = [
            {
                "chunk_id": m.chunk_id,
                "entities": json.dumps(m.entities),
                "keywords": json.dumps(m.keywords),
                "section_type": m.section_type,
                "is_definition": int(m.is_definition),
                "date_references": json.dumps(m.date_references),
            }
            for m in metadata_list
        ]
        db["chunks"].upsert_all(rows, pk="chunk_id")
        log.info("metadata_stored", count=len(rows), db=settings.sqlite_db_path)

    def _extract_chunk(self, chunk: Chunk) -> ChunkMetadata:
        text = self._call_llm(chunk.text)
        return self._parse_response(text, chunk.chunk_id)

    # Defensive cap for chunk text passed to metadata LLM. Local Mistral 7B in
    # Ollama defaults to a 4096-token context; chunks from dense PDF tables can
    # blow past that. ~6000 chars ≈ ~1500 tokens leaves plenty of room.
    _MAX_CHUNK_CHARS = 6000

    def _call_llm(self, text: str) -> str:
        from generation.prompts import METADATA_EXTRACTION_PROMPT
        safe_text = text[: self._MAX_CHUNK_CHARS] if len(text) > self._MAX_CHUNK_CHARS else text
        prompt = METADATA_EXTRACTION_PROMPT.format(text=safe_text)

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
        match = re.search(r'\{.*\}', response_text, re.DOTALL)
        raw = match.group(0) if match else response_text
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            log.warning("metadata_parse_failed", chunk_id=chunk_id)
            return ChunkMetadata(chunk_id=chunk_id)
        return ChunkMetadata(
            chunk_id=chunk_id,
            entities=data.get("entities", []),
            keywords=data.get("keywords", []),
            section_type=data.get("section_type", "general"),
            is_definition=bool(data.get("is_definition", False)),
            date_references=data.get("date_references", []),
        )
