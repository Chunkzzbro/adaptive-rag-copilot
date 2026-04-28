import re
from dataclasses import dataclass, field
from typing import List

import structlog

from .loader import Document

log = structlog.get_logger()


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: str
    page: int = 0
    metadata: dict = field(default_factory=dict)


class SemanticChunker:
    def __init__(self, target_tokens: int = 400, overlap_tokens: int = 50):
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, documents: List[Document]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for doc in documents:
            all_chunks.extend(self._chunk_document(doc))
        log.info("chunking_complete", total_chunks=len(all_chunks))
        return all_chunks

    def _chunk_document(self, doc: Document) -> List[Chunk]:
        sentences = self._split_sentences(doc.content)
        chunk_texts = self._merge_sentences_to_target(sentences)
        return [
            Chunk(
                text=text,
                source=doc.source,
                chunk_id=f"{doc.source}_p{doc.page}_c{i}",
                page=doc.page,
                metadata=doc.metadata,
            )
            for i, text in enumerate(chunk_texts)
        ]

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _estimate_tokens(self, text: str) -> int:
        # ~0.75 words per token is a conservative estimate
        return max(1, int(len(text.split()) / 0.75))

    def _merge_sentences_to_target(self, sentences: List[str]) -> List[str]:
        chunks: List[str] = []
        current: List[str] = []
        current_tokens = 0

        for sentence in sentences:
            s_tokens = self._estimate_tokens(sentence)
            if current_tokens + s_tokens > self.target_tokens and current:
                chunks.append(" ".join(current))
                # Carry overlap: walk backwards collecting up to overlap_tokens
                overlap: List[str] = []
                overlap_tokens = 0
                for s in reversed(current):
                    t = self._estimate_tokens(s)
                    if overlap_tokens + t > self.overlap_tokens:
                        break
                    overlap.insert(0, s)
                    overlap_tokens += t
                current = overlap
                current_tokens = overlap_tokens
            current.append(sentence)
            current_tokens += s_tokens

        if current:
            chunks.append(" ".join(current))

        return chunks
