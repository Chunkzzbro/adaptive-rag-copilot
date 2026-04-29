import uuid
from typing import List

import structlog
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from .chunker import Chunk
from config.settings import settings

log = structlog.get_logger()


class Embedder:
    # Defensive cap on per-text length sent to the embedding model. nomic-embed-text
    # on Ollama defaults to a 2048-token context, and dense PDF content can tokenize
    # far higher than our word-count estimate suggests. ~3000 chars stays safely
    # under 2048 tokens even for the densest text.
    _MAX_EMBED_CHARS = 3000

    def __init__(self):
        if settings.qdrant_mode == "local":
            self.qdrant = QdrantClient(path=settings.qdrant_local_path)
        else:
            self.qdrant = QdrantClient(url=settings.qdrant_url)

        if settings.embedding_backend == "openai":
            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or switch EMBEDDING_BACKEND=ollama.")
            self._client = OpenAI(api_key=settings.openai_api_key)
        else:
            # Ollama exposes an OpenAI-compatible API — no extra SDK needed
            self._client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")

        self._model = settings.active_embedding_model
        self._dim = settings.active_embedding_dim
        self._ensure_collection()

        log.info(
            "embedder_initialized",
            backend=settings.embedding_backend,
            model=self._model,
            dim=self._dim,
        )

    def embed_and_store(self, chunks: List[Chunk], contextual: bool = False) -> None:
        if contextual:
            texts = [self._prepend_context(chunk) for chunk in chunks]
            log.info("contextual_retrieval_enabled", chunks=len(chunks))
        else:
            texts = [chunk.text for chunk in chunks]
        embeddings = self._embed_batch(texts)
        self._upsert_to_qdrant(chunks, embeddings)
        log.info("chunks_stored", count=len(chunks), contextual=contextual)

    def _prepend_context(self, chunk: Chunk) -> str:
        prompt = (
            f"Give a one-sentence summary of what this text chunk is about, "
            f"to help with retrieval. Then output the original text.\n\n"
            f"Text:\n{chunk.text}\n\nContext summary + original text:"
        )
        if settings.llm_backend == "claude":
            import anthropic
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            response = client.messages.create(
                model=settings.claude_utility_model,
                max_tokens=256,
                messages=[{"role": "user", "content": prompt}],
            )
            context = response.content[0].text
        else:
            client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
            response = client.chat.completions.create(
                model=settings.ollama_utility_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
            )
            context = response.choices[0].message.content
        return f"{context}\n\n{chunk.text}"

    def embed_query(self, query: str) -> List[float]:
        safe = query[: self._MAX_EMBED_CHARS]
        response = self._client.embeddings.create(model=self._model, input=safe)
        return response.data[0].embedding

    def _embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        safe_texts = [t[: self._MAX_EMBED_CHARS] for t in texts]
        embeddings: List[List[float]] = []
        for i in range(0, len(safe_texts), batch_size):
            batch = safe_texts[i : i + batch_size]
            response = self._client.embeddings.create(model=self._model, input=batch)
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.qdrant.get_collections().collections}
        if settings.qdrant_collection not in existing:
            self.qdrant.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )
            log.info("qdrant_collection_created", name=settings.qdrant_collection, dim=self._dim)

    def _upsert_to_qdrant(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector=embedding,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]
        self.qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
        log.info("qdrant_upserted", count=len(points))
