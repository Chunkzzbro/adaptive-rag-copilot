from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # --- Backend selection ---
    # "claude" = Anthropic API  |  "ollama" = local Ollama
    llm_backend: str = Field("ollama", alias="LLM_BACKEND")
    # "openai" = OpenAI API  |  "ollama" = local Ollama (nomic-embed-text)
    embedding_backend: str = Field("ollama", alias="EMBEDDING_BACKEND")

    # --- Anthropic (used when llm_backend=claude) ---
    anthropic_api_key: str = Field("", alias="ANTHROPIC_API_KEY")
    claude_model: str = "claude-sonnet-4-6"
    claude_utility_model: str = "claude-haiku-4-5-20251001"

    # --- OpenAI embeddings (used when embedding_backend=openai) ---
    openai_api_key: str = Field("", alias="OPENAI_API_KEY")
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dim: int = 1536

    # --- Ollama (used when llm_backend=ollama or embedding_backend=ollama) ---
    ollama_base_url: str = Field("http://localhost:11434/v1", alias="OLLAMA_BASE_URL")
    ollama_chat_model: str = Field("gemma2:9b", alias="OLLAMA_CHAT_MODEL")
    ollama_utility_model: str = Field("gemma2:9b", alias="OLLAMA_UTILITY_MODEL")
    ollama_embed_model: str = Field("nomic-embed-text", alias="OLLAMA_EMBED_MODEL")
    ollama_embed_dim: int = Field(768, alias="OLLAMA_EMBED_DIM")

    # --- Qdrant ---
    # "local" = file-based (no Docker)  |  "remote" = Docker / Qdrant Cloud
    qdrant_mode: str = Field("local", alias="QDRANT_MODE")
    qdrant_local_path: str = Field("data/qdrant", alias="QDRANT_LOCAL_PATH")
    qdrant_url: str = Field("http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field("knowledge_copilot", alias="QDRANT_COLLECTION_NAME")

    # --- SQLite ---
    sqlite_db_path: str = Field("data/metadata.db", alias="SQLITE_DB_PATH")

    # --- Retrieval tuning ---
    top_k_retrieve: int = Field(10, alias="TOP_K_RETRIEVE")
    top_k_rerank: int = Field(5, alias="TOP_K_RERANK")
    confidence_threshold: float = Field(0.6, alias="CONFIDENCE_THRESHOLD")
    max_agent_retries: int = 2

    # --- Chunking ---
    chunk_target_tokens: int = 400
    chunk_overlap_tokens: int = 50

    # --- Logging ---
    log_level: str = Field("INFO", alias="LOG_LEVEL")
    log_file: str = "logs/copilot.jsonl"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "populate_by_name": True}

    @property
    def active_embedding_dim(self) -> int:
        return self.openai_embedding_dim if self.embedding_backend == "openai" else self.ollama_embed_dim

    @property
    def active_embedding_model(self) -> str:
        return self.openai_embedding_model if self.embedding_backend == "openai" else self.ollama_embed_model

    @property
    def active_chat_model(self) -> str:
        return self.claude_model if self.llm_backend == "claude" else self.ollama_chat_model

    @property
    def active_utility_model(self) -> str:
        return self.claude_utility_model if self.llm_backend == "claude" else self.ollama_utility_model


settings = Settings()
