from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration. Every field can be overridden via a ``RAG_``-prefixed
    environment variable or a local ``.env`` file (see ``.env.example``)."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # --- LLM (Llama 3.x served by Ollama, via LangChain's ChatOllama) ---
    # 8B for commodity hardware; set RAG_LLM_MODEL=llama3.3:70b for the 70B tier.
    llm_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192  # tokens of context handed to the model
    max_tokens: int = 2048  # generation cap (Ollama num_predict)

    # --- Embeddings / re-ranking (local ONNX models via fastembed; no GPU needed) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Qdrant (dense vector search) ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "advanced_rag_children"

    # --- Neo4j (Graph-RAG) ---
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "please-change-me"
    graph_enabled: bool = True

    # --- Chunking ---
    parent_chunk_size: int = 2000
    parent_chunk_overlap: int = 200
    child_chunk_size: int = 400
    child_chunk_overlap: int = 50
    semantic_chunking_enabled: bool = True
    semantic_breakpoint_percentile: float = 90.0
    semantic_min_chunk_chars: int = 120

    # --- Hybrid retrieval ---
    dense_top_k: int = 20
    bm25_top_k: int = 20
    graph_top_k: int = 8
    rrf_k: int = 60
    rerank_enabled: bool = True
    final_top_n: int = 5

    # --- Multi-turn conversation memory ---
    memory_max_turns: int = 20
    memory_ttl_seconds: int = 6 * 3600

    # --- Storage ---
    docstore_path: str = "data/docstore.sqlite3"

    # --- Enterprise governance ---
    pii_masking_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
