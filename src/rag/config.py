"""Configuration using Pydantic settings."""

from pydantic_settings import BaseSettings


class RAGConfig(BaseSettings):
    """Central configuration for the RAG pipeline."""

    model_config = {"env_prefix": "RAG_"}

    # Embedding
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval
    top_k: int = 5
    similarity_threshold: float = 0.7

    # Storage
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "documents"
