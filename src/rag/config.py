"""Configuration using Pydantic settings."""

from pydantic_settings import BaseSettings


class RAGConfig(BaseSettings):
    """Central configuration for the RAG pipeline."""

    model_config = {"env_prefix": "RAG_"}

    # Embedding (HuggingFace)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # LLM (Groq)
    llm_model: str = "llama-3.3-70b-versatile"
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
