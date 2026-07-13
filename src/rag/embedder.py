"""Embedding generation for documents and queries."""

from abc import ABC, abstractmethod

from rag.chunker import Chunk


class BaseEmbedder(ABC):
    """Base class for embedding providers."""

    @abstractmethod
    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        """Generate embeddings for a list of chunks."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single query."""


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI embedding provider."""

    def __init__(self, model: str = "text-embedding-3-small", dimensions: int = 1536) -> None:
        self.model = model
        self.dimensions = dimensions

    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        # TODO: Implement OpenAI document embedding
        return []

    def embed_query(self, query: str) -> list[float]:
        # TODO: Implement OpenAI query embedding
        return []
