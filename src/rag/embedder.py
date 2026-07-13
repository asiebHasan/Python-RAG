"""Embedding generation using local sentence-transformers."""

from abc import ABC, abstractmethod

from sentence_transformers import SentenceTransformer

from rag.chunker import Chunk


class BaseEmbedder(ABC):
    """Base class for embedding providers."""

    @abstractmethod
    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        """Generate embeddings for a list of chunks."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single query."""


class LocalEmbedder(BaseEmbedder):
    """Local embedding provider using sentence-transformers."""

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first use."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        """Embed chunks using the local model."""
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        embedding = self.model.encode([query], show_progress_bar=False)
        return embedding[0].tolist()
