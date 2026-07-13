"""Embedding generation using HuggingFace Inference API."""

from abc import ABC, abstractmethod

from huggingface_hub import InferenceClient

from rag.chunker import Chunk


class BaseEmbedder(ABC):
    """Base class for embedding providers."""

    @abstractmethod
    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        """Generate embeddings for a list of chunks."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single query."""


class HuggingFaceEmbedder(BaseEmbedder):
    """HuggingFace Inference API embedding provider."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        api_token: str | None = None,
    ) -> None:
        self.model = model
        self.client = InferenceClient(token=api_token)

    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        """Batch embed chunks via HuggingFace feature-extraction API."""
        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]
        embeddings: list[list[float]] = []

        # Process in batches of 32 to avoid rate limits
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_embeddings = self._embed_batch(batch)
            embeddings.extend(batch_embeddings)

        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        result = self._embed_batch([query])
        return result[0] if result else []

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using the feature-extraction pipeline."""
        output = self.client.feature_extraction(
            text=texts,
            model=self.model,
        )

        # output shape: (batch_size, seq_len, hidden_dim)
        # Mean-pool over sequence length to get fixed-size vectors
        import numpy as np

        if isinstance(output, list):
            arr = np.array(output)
        else:
            arr = output

        # Mean pooling over axis 1 (sequence dimension)
        if arr.ndim == 3:
            pooled = arr.mean(axis=1)
        elif arr.ndim == 2:
            pooled = arr
        else:
            pooled = arr.reshape(1, -1)

        return pooled.tolist()
