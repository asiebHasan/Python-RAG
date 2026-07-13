"""Vector search and hybrid retrieval."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from rag.chunker import Chunk


@dataclass
class RetrievalResult:
    """A retrieval result with score."""

    chunk: Chunk
    score: float


class BaseRetriever(ABC):
    """Base class for retrieval backends."""

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks with embeddings to the store."""

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        """Search for similar chunks."""


class ChromaRetriever(BaseRetriever):
    """ChromaDB vector store backend."""

    def __init__(self, collection_name: str = "documents", persist_dir: str = "./chroma_db") -> None:
        self.collection_name = collection_name
        self.persist_dir = persist_dir

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        # TODO: Implement ChromaDB add
        pass

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        # TODO: Implement ChromaDB search
        return []


class HybridRetriever(BaseRetriever):
    """Combines semantic search with BM25 keyword search."""

    def __init__(self, semantic: BaseRetriever, bm25_weight: float = 0.3) -> None:
        self.semantic = semantic
        self.bm25_weight = bm25_weight

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.semantic.add(chunks, embeddings)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        # TODO: Implement hybrid search with RRF fusion
        return self.semantic.search(query_embedding, top_k)
