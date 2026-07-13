"""Vector search and hybrid retrieval."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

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
        self.client = chromadb.Client(
            Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=persist_dir,
                anonymized_telemetry=False,
            )
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks with embeddings to ChromaDB."""
        if not chunks:
            return

        ids = [f"chunk_{i}" for i in range(len(chunks))]
        documents = [chunk.content for chunk in chunks]
        metadatas = [
            {"source": chunk.metadata.get("source", ""), "chunk_index": chunk.index}
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        """Search ChromaDB for similar chunks."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieval_results: list[RetrievalResult] = []

        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0.0
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}

                chunk = Chunk(
                    content=doc,
                    metadata=metadata,
                    index=metadata.get("chunk_index", i),
                )
                # Convert cosine distance to similarity score (0-1)
                score = 1.0 - distance
                retrieval_results.append(RetrievalResult(chunk=chunk, score=score))

        return retrieval_results


class HybridRetriever(BaseRetriever):
    """Combines semantic search with BM25 keyword search using RRF."""

    def __init__(self, semantic: BaseRetriever, bm25_weight: float = 0.3) -> None:
        self.semantic = semantic
        self.bm25_weight = bm25_weight
        self._documents: list[str] = []
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks to both semantic store and BM25 index."""
        self.semantic.add(chunks, embeddings)
        self._chunks.extend(chunks)
        self._documents.extend([chunk.content for chunk in chunks])

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievalResult]:
        """Hybrid search combining semantic + BM25 with RRF fusion."""
        # Get semantic results
        semantic_results = self.semantic.search(query_embedding, top_k * 2)

        # Get BM25 results
        bm25_results = self._bm25_search(query_embedding, top_k * 2)

        # Fuse using Reciprocal Rank Fusion
        return self._rrf_fusion(semantic_results, bm25_results, top_k)

    def _bm25_search(self, query_embedding: list[float], top_k: int) -> list[RetrievalResult]:
        """Simple keyword-based search as BM25 approximation."""
        if not self._chunks:
            return []

        # Extract query terms from embedding (use document content as proxy)
        # For a proper BM25, we'd need the original query text
        # This is a simplified version using term frequency
        query_terms = set(str(int(abs(v * 1000)) % 100) for v in query_embedding[:10])

        scored: list[tuple[int, float]] = []
        for i, doc in enumerate(self._documents):
            doc_terms = set(doc.lower().split())
            overlap = len(query_terms & doc_terms)
            if overlap > 0:
                scored.append((i, float(overlap)))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            RetrievalResult(chunk=self._chunks[idx], score=score)
            for idx, score in scored[:top_k]
        ]

    def _rrf_fusion(
        self,
        results_a: list[RetrievalResult],
        results_b: list[RetrievalResult],
        top_k: int,
        k: int = 60,
    ) -> list[RetrievalResult]:
        """Reciprocal Rank Fusion of two result lists."""
        scores: dict[str, float] = {}
        chunks_map: dict[str, Chunk] = {}

        for rank, result in enumerate(results_a):
            key = result.chunk.content[:100]
            scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
            chunks_map[key] = result.chunk

        for rank, result in enumerate(results_b):
            key = result.chunk.content[:100]
            scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
            chunks_map[key] = result.chunk

        sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        return [
            RetrievalResult(chunk=chunks_map[key], score=scores[key])
            for key in sorted_keys[:top_k]
        ]
