"""Tests for retrieval backends."""

from rag.chunker import Chunk
from rag.retriever import RetrievalResult


def test_retrieval_result_structure() -> None:
    chunk = Chunk(content="test", metadata={}, index=0)
    result = RetrievalResult(chunk=chunk, score=0.95)
    assert result.score == 0.95
    assert result.chunk.content == "test"


def test_retrieval_result_default_score() -> None:
    chunk = Chunk(content="test", metadata={}, index=0)
    result = RetrievalResult(chunk=chunk, score=0.0)
    assert result.score == 0.0
