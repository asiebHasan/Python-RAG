"""Tests for retrieval backends."""

from rag.retriever import ChromaRetriever, RetrievalResult


def test_retrieval_result_structure() -> None:
    result = RetrievalResult(chunk=None, score=0.95)  # type: ignore[arg-type]
    assert result.score == 0.95
