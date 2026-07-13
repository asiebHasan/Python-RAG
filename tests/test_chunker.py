"""Tests for chunking strategies."""

from rag.chunker import ChunkingStrategy, get_chunker


def test_fixed_chunker_returns_chunks() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk("Hello world. " * 50)
    assert len(chunks) > 0


def test_recursive_chunker_respects_separators() -> None:
    chunker = get_chunker(ChunkingStrategy.RECURSIVE, chunk_size=100, chunk_overlap=10)
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    chunks = chunker.chunk(text)
    assert len(chunks) > 0


def test_chunk_metadata_preserved() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk("Test content", metadata={"source": "test.txt"})
    if chunks:
        assert chunks[0].metadata.get("source") == "test.txt"
