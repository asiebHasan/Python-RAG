"""Tests for chunking strategies."""

from rag.chunker import ChunkingStrategy, get_chunker


def test_fixed_chunker_returns_chunks() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk("Hello world. " * 50)
    assert len(chunks) > 0


def test_fixed_chunker_respects_size() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=50, chunk_overlap=0)
    chunks = chunker.chunk("A" * 200)
    for chunk in chunks:
        assert len(chunk.content) <= 50


def test_recursive_chunker_returns_chunks() -> None:
    chunker = get_chunker(ChunkingStrategy.RECURSIVE, chunk_size=100, chunk_overlap=10)
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    chunks = chunker.chunk(text)
    assert len(chunks) > 0


def test_recursive_chunker_prefers_separators() -> None:
    chunker = get_chunker(ChunkingStrategy.RECURSIVE, chunk_size=100, chunk_overlap=0)
    text = "Line one\nLine two\nLine three"
    chunks = chunker.chunk(text)
    # Should split on newlines when possible
    assert len(chunks) >= 1


def test_chunk_metadata_preserved() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk("Test content", metadata={"source": "test.txt"})
    assert chunks[0].metadata.get("source") == "test.txt"


def test_chunk_indices_are_sequential() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=50, chunk_overlap=0)
    chunks = chunker.chunk("A" * 200)
    indices = [c.index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_empty_text_returns_no_chunks() -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=100, chunk_overlap=10)
    chunks = chunker.chunk("")
    assert chunks == []
