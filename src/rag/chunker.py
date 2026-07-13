"""Document chunking strategies."""

from dataclasses import dataclass, field
from enum import Enum


class ChunkingStrategy(Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


@dataclass
class Chunk:
    """A chunk of text with metadata."""

    content: str
    metadata: dict = field(default_factory=dict)
    index: int = 0


class BaseChunker:
    """Base class for chunking strategies."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        raise NotImplementedError


class FixedChunker(BaseChunker):
    """Fixed-size character chunking with overlap."""

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        meta = metadata or {}
        chunks: list[Chunk] = []
        start = 0
        idx = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append(
                    Chunk(
                        content=chunk_text,
                        metadata={**meta, "chunk_index": idx},
                        index=idx,
                    )
                )
                idx += 1

            start += self.chunk_size - self.chunk_overlap

        return chunks


class RecursiveChunker(BaseChunker):
    """Recursive text splitting by separators."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators or ["\n\n", "\n", ". ", " "]

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        meta = metadata or {}
        raw_chunks = self._split_recursive(text, self.separators)
        chunks: list[Chunk] = []

        for idx, chunk_text in enumerate(raw_chunks):
            if chunk_text.strip():
                chunks.append(
                    Chunk(
                        content=chunk_text,
                        metadata={**meta, "chunk_index": idx, "total_chunks": len(raw_chunks)},
                        index=idx,
                    )
                )

        return chunks

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        sep = separators[0] if separators else None
        remaining_seps = separators[1:] if len(separators) > 1 else []

        if sep is None:
            return self._split_by_size(text)

        parts = text.split(sep)
        result: list[str] = []
        current = ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    result.extend(self._split_recursive(current, remaining_seps))
                current = part

        if current:
            result.extend(self._split_recursive(current, remaining_seps))

        return result

    def _split_by_size(self, text: str) -> list[str]:
        chunks: list[str] = []
        start = 0
        while start < len(text):
            chunks.append(text[start : start + self.chunk_size])
            start += self.chunk_size - self.chunk_overlap
        return chunks


def get_chunker(
    strategy: ChunkingStrategy,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> BaseChunker:
    """Factory for chunking strategies."""
    match strategy:
        case ChunkingStrategy.FIXED:
            return FixedChunker(chunk_size, chunk_overlap)
        case ChunkingStrategy.RECURSIVE:
            return RecursiveChunker(chunk_size, chunk_overlap)
        case _:
            raise ValueError(f"Unknown strategy: {strategy}")
