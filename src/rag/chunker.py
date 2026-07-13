"""Document chunking strategies."""

from dataclasses import dataclass
from enum import Enum


class ChunkingStrategy(Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


@dataclass
class Chunk:
    """A chunk of text with metadata."""

    content: str
    metadata: dict
    index: int


class BaseChunker:
    """Base class for chunking strategies."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        raise NotImplementedError


class FixedChunker(BaseChunker):
    """Fixed-size character chunking."""

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        # TODO: Implement fixed-size chunking
        return []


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
        # TODO: Implement recursive chunking
        return []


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
