"""Orchestrates the full RAG flow."""

from rag.chunker import ChunkingStrategy, get_chunker
from rag.config import RAGConfig
from rag.embedder import OpenAIEmbedder
from rag.generator import GeneratedAnswer, Generator
from rag.retriever import ChromaRetriever


class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.chunker = get_chunker(
            ChunkingStrategy.RECURSIVE,
            self.config.chunk_size,
            self.config.chunk_overlap,
        )
        self.embedder = OpenAIEmbedder(
            self.config.embedding_model,
            self.config.embedding_dimensions,
        )
        self.retriever = ChromaRetriever(
            self.config.collection_name,
            self.config.chroma_persist_dir,
        )
        self.generator = Generator(
            self.config.llm_model,
            self.config.llm_temperature,
        )

    def ingest(self, documents: list[str]) -> int:
        """Ingest documents into the RAG store. Returns chunk count."""
        # TODO: Implement full ingest flow
        return 0

    def query(self, question: str) -> GeneratedAnswer:
        """Query the RAG system."""
        # TODO: Implement query flow
        return self.generator.generate(question, [])

    def ingest_file(self, path: str) -> int:
        """Ingest a single file."""
        # TODO: Read file and ingest
        return 0
