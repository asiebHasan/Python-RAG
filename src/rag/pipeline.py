"""Orchestrates the full RAG flow."""

from pathlib import Path

from rag.chunker import ChunkingStrategy, get_chunker
from rag.config import RAGConfig
from rag.embedder import HuggingFaceEmbedder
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
        self.embedder = HuggingFaceEmbedder(
            model=self.config.embedding_model,
        )
        self.retriever = ChromaRetriever(
            collection_name=self.config.collection_name,
            persist_dir=self.config.chroma_persist_dir,
        )
        self.generator = Generator(
            model=self.config.llm_model,
            temperature=self.config.llm_temperature,
        )

    def ingest(self, documents: list[str], source: str = "unknown") -> int:
        """Ingest documents into the RAG store. Returns chunk count."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk(doc, metadata={"source": source})
            all_chunks.extend(chunks)

        if not all_chunks:
            return 0

        embeddings = self.embedder.embed_documents(all_chunks)
        self.retriever.add(all_chunks, embeddings)

        return len(all_chunks)

    def ingest_file(self, path: str | Path) -> int:
        """Ingest a single file."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        content = file_path.read_text(encoding="utf-8")
        return self.ingest([content], source=file_path.name)

    def ingest_directory(self, directory: str | Path, extensions: list[str] | None = None) -> int:
        """Ingest all files in a directory."""
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        exts = extensions or [".txt", ".md", ".py", ".json"]
        total_chunks = 0

        for file_path in dir_path.rglob("*"):
            if file_path.suffix in exts and file_path.is_file():
                try:
                    total_chunks += self.ingest_file(file_path)
                except (UnicodeDecodeError, PermissionError):
                    continue

        return total_chunks

    def query(self, question: str) -> GeneratedAnswer:
        """Query the RAG system."""
        query_embedding = self.embedder.embed_query(question)
        results = self.retriever.search(query_embedding, top_k=self.config.top_k)

        # Filter by similarity threshold
        filtered = [r for r in results if r.score >= self.config.similarity_threshold]

        return self.generator.generate(question, filtered)
