"""Tests for the RAG pipeline."""

from rag.config import RAGConfig
from rag.pipeline import RAGPipeline


def test_pipeline_default_config() -> None:
    pipeline = RAGPipeline()
    assert pipeline.config.llm_model == "llama-3.3-70b-versatile"
    assert pipeline.config.chunk_size == 512
    assert pipeline.config.top_k == 5


def test_pipeline_custom_config() -> None:
    config = RAGConfig(chunk_size=256, top_k=10)
    pipeline = RAGPipeline(config)
    assert pipeline.config.chunk_size == 256
    assert pipeline.config.top_k == 10


def test_pipeline_components_initialized() -> None:
    pipeline = RAGPipeline()
    assert pipeline.chunker is not None
    assert pipeline.embedder is not None
    assert pipeline.retriever is not None
    assert pipeline.generator is not None
