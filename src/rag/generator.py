"""LLM answer generation with citations."""

from dataclasses import dataclass

from rag.retriever import RetrievalResult


@dataclass
class GeneratedAnswer:
    """An answer with source citations."""

    answer: str
    sources: list[RetrievalResult]
    model: str
    tokens_used: int


class Generator:
    """Generates answers from retrieved context."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    def generate(self, query: str, context: list[RetrievalResult]) -> GeneratedAnswer:
        """Generate an answer given a query and retrieved context."""
        # TODO: Implement LLM generation with prompt template
        return GeneratedAnswer(
            answer="",
            sources=context,
            model=self.model,
            tokens_used=0,
        )
