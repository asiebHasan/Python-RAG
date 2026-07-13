"""LLM answer generation using Groq API."""

from dataclasses import dataclass

from groq import Groq

from rag.retriever import RetrievalResult

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Rules:
1. Only use information from the provided context to answer.
2. If the context doesn't contain enough information, say so clearly.
3. Cite which source(s) you used by referencing the document name.
4. Be concise and accurate."""

USER_PROMPT_TEMPLATE = """Context:
{context}

Question: {question}

Answer based on the context above:"""


@dataclass
class GeneratedAnswer:
    """An answer with source citations."""

    answer: str
    sources: list[RetrievalResult]
    model: str
    tokens_used: int


class Generator:
    """Generates answers from retrieved context using Groq."""

    def __init__(self, model: str = "llama-3.3-70b-versatile", temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature
        self.client = Groq()

    def generate(self, query: str, context: list[RetrievalResult]) -> GeneratedAnswer:
        """Generate an answer given a query and retrieved context."""
        if not context:
            return GeneratedAnswer(
                answer="No relevant context found to answer this question.",
                sources=[],
                model=self.model,
                tokens_used=0,
            )

        # Build context string with source references
        context_parts = []
        for i, result in enumerate(context, 1):
            source = result.chunk.metadata.get("source", f"Source {i}")
            context_parts.append(f"[{i}] ({source}) {result.chunk.content}")

        context_str = "\n\n".join(context_parts)

        # Call Groq API
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(
                        context=context_str, question=query
                    ),
                },
            ],
        )

        answer = response.choices[0].message.content or ""
        tokens_used = response.usage.total_tokens if response.usage else 0

        return GeneratedAnswer(
            answer=answer,
            sources=context,
            model=self.model,
            tokens_used=tokens_used,
        )
