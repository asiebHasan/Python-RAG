"""RAG evaluation metrics and framework."""

from dataclasses import dataclass, field


@dataclass
class EvalResult:
    """Evaluation result for a single query."""

    query: str
    answer: str
    expected: str
    retrieved_chunks: list[str]
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class EvalReport:
    """Aggregated evaluation report."""

    results: list[EvalResult]
    avg_metrics: dict[str, float] = field(default_factory=dict)
    total_queries: int = 0


class Evaluator:
    """Evaluates RAG pipeline quality."""

    def evaluate_retrieval(
        self,
        query: str,
        retrieved: list[str],
        expected: list[str],
    ) -> dict[str, float]:
        """Compute retrieval precision, recall, and F1."""
        if not expected:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        retrieved_set = set(r.lower().strip() for r in retrieved)
        expected_set = set(e.lower().strip() for e in expected)

        true_positives = len(retrieved_set & expected_set)
        precision = true_positives / len(retrieved_set) if retrieved_set else 0.0
        recall = true_positives / len(expected_set) if expected_set else 0.0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {"precision": precision, "recall": recall, "f1": f1}

    def evaluate_generation(
        self,
        query: str,
        answer: str,
        context: list[str],
        expected: str,
    ) -> dict[str, float]:
        """Compute faithfulness, relevance, and correctness.

        Simple heuristic-based evaluation:
        - faithfulness: what % of answer words appear in context
        - relevance: overlap between answer and expected
        - correctness: overlap between answer and expected (same as relevance for now)
        """
        answer_words = set(answer.lower().split())
        context_words = set(" ".join(context).lower().split())
        expected_words = set(expected.lower().split())

        # Faithfulness: answer words found in context
        if answer_words:
            faithfulness = len(answer_words & context_words) / len(answer_words)
        else:
            faithfulness = 0.0

        # Relevance: answer words found in expected
        if answer_words:
            relevance = len(answer_words & expected_words) / len(answer_words)
        else:
            relevance = 0.0

        # Correctness: expected words found in answer
        if expected_words:
            correctness = len(expected_words & answer_words) / len(expected_words)
        else:
            correctness = 0.0

        return {
            "faithfulness": faithfulness,
            "relevance": relevance,
            "correctness": correctness,
        }

    def run_eval(
        self,
        dataset: list[dict],
        rag_pipeline,
    ) -> EvalReport:
        """Run full evaluation on a dataset.

        Dataset format: [{"query": "...", "expected_answer": "...", "expected_chunks": [...]}]
        """
        results: list[EvalResult] = []

        for item in dataset:
            query = item["query"]
            expected_answer = item.get("expected_answer", "")
            expected_chunks = item.get("expected_chunks", [])

            # Get RAG answer
            rag_result = rag_pipeline.query(query)
            answer = rag_result.answer
            retrieved_chunks = [r.chunk.content for r in rag_result.sources]

            # Evaluate retrieval
            retrieval_metrics = self.evaluate_retrieval(query, retrieved_chunks, expected_chunks)

            # Evaluate generation
            generation_metrics = self.evaluate_generation(
                query, answer, retrieved_chunks, expected_answer
            )

            # Combine metrics
            all_metrics = {**retrieval_metrics, **generation_metrics}

            results.append(
                EvalResult(
                    query=query,
                    answer=answer,
                    expected=expected_answer,
                    retrieved_chunks=retrieved_chunks,
                    metrics=all_metrics,
                )
            )

        # Aggregate
        avg_metrics: dict[str, float] = {}
        if results:
            metric_keys = results[0].metrics.keys()
            for key in metric_keys:
                values = [r.metrics.get(key, 0.0) for r in results]
                avg_metrics[key] = sum(values) / len(values)

        return EvalReport(
            results=results,
            avg_metrics=avg_metrics,
            total_queries=len(results),
        )
