# python-rag

A production-grade Retrieval-Augmented Generation system with built-in evaluation framework.

## Features

- **Multiple chunking strategies** — fixed-size, recursive, AST-aware for code
- **Hybrid search** — semantic (embeddings) + keyword (BM25)
- **Eval framework** — retrieval precision/recall, answer faithfulness, hallucination detection
- **Conversational RAG** — multi-turn with context retention
- **CLI interface** — ingest, query, evaluate from terminal

## Architecture

```
┌─────────────┐     ┌───────────┐     ┌───────────┐     ┌───────────┐
│  Documents   │────▶│  Chunker  │────▶│  Embedder │────▶│   Store   │
└─────────────┘     └───────────┘     └───────────┘     └───────────┘
                                                                   │
                    ┌───────────┐     ┌───────────┐               │
                    │ Generator │◀────│ Retriever │◀──────────────┘
                    └───────────┘     └───────────┘
```

## Setup

```bash
# Install dependencies
uv sync

# Run tests
uv run pytest

# Lint
uv run ruff check src/
```

## Usage

```bash
# Ingest documents
rag ingest ./data/documents/

# Query
rag query "What is the architecture of this system?"

# Evaluate
rag evaluate --dataset ./data/eval/
```

## Design Decisions

See [docs/architecture.md](docs/architecture.md) for detailed rationale.
