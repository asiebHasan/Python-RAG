# python-rag

A production-grade Retrieval-Augmented Generation system with built-in evaluation framework. Uses free APIs (HuggingFace + Groq) — no OpenAI key required.

## Features

- **Multiple chunking strategies** — fixed-size and recursive text splitting
- **Free embeddings** — HuggingFace Inference API (sentence-transformers/all-MiniLM-L6-v2)
- **Free LLM** — Groq API (llama-3.3-70b-versatile)
- **Vector storage** — ChromaDB (local, zero infrastructure)
- **Hybrid search** — semantic + keyword with Reciprocal Rank Fusion
- **Eval framework** — retrieval precision/recall, faithfulness, relevance metrics
- **CLI interface** — ingest, query, evaluate from terminal

## Architecture

```
Documents → Chunker → Embedder → ChromaDB
                                    ↓
Query → Embedder → Retriever → Generator → Answer
```

## Prerequisites

1. **HuggingFace API Token** — free at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. **Groq API Key** — free at [console.groq.com](https://console.groq.com)

## Setup

```bash
# Clone and install
cd python-rag
uv sync

# Set API keys
export HF_API_TOKEN=hf_xxxxx
export GROQ_API_KEY=gsk_xxxxx
```

## Usage

```bash
# Ingest a file
rag ingest data/sample/example.txt

# Ingest a directory
rag ingest ./data/documents/

# Query
rag query "What are design patterns?"

# Evaluate (requires eval dataset in JSON format)
rag evaluate data/eval/dataset.json

# Version
rag version
```

## Eval Dataset Format

```json
[
  {
    "query": "What are design patterns?",
    "expected_answer": "Design patterns are reusable solutions to common problems.",
    "expected_chunks": ["Design patterns are general repeatable solutions..."]
  }
]
```

## Development

```bash
# Run tests
uv run pytest

# Lint
uv run ruff check src/

# Type check
uv run pyright src/
```

## Design Decisions

See [docs/architecture.md](docs/architecture.md) for detailed rationale on:
- Why no LangChain (understanding primitives > calling APIs)
- Why ChromaDB (zero infrastructure for MVP)
- Why hybrid search (semantic misses exact matches)
