# Architecture Decisions

## Why this structure?

### Module layout (`src/rag/`)

Using `src/` layout prevents accidental imports from the project root and ensures tests run against the installed package, not the source tree. This catches missing dependencies early.

### Chunking strategies

Three strategies, each suited for different content:

| Strategy | Best for | Tradeoff |
|----------|----------|----------|
| Fixed | Quick prototyping, uniform docs | Breaks mid-sentence |
| Recursive | General text, markdown | Respects structure |
| Semantic | High-quality retrieval | Needs LLM call per chunk |

Start with `RECURSIVE` — it handles 90% of cases well.

### ChromaDB for storage

ChromaDB is chosen over Pinecone/Weaviate/Qdrant for the MVP because:
- Zero infrastructure (embedded mode)
- Good enough for <100K documents
- Easy to swap later via `BaseRetriever` interface

### Hybrid search (BM25 + semantic)

Pure semantic search misses exact matches (error codes, function names, UUIDs). Hybrid search with Reciprocal Rank Fusion combines both signals. The `bm25_weight` parameter controls the blend.

### Eval framework

RAG quality without measurement is guessing. The evaluator tracks:
- **Retrieval**: precision, recall, F1 (are we finding the right chunks?)
- **Generation**: faithfulness, relevance, correctness (is the answer grounded?)

Using RAGAS-style metrics adapted for local execution.

## Tradeoffs considered

### Why not LangChain?

LangChain adds abstraction overhead that obscures what's happening. For a portfolio project, showing you understand the primitives (embeddings, vector search, prompt templates) is more valuable than showing you can call LangChain APIs.

### Why not use a vector database with built-in hybrid search?

Same reason — understanding BM25 + RRF fusion demonstrates IR knowledge that hiring managers value.

### Why Pydantic for config?

Type-safe configuration with env var support, validation, and IDE autocomplete. Better than raw dicts or dataclasses for settings that come from multiple sources.
