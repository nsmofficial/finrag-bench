# Design Document

## Goal

Build a reproducible, domain-specific RAG benchmark for SEC 10-K and 10-Q filings that
isolates the contribution of each engineering decision (chunking, embedding model,
retrieval strategy, reranker, query transformation, generator) to end-to-end accuracy.

## Why SEC filings

1. **Public-domain corpus.** No licensing risk, no scraping ambiguity, full audit trail.
2. **Structured metadata.** CIK, accession number, fiscal year, item codes — every chunk
   carries these on its provenance tags, so retrieval can be filtered exactly.
3. **Hard for naive RAG.** Answers cross sections (Item 7 narrative + Item 8 tables),
   span fiscal periods, and contain numerics whose precision matters.
4. **High commercial value.** Every MNC bank, asset manager, and consultancy is racing to
   build this in-house. The benchmark targets the deployment domain directly.

## Architecture (10,000-foot view)

```
                        ┌─────────────────────────┐
       SEC EDGAR ───►   │   ingest/                │
                        │   ├── EdgarClient (rate-limited)
                        │   ├── FilingParser (HTML → Sections)
                        │   └── TableExtractor
                        └────────────┬─────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │   chunking/              │ ←── ChunkingConfig
                        │   5 strategies (fixed,   │
                        │   sentence-window,       │
                        │   parent-doc, semantic,  │
                        │   contextual)            │
                        └────────────┬─────────────┘
                                     ▼
   ┌────────────────────┐   ┌─────────────────────────┐   ┌────────────┐
   │   embeddings/      │──►│   vectorstore/           │◄──│ Postgres   │
   │   OpenAI/Cohere/BGE│   │   Qdrant (prod) | FAISS  │   │ (metadata) │
   └────────────────────┘   └────────────┬─────────────┘   └────────────┘
                                         ▼
                        ┌─────────────────────────┐
                        │   retrieval/             │
                        │   12 strategies          │
                        └────────────┬─────────────┘
                                     ▼
   ┌────────────────────┐   ┌─────────────────────────┐
   │   llm/             │──►│   generation/            │
   │   Anthropic/OpenAI │   │   RAGPipeline            │
   │   /Ollama          │   └────────────┬─────────────┘
   └────────────────────┘                ▼
                        ┌─────────────────────────┐
                        │   evaluation/            │
                        │   metrics + judge        │──► JSON leaderboard
                        └─────────────────────────┘
                                     ▲
                        ┌─────────────┴───────────┐
                        │                           │
                ┌───────────────┐         ┌──────────────┐
                │  api/ (FastAPI)│        │  cli/ (typer) │
                │  /query        │        │  finrag bench │
                │  /retrieve     │        │  finrag query │
                │  /healthz      │        └──────────────┘
                └───────────────┘
                        ▲
                        │
                ┌───────────────┐
                │ dashboard/    │
                │ (Streamlit)   │
                └───────────────┘
```

## Key design decisions

### 1. Provider abstractions are descriptor strings, not classes

Anywhere the user picks a model, the format is `provider:model` — `anthropic:claude-sonnet-4-6`,
`openai:text-embedding-3-large`, `ollama:llama3.1:8b`. The factory functions
(`build_llm`, `build_embedder`, `build_vector_store`) parse the descriptor and import
the concrete class lazily. This means a missing SDK or API key only fails at runtime
for the providers that are actually invoked, never at import time.

### 2. Retrieval has one interface; strategies compose

Every retriever implements `Retriever.retrieve(query, top_k, filters) → list[RetrievedChunk]`.
Hybrid retrievers wrap two underlying retrievers; the reranker wraps any base retriever.
The factory in `retrieval/factory.py` is the only place that names are resolved, so adding
a 13th strategy is a single-file change.

### 3. Evaluation is decoupled from inference

`BenchmarkRunner` takes any `RAGPipeline`. The pipeline takes any `Retriever` and any
`LLM`. The runner only knows about retrieved chunk ids vs gold ids and judge labels.
This means we can A/B the *generator* (Claude vs GPT-4 vs Llama) on a fixed retrieval
strategy by swapping the `llm=` argument, and report the gap in `correct_rate`.

### 4. The judge is validated, not trusted

`evaluation/metrics.py:cohens_kappa` exists specifically so we can compute agreement
between the LLM judge and a human-labeled subset. The README commits to publishing
the kappa for every leaderboard run, and the harness refuses to publish if it drops
below 0.80. This is the part senior interviewers ask about most.

### 5. Caching is committed to the repo

`data/cache/edgar/` and `data/cache/embeddings/` are gitignored *contents* but kept as
directories so reviewers can re-derive results locally without re-paying for SEC fetches
or embedding API calls. We commit only the cached *seed* data when needed.

## Open trade-offs (worth discussing in interviews)

- **Single-process, in-memory index for the eval set.** Fine for ≤ 600 filings ≈ ~50K
  chunks. Production would push every chunk into Qdrant + Postgres metadata and load
  only chunk IDs into memory. The `FaissStore` is a knob you can flip with one env var.
- **Token budget for context.** We cap the prompt at 6K tokens by default; this is a
  speed/accuracy lever that matters most for `parent_document` and `decomposition`.
  The benchmark reports latency separately so the trade-off is visible.
- **No hierarchical retrieval (yet).** A tree-like router (sector → company → period
  → section) would beat flat retrieval on `aggregation` questions but doubles
  implementation cost. Staged for v0.2.
