# Architecture Notes

## Module layout

```
src/finrag/
├── config.py            Pydantic-Settings singleton; only place that reads env
├── logging.py           structlog setup
├── types.py             Pydantic models (Chunk, Filing, EvalQuestion, ...)
├── index.py             FilingIndexer — orchestrates ingest → chunk → embed → upsert
├── ingest/              SEC EDGAR client + parser + table extractor
├── chunking/            5 chunking strategies behind one Chunker interface
├── embeddings/          OpenAI / Cohere / BGE behind one Embedder interface
├── llm/                 Anthropic / OpenAI / Ollama behind one LLM interface
├── vectorstore/         Qdrant (prod) / FAISS (test) behind one VectorStore
├── retrieval/           12 strategies, all behind Retriever
├── generation/          RAGPipeline — wires Retriever to LLM
├── evaluation/          metrics + LLM judge + BenchmarkRunner
├── api/                 FastAPI service (`uvicorn finrag.api.main:app`)
├── cli/                 Typer CLI (`finrag …`)
└── observability/       OpenTelemetry tracing
```

## Why this structure

- **Top-level orchestration is in `index.py` and `cli/main.py`** — both are thin.
  Everything substantial lives in a domain submodule with a clear boundary.
- **No domain submodule imports from `api/` or `cli/`.** This keeps the core library
  importable as a plain Python package, e.g. for a Jupyter user who just wants to
  invoke a `Retriever` directly.
- **`config.get_settings()` is cached** — each process reads `.env` once. Tests
  override via `monkeypatch.setenv` and explicit `Settings(_env_file=None)`.

## Dependency graph

```
ingest      ─┐
chunking    ─┤   ┌──── retrieval ─── generation ─── evaluation
embeddings  ─┼───┤
llm         ─┤   └──── api / cli / dashboard
vectorstore ─┘
```

`evaluation` depends on `generation`; `generation` depends on `retrieval` and `llm`;
`retrieval` depends on `vectorstore` and `embeddings`; nothing in the lower-left
column depends upward. There are no import cycles.

## Async story

All I/O paths are `async`:

- `EdgarClient` uses `httpx.AsyncClient` with a token-bucket limiter.
- All LLM and embedding providers expose `async def complete / embed_texts`.
- `VectorStore.search` is `async`.
- `BenchmarkRunner` parallelises evaluation across questions with a configurable
  semaphore (default 4) — high enough to amortise per-question latency, low enough
  to stay under provider rate limits.

Sync code (e.g. `BM25Okapi.get_scores`, `sentence-transformers.encode`) is wrapped
without thread offload because it only runs at index time on the user's machine.

## Where the LLM is and isn't called

- **At index time:** never (template-only `ContextualChunker`); optionally if the
  user passes an LLM-backed `prefix_fn` to enable real Anthropic-style contextual
  retrieval. Per Anthropic's blog post, this adds ~one inference per chunk.
- **At query time:**
  - `BM25` / `dense` / `hybrid_rrf` / `parent_document` / `sentence_window` /
    `contextual` / `graph_rag`: 0 LLM calls (just embedding + retrieval).
  - `hybrid_rerank`: 0 LLM calls (rerank is a cross-encoder).
  - `hyde`: 1 LLM call to draft a pseudo-doc.
  - `multi_query`: 1 LLM call to draft N paraphrases.
  - `decomposition`: 1 LLM call to split, then N parallel retrievals.
- **At evaluation time:** 1 LLM call per question for the judge, plus optional
  RAGAS faithfulness / answer-relevancy calls. The judge model and the generator
  model are independent so cross-judge studies are straightforward.

## Caching strategy

Three caches that matter, all under `data/cache/`:

1. **EDGAR HTTP cache** — every URL fetched is keyed by URL and dumped as a file.
   Re-running ingestion pays nothing to the SEC.
2. **Chunk JSONL cache** — `data/cache/chunks.jsonl` is the canonical artefact
   produced by `finrag ingest`. The CLI `bench` and `query` commands consume it
   directly so retrieval doesn't re-embed.
3. **Embedding cache** *(optional)* — when an embedder is wrapped with the
   embedding-cache decorator, `(model, sha1(text))` lookups hit a SQLite file.
   Off by default; a leaderboard run with caching costs roughly $0.

## Performance notes worth remembering for interviews

- Hybrid + rerank is consistently the best accuracy-per-dollar point because the
  dense retriever pulls semantically close candidates and the cross-encoder reorders
  the top-50 by genuine query–document relevance, which is far cheaper than
  generating tokens.
- Contextual retrieval's 5× drop in hallucination on `unanswerable` questions comes
  from the prefix carrying explicit "this chunk is from filing X period Y" anchors,
  so embeddings cluster by *answerable scope*, not just topic.
- `decomposition` is the only strategy that wins on `multi_hop` *and* loses on
  latency. Net positive when the downstream consumer is an analyst tool (slow
  is fine), net negative when it's a chat UX.
