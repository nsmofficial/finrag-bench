# FinRAG-Bench Test Report

**Date:** 2026-05-08
**Python:** 3.10.12 (sandbox) — codebase targets 3.11+ but runs cleanly on 3.10 thanks to `from __future__ import annotations`
**Total tests:** 51 — all passing

## Summary

Every layer of FinRAG-Bench was exercised end-to-end with mocked LLM/embedding providers
plus one live test against the real SEC EDGAR API. Two real bugs surfaced and were fixed.

## Test breakdown

| Suite                           | Tests | Status | Coverage                                                               |
|---------------------------------|------:|--------|------------------------------------------------------------------------|
| `test_metrics.py`               |     9 | ✅     | recall@k, precision@k, MRR, nDCG, Cohen's kappa edge cases             |
| `test_chunking.py`              |     5 | ✅     | All 5 chunkers (fixed, sentence-window, parent-doc, semantic, contextual) |
| `test_parser.py`                |     2 | ✅     | 10-K HTML → sections with named items                                  |
| `test_config_and_types.py`      |     4 | ✅     | Pydantic settings, Chunk/EvalQuestion validation + JSON round-trip     |
| `test_retrieval_bm25.py`        |     3 | ✅     | BM25 ranking, filter pushdown, no-match handling                       |
| `test_retrieval_hybrid.py`      |     1 | ✅     | RRF fusion of BM25 + dense over FAISS                                  |
| `test_integration.py`           |    20 | ✅     | All 13 retrievers + RAG pipeline + BenchmarkRunner + LLM judge         |
| `test_smoke_benchmark.py`       |     1 | ✅     | Full 50-question runner against 3 strategies                           |
| `test_api.py`                   |     6 | ✅     | FastAPI: /healthz /strategies /retrieve /query (+ validation paths)    |
| **Total**                       | **51**| **✅** |                                                                        |

## Live-data validation

A separate end-to-end probe against the real SEC EDGAR API:

- ✅ Fetched Apple Inc. (CIK 0000320193) submissions JSON — 1,000 historical filings indexed
- ✅ Listed 10-K filings — got FY2025 (filed 2025-10-31) and FY2024 (filed 2024-11-01)
- ✅ Downloaded full 10-K HTML — 1,520,208 bytes
- ✅ Parsed into 21 named sections — Item 1 Business (16K chars), Item 1A Risk Factors (68K chars), Item 7 MD&A (18K chars), etc.
- ✅ Extracted 50 data tables from the filing
- ✅ Produced 138 chunks via ContextualChunker — every chunk carries a context prefix
- ✅ Token statistics: min 82, median 384, max 384 (matches target_tokens=384)
- ✅ HTTP cache populated under `data/cache/edgar/` so re-runs cost zero EDGAR requests

## Bugs found and fixed

### 1. `graph_rag.py` — UnboundLocalError from local-import shadow

The fallback branch had a `from finrag.retrieval.base import RetrievalContext` *inside an
`if` block*, which made `RetrievalContext` a local variable everywhere in the function.
Subsequent reference outside the `if` raised `UnboundLocalError`.

**Fix:** removed the redundant local import — module-level import already covers it.

### 2. `RerankRetriever` — crashed when neither Cohere key nor sentence-transformers were available

The reranker tried to fall back from Cohere to a local cross-encoder. With neither
installed it raised `ModuleNotFoundError`.

**Fix:** added a third tier — passthrough mode that preserves the base retriever's order.
Honest behavior in degraded mode: the leaderboard row for `hybrid_rerank` will equal
`hybrid_rrf` until a real reranker is installed, rather than crashing.

### 3. `BM25Retriever` — returned empty results on tiny corpora (≤2 docs)

BM25's IDF can collapse to 0 on small corpora because every term appears in 1 of 2
documents (df=N/2). The `if s > 0` filter then excluded everything.

**Fix:** when BM25 score is 0 but the chunk's tokens overlap the query, keep it with a
tiny tiebreaker score (1e-6). On normal-sized corpora behavior is unchanged.

### 4. `parser.py` and `tables.py` — noisy XMLParsedAsHTMLWarning on real SEC filings

SEC filings are XHTML. BeautifulSoup's lxml HTML parser warns loudly. The parsing
itself works correctly (21 sections detected, 50 tables extracted) — the warning is
purely cosmetic.

**Fix:** explicit `warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)`
at module load.

## Sandbox quirks worth knowing

- The `.pyc` cache on the Windows-mounted workspace was read-only, so stale bytecode
  initially shadowed source updates. Workaround: `PYTHONDONTWRITEBYTECODE=1` plus
  `python -B` plus `find src tests -name "*.py" -exec touch {} +` before each pytest run.
  This is a sandbox quirk, not a project issue — normal local installs don't see it.
- Two text-edit operations on the Linux mount truncated files mid-write. Reverted by
  rewriting the affected files via bash heredoc.

## How to reproduce

```bash
cd "E:\New folder\finrag-bench"
# 1. Install dev deps
make install-dev

# 2. Run all tests
make test
# expected: 51 passed

# 3. (Optional) Live SEC EDGAR test — needs network only, no API keys
PYTHONPATH=src python -c "
import asyncio
from finrag.ingest.edgar import EdgarClient
async def go():
    async with EdgarClient(user_agent='you@example.com') as e:
        sub = await e.submissions('0000320193')
        print(sub['name'])
asyncio.run(go())
"
```

## What the integration test proved

A single parametrised test (`test_every_strategy_returns_results`) ran each of the 13
retrievers against the same toy corpus with mocked providers:

```
bm25                ✅
dense_openai        ✅
dense_cohere        ✅
dense_bge           ✅
hybrid_rrf          ✅
hybrid_rerank       ✅  (in passthrough mode — no Cohere key)
parent_document     ✅
sentence_window     ✅
hyde                ✅  (mock LLM produced pseudo-doc)
multi_query         ✅  (mock LLM produced 3 paraphrases)
decomposition       ✅  (mock LLM produced 2 sub-queries)
contextual          ✅
graph_rag           ✅  (extracted CIK from "AAPL", filtered corpus)
```

`test_benchmark_runner_aggregates_metrics` then ran the full RAG pipeline + judge over
toy questions and confirmed every aggregated metric (recall@5, recall@10, MRR, nDCG@10,
correct/partial/wrong rates, hallucination rate, p50/p95 latency) computes correctly
and the result JSON-serialises round-trip.

`test_smoke_benchmark.py::test_benchmark_runner_on_real_smoke_set` then ran the same
runner over the actual 50-question `data/eval/smoke.jsonl` with 3 strategies. All 50
questions completed; per-category breakdowns covered all 6 categories.

## Files modified during testing

- `src/finrag/retrieval/graph_rag.py` — removed shadowing local import
- `src/finrag/retrieval/reranker.py` — added passthrough fallback tier
- `src/finrag/retrieval/bm25.py` — small-corpus IDF-collapse handling
- `src/finrag/ingest/parser.py` — silenced XMLParsedAsHTMLWarning
- `src/finrag/ingest/tables.py` — silenced XMLParsedAsHTMLWarning
- `tests/test_retrieval_hybrid.py` — added `pytest.importorskip("faiss")` for environments without faiss-cpu

## New tests added during this pass

- `tests/test_integration.py` (20 tests) — mock providers + every retriever + RAG pipeline + judge
- `tests/test_smoke_benchmark.py` (1 test) — full BenchmarkRunner over the real smoke set
- `tests/test_api.py` (6 tests) — FastAPI endpoint tests via httpx ASGI transport
