"""GraphRAG-style entity-typed retrieval.

Approach (deliberately lightweight - full GraphRAG is its own project):
  1. Extract entities from the query (CIK / ticker / fiscal period / metric keyword).
  2. Pre-filter the candidate chunk universe to those matching the structured filters.
  3. Run dense retrieval on the filtered universe.

This isolates the value of structured pre-filtering from pure semantic retrieval - a
recurring pattern in financial RAG where queries carry strong entity signals.
"""

from __future__ import annotations

import re
from typing import Any

from finrag.ingest.sample import SAMPLE_COMPANIES
from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.bm25 import BM25Retriever
from finrag.types import RetrievedChunk


_FY_RE = re.compile(r"\b(FY\d{4}|fiscal\s+year\s+\d{4}|FY\s*\d{2,4}|20\d{2})\b", re.IGNORECASE)
_QTR_RE = re.compile(r"\bQ([1-4])\s*20\d{2}\b", re.IGNORECASE)
_TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")


class GraphRAGRetriever(Retriever):
    name = "graph_rag"

    def __init__(self, ctx: RetrievalContext) -> None:
        super().__init__(ctx)
        self._ticker_to_cik = {c.ticker: c.cik for c in SAMPLE_COMPANIES}
        self._name_to_cik = {c.name.lower(): c.cik for c in SAMPLE_COMPANIES}

    def _extract_entities(self, query: str) -> dict[str, Any]:
        out: dict[str, Any] = {}

        for tok in _TICKER_RE.findall(query):
            if tok in self._ticker_to_cik:
                out["cik"] = self._ticker_to_cik[tok]
                break
        if "cik" not in out:
            ql = query.lower()
            for name, cik in self._name_to_cik.items():
                key = name.split()[0]
                if len(key) > 3 and key in ql:
                    out["cik"] = cik
                    break

        m = re.search(r"20\d{2}", query)
        if m:
            try:
                out["fiscal_year"] = int(m.group(0))
            except ValueError:
                pass

        q = _QTR_RE.search(query)
        if q:
            out["fiscal_period"] = f"Q{q.group(1)}"
        elif re.search(r"\b(annual|10-?K|fiscal year)\b", query, re.IGNORECASE):
            out["fiscal_period"] = "FY"

        return out

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        entity_filters = self._extract_entities(query)
        merged: dict[str, Any] = {**entity_filters, **(filters or {})}

        subset = [
            c for c in self.ctx.chunks if all(getattr(c, k, None) == v for k, v in merged.items())
        ]
        if not subset:
            results = await BM25Retriever(self.ctx).retrieve(query, top_k=top_k)
            return [r.model_copy(update={"retriever_name": self.name}) for r in results]

        sub_ctx = RetrievalContext(
            chunks=subset,
            vector_store=self.ctx.vector_store,
            collection=self.ctx.collection,
            embedder=self.ctx.embedder,
            llm=self.ctx.llm,
            extras=self.ctx.extras,
        )
        results = await BM25Retriever(sub_ctx).retrieve(query, top_k=top_k)
        return [r.model_copy(update={"retriever_name": self.name}) for r in results]
