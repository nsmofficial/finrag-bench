from __future__ import annotations

import pytest

from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.bm25 import BM25Retriever


@pytest.mark.asyncio
async def test_bm25_retrieves_relevant_chunk_first(toy_chunks):
    retriever = BM25Retriever(RetrievalContext(chunks=toy_chunks))
    out = await retriever.retrieve("What was Apple's net sales in 2023?", top_k=3)
    assert out
    # The chunk explicitly mentioning $383.3 billion should rank first
    assert "383.3" in out[0].chunk.text


@pytest.mark.asyncio
async def test_bm25_filters_apply(toy_chunks):
    retriever = BM25Retriever(RetrievalContext(chunks=toy_chunks))
    out = await retriever.retrieve("revenue", top_k=10, filters={"section_id": "item_8"})
    assert all(rc.chunk.section_id == "item_8" for rc in out)


@pytest.mark.asyncio
async def test_bm25_handles_no_match(toy_chunks):
    retriever = BM25Retriever(RetrievalContext(chunks=toy_chunks))
    out = await retriever.retrieve("zzzzqqqq nonexistent token foo", top_k=3)
    assert out == []
