"""Streamlit dashboard for FinRAG-Bench. Run with: `streamlit run dashboard/app.py`.

Usage flow:
  1. Pick a strategy and a top-k.
  2. Type a financial question.
  3. See the streamed answer + retrieved chunks with relevance scores.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import streamlit as st

from finrag.config import get_settings
from finrag.embeddings.factory import build_embedder
from finrag.generation.pipeline import RAGPipeline
from finrag.llm.factory import build_llm
from finrag.retrieval import ALL_STRATEGIES
from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.factory import build_retriever
from finrag.types import Chunk
from finrag.vectorstore.factory import build_vector_store


st.set_page_config(page_title="FinRAG-Bench", page_icon="📊", layout="wide")
st.title("📊 FinRAG-Bench")
st.caption("Benchmarked RAG over SEC 10-K and 10-Q filings.")


@st.cache_resource(show_spinner="Loading indexed corpus...")
def load_context() -> RetrievalContext | None:
    chunks_path = Path("data/cache/chunks.jsonl")
    if not chunks_path.exists():
        return None
    chunks = [
        Chunk.model_validate_json(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    settings = get_settings()
    return RetrievalContext(
        chunks=chunks,
        vector_store=build_vector_store(),
        embedder=build_embedder(settings.finrag_default_embedder),
        llm=build_llm(settings.finrag_default_llm),
    )


ctx = load_context()
if ctx is None:
    st.warning("No indexed corpus found. Run `finrag ingest --sample` first.")
    st.stop()

with st.sidebar:
    st.header("Configuration")
    strategy = st.selectbox("Strategy", ALL_STRATEGIES, index=ALL_STRATEGIES.index("hybrid_rerank"))
    top_k = st.slider("top_k", 1, 20, 6)
    st.metric("Indexed chunks", len(ctx.chunks))

question = st.text_input(
    "Ask a question about SEC filings:",
    placeholder="e.g. How did Tesla's gross margin change between Q2 2023 and Q2 2024?",
)

if question:
    retriever = build_retriever(strategy, ctx)
    pipeline = RAGPipeline(retriever=retriever, llm=ctx.llm, top_k=top_k)

    with st.spinner(f"Retrieving + generating with {strategy}..."):
        result = asyncio.run(pipeline.answer("dashboard", question))

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Answer")
        st.write(result.answer)
        st.caption(f"Model: {result.model}  •  Latency: {result.latency_ms:.0f} ms")

    with col2:
        st.subheader("Retrieved chunks")
        for rc in result.retrieved:
            with st.expander(
                f"[{rc.rank}] {rc.chunk.form} {rc.chunk.fiscal_year}{rc.chunk.fiscal_period} "
                f"§{rc.chunk.section_id}  •  score={rc.score:.3f}"
            ):
                st.write(rc.chunk.text)
                st.caption(f"chunk_id: `{rc.chunk.chunk_id}`")
