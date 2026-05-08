"""Build a retriever by strategy name. Used by CLI / benchmark runner."""

from __future__ import annotations

from finrag.retrieval.base import RetrievalContext, Retriever


def build_retriever(name: str, ctx: RetrievalContext) -> Retriever:
    name = name.lower()
    if name == "bm25":
        from finrag.retrieval.bm25 import BM25Retriever

        return BM25Retriever(ctx)
    if name in {"dense_openai", "dense_cohere", "dense_bge", "dense"}:
        from finrag.retrieval.dense import DenseRetriever

        return DenseRetriever(ctx, name=name)
    if name == "hybrid_rrf":
        from finrag.retrieval.hybrid import HybridRRFRetriever

        return HybridRRFRetriever(ctx)
    if name == "hybrid_rerank":
        from finrag.retrieval.hybrid import HybridRRFRetriever
        from finrag.retrieval.reranker import RerankRetriever

        return RerankRetriever(ctx, HybridRRFRetriever(ctx))
    if name == "parent_document":
        from finrag.retrieval.parent_document import ParentDocumentRetriever

        return ParentDocumentRetriever(ctx)
    if name == "sentence_window":
        from finrag.retrieval.sentence_window import SentenceWindowRetriever

        return SentenceWindowRetriever(ctx)
    if name == "hyde":
        from finrag.retrieval.hyde import HyDERetriever

        return HyDERetriever(ctx)
    if name == "multi_query":
        from finrag.retrieval.multi_query import MultiQueryRetriever

        return MultiQueryRetriever(ctx)
    if name == "decomposition":
        from finrag.retrieval.decomposition import QueryDecompositionRetriever

        return QueryDecompositionRetriever(ctx)
    if name == "contextual":
        from finrag.retrieval.contextual import ContextualRetriever

        return ContextualRetriever(ctx)
    if name == "graph_rag":
        from finrag.retrieval.graph_rag import GraphRAGRetriever

        return GraphRAGRetriever(ctx)
    raise ValueError(f"unknown retrieval strategy: {name}")
