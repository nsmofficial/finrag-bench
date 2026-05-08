"""12 retrieval strategies behind one common Retriever interface.

Strategies:
    bm25                  Lexical baseline (rank-bm25)
    dense_openai          Dense vectors via OpenAI text-embedding-3-large
    dense_cohere          Dense vectors via Cohere embed-english-v3.0
    dense_bge             Dense vectors via BAAI/bge-large-en-v1.5
    hybrid_rrf            BM25 + dense fused with reciprocal rank fusion
    hybrid_rerank         hybrid_rrf followed by Cohere rerank-3
    parent_document       Retrieve leaves, expand to parents
    sentence_window       Retrieve sentences, expand to N-sentence windows
    hyde                  Generate hypothetical answer, embed it, search
    multi_query           Generate N paraphrases, fuse results
    decomposition         LLM splits multi-hop query into sub-queries, retrieves each
    contextual            Embeddings include LLM/template context prefix
    graph_rag             Entity-typed graph retrieval over (company, metric, period)
"""

from finrag.retrieval.base import Retriever, RetrievalContext
from finrag.retrieval.bm25 import BM25Retriever
from finrag.retrieval.contextual import ContextualRetriever
from finrag.retrieval.decomposition import QueryDecompositionRetriever
from finrag.retrieval.dense import DenseRetriever
from finrag.retrieval.graph_rag import GraphRAGRetriever
from finrag.retrieval.hybrid import HybridRRFRetriever
from finrag.retrieval.hyde import HyDERetriever
from finrag.retrieval.multi_query import MultiQueryRetriever
from finrag.retrieval.parent_document import ParentDocumentRetriever
from finrag.retrieval.reranker import RerankRetriever
from finrag.retrieval.sentence_window import SentenceWindowRetriever

ALL_STRATEGIES: tuple[str, ...] = (
    "bm25",
    "dense_openai",
    "dense_cohere",
    "dense_bge",
    "hybrid_rrf",
    "hybrid_rerank",
    "parent_document",
    "sentence_window",
    "hyde",
    "multi_query",
    "decomposition",
    "contextual",
    "graph_rag",
)

__all__ = [
    "ALL_STRATEGIES",
    "BM25Retriever",
    "ContextualRetriever",
    "DenseRetriever",
    "GraphRAGRetriever",
    "HybridRRFRetriever",
    "HyDERetriever",
    "MultiQueryRetriever",
    "ParentDocumentRetriever",
    "QueryDecompositionRetriever",
    "RerankRetriever",
    "RetrievalContext",
    "Retriever",
    "SentenceWindowRetriever",
]
