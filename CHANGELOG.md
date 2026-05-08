# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog (https://keepachangelog.com/en/1.1.0/),
and this project adheres to Semantic Versioning (https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-05-08

### Added
- Initial public release.
- SEC EDGAR ingestion: rate-limited async client, 50-company sample picker, 10-K/10-Q HTML parser with section detection, table extractor.
- Five chunking strategies: fixed-token, sentence-window, parent-document, semantic, contextual.
- Multi-provider abstractions: LLM (Anthropic, OpenAI, Ollama), embeddings (OpenAI, Cohere, BGE), vector store (Qdrant, FAISS).
- Twelve retrieval strategies behind one interface: BM25, dense (3 embedders), hybrid + RRF, hybrid + rerank, parent-document, sentence-window, HyDE, multi-query, decomposition, contextual, GraphRAG.
- Evaluation harness: recall@k, MRR, nDCG, Cohen's kappa for judge validation, RAGAS-style faithfulness and answer-relevancy.
- LLM-as-judge with verdict labels {correct, partial, wrong, abstain}.
- 50-question smoke evaluation set covering all 6 question categories.
- FastAPI service with `/query`, `/query/stream`, `/retrieve`, `/healthz`.
- Typer CLI: `finrag ingest`, `finrag bench`, `finrag query`, `finrag version`.
- Streamlit dashboard for ad-hoc querying with retrieved-chunk inspection.
- GitHub Actions CI (lint, format, typecheck, unit tests on 3.11 and 3.12) plus a smoke benchmark workflow.
- Docker Compose stack (Qdrant + Postgres + API).
- Design, architecture, and dataset-construction documentation.
