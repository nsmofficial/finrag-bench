"""`finrag` command-line entry point."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from finrag import __version__
from finrag.config import get_settings
from finrag.evaluation.dataset import load_questions, load_smoke
from finrag.evaluation.llm_judge import LLMJudge
from finrag.evaluation.runner import BenchmarkRunner, write_summary
from finrag.generation.pipeline import RAGPipeline
from finrag.ingest.edgar import EdgarClient
from finrag.ingest.sample import get_sample_companies
from finrag.logging import configure_logging
from finrag.retrieval import ALL_STRATEGIES
from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.factory import build_retriever


app = typer.Typer(no_args_is_help=True, help="FinRAG-Bench command line.")
console = Console()


@app.callback()
def _root() -> None:
    configure_logging()


# ── ingest ────────────────────────────────────────────────────────
@app.command()
def ingest(
    sample: Annotated[bool, typer.Option(help="Ingest the 50-company sample.")] = False,
    sectors: Annotated[str, typer.Option(help="Comma-separated sectors.")] = "",
    max_per_form: Annotated[int, typer.Option(help="Filings per (company, form).")] = 2,
    embedder: Annotated[str, typer.Option(help="Embedder descriptor.")] = "",
    backend: Annotated[str, typer.Option(help="Vector backend (qdrant|faiss).")] = "",
    out: Annotated[Path, typer.Option(help="Where to dump the chunk JSONL cache.")] = Path("data/cache/chunks.jsonl"),
) -> None:
    """Pull SEC filings and index them."""
    asyncio.run(_ingest(sample, sectors, max_per_form, embedder, backend, out))


async def _ingest(
    sample: bool,
    sectors: str,
    max_per_form: int,
    embedder_desc: str,
    backend: str,
    out: Path,
) -> None:
    from finrag.chunking.contextual import ContextualChunker
    from finrag.chunking.fixed import FixedTokenChunker
    from finrag.embeddings.factory import build_embedder
    from finrag.index import FilingIndexer
    from finrag.vectorstore.factory import build_vector_store

    settings = get_settings()
    sector_list = tuple(s.strip() for s in sectors.split(",") if s.strip())
    companies = (
        get_sample_companies(sectors=sector_list or None, limit=5 if sample else None)
        if sample
        else get_sample_companies(sectors=sector_list or None)
    )
    embedder = build_embedder(embedder_desc or settings.finrag_default_embedder)
    store = build_vector_store(backend or settings.finrag_vector_backend)
    chunker = ContextualChunker(base=FixedTokenChunker())

    async with EdgarClient() as edgar:
        indexer = FilingIndexer(edgar, chunker, embedder, store)
        await indexer.ensure_collection()

        rows = [(c.cik, c.sector) for c in companies]
        results = await indexer.index_companies(rows, max_per_form=max_per_form)

        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for c in indexer.chunks:
                fh.write(c.model_dump_json() + "\n")

    table = Table(title=f"Ingested {len(results)} filings")
    table.add_column("Company")
    table.add_column("Form")
    table.add_column("Period")
    table.add_column("Chunks", justify="right")
    for r in results[:30]:
        table.add_row(
            r.filing.company_name, r.filing.form, f"{r.filing.fiscal_year}{r.filing.fiscal_period}", str(r.n_chunks)
        )
    console.print(table)
    console.print(f"\n[green]Wrote[/green] {out} with {sum(r.n_chunks for r in results)} chunks.")


# ── bench ─────────────────────────────────────────────────────────
@app.command()
def bench(
    suite: Annotated[str, typer.Option(help="smoke | full")] = "smoke",
    strategies: Annotated[str, typer.Option(help="Comma-separated strategy names.")] = "bm25,hybrid_rerank,contextual",
    top_k: Annotated[int, typer.Option()] = 6,
    output: Annotated[Path, typer.Option(help="Output JSON path.")] = Path("results/run.json"),
    chunks_path: Annotated[Path, typer.Option(help="Chunk JSONL produced by `finrag ingest`.")] = Path("data/cache/chunks.jsonl"),
    concurrency: Annotated[int, typer.Option()] = 4,
) -> None:
    """Run the benchmark: each strategy × question → leaderboard JSON."""
    asyncio.run(_bench(suite, strategies, top_k, output, chunks_path, concurrency))


async def _bench(
    suite: str,
    strategies: str,
    top_k: int,
    output: Path,
    chunks_path: Path,
    concurrency: int,
) -> None:
    from finrag.embeddings.factory import build_embedder
    from finrag.llm.factory import build_llm
    from finrag.types import Chunk
    from finrag.vectorstore.factory import build_vector_store

    if suite == "smoke":
        questions = load_smoke()
    else:
        questions = load_questions(Path("data/eval/questions.jsonl"))

    if not chunks_path.exists():
        console.print(f"[red]Chunk cache missing[/red]: {chunks_path}. Run `finrag ingest --sample` first.")
        raise typer.Exit(2)

    chunks = [Chunk.model_validate_json(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    settings = get_settings()
    embedder = build_embedder(settings.finrag_default_embedder)
    store = build_vector_store(settings.finrag_vector_backend)
    llm = build_llm(settings.finrag_default_llm)
    judge = LLMJudge(build_llm(settings.finrag_default_judge_llm))
    ctx = RetrievalContext(chunks=chunks, vector_store=store, embedder=embedder, llm=llm)

    summaries: list = []
    for strategy in (s.strip() for s in strategies.split(",") if s.strip()):
        if strategy not in ALL_STRATEGIES:
            console.print(f"[yellow]Skipping unknown strategy:[/yellow] {strategy}")
            continue
        retriever = build_retriever(strategy, ctx)
        pipeline = RAGPipeline(retriever=retriever, llm=llm, top_k=top_k)
        runner = BenchmarkRunner(pipeline, judge=judge, concurrency=concurrency)
        summary = await runner.run(questions)
        summaries.append(summary)
        per_strategy = output.with_suffix("").with_name(f"{output.stem}_{strategy}.json")
        write_summary(summary, per_strategy)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps([{"strategy": s.strategy, **{k: getattr(s, k) for k in (
            "n_questions", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10",
            "correct_rate", "hallucination_rate", "abstain_rate",
            "p50_latency_ms", "p95_latency_ms",
        )}} for s in summaries], indent=2),
        encoding="utf-8",
    )

    _print_table(summaries)


def _print_table(summaries: list) -> None:
    if not summaries:
        return
    table = Table(title="FinRAG-Bench leaderboard")
    table.add_column("Strategy")
    table.add_column("R@5", justify="right")
    table.add_column("R@10", justify="right")
    table.add_column("nDCG", justify="right")
    table.add_column("Correct", justify="right")
    table.add_column("Halluc.", justify="right")
    table.add_column("p95 ms", justify="right")
    for s in sorted(summaries, key=lambda x: x.recall_at_5, reverse=True):
        table.add_row(
            s.strategy,
            f"{s.recall_at_5:.2f}",
            f"{s.recall_at_10:.2f}",
            f"{s.ndcg_at_10:.2f}",
            f"{s.correct_rate:.2f}",
            f"{s.hallucination_rate:.2f}",
            f"{s.p95_latency_ms:.0f}",
        )
    console.print(table)


# ── query ─────────────────────────────────────────────────────────
@app.command()
def query(
    question: str,
    strategy: Annotated[str, typer.Option()] = "hybrid_rerank",
    top_k: Annotated[int, typer.Option()] = 6,
    chunks_path: Annotated[Path, typer.Option()] = Path("data/cache/chunks.jsonl"),
) -> None:
    """One-off query against the indexed corpus."""
    asyncio.run(_query(question, strategy, top_k, chunks_path))


async def _query(question: str, strategy: str, top_k: int, chunks_path: Path) -> None:
    from finrag.embeddings.factory import build_embedder
    from finrag.llm.factory import build_llm
    from finrag.types import Chunk
    from finrag.vectorstore.factory import build_vector_store

    settings = get_settings()
    chunks = [Chunk.model_validate_json(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ctx = RetrievalContext(
        chunks=chunks,
        vector_store=build_vector_store(),
        embedder=build_embedder(settings.finrag_default_embedder),
        llm=build_llm(settings.finrag_default_llm),
    )
    pipeline = RAGPipeline(retriever=build_retriever(strategy, ctx), llm=ctx.llm, top_k=top_k)
    result = await pipeline.answer("cli", question)
    console.rule(f"[bold]{result.retriever_name}[/bold]  ({result.latency_ms:.0f} ms)")
    console.print(result.answer)
    console.print()
    for rc in result.retrieved:
        console.print(
            f"[dim]\\[{rc.rank}][/dim] {rc.chunk.form} {rc.chunk.fiscal_year}{rc.chunk.fiscal_period} "
            f"§{rc.chunk.section_id}  score={rc.score:.3f}"
        )


# ── version ───────────────────────────────────────────────────────
@app.command()
def version() -> None:
    console.print(f"finrag-bench {__version__}")


if __name__ == "__main__":
    app()
