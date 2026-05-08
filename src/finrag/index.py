"""Index orchestrator: ingest → parse → chunk → embed → upsert.

Used by the CLI and the FastAPI service. Keeps the dependency graph between modules
explicit so each layer remains independently testable.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from finrag.chunking.base import Chunker, FilingMetaShim
from finrag.embeddings.base import Embedder
from finrag.ingest.edgar import EdgarClient, FilingMeta
from finrag.ingest.parser import FilingParser
from finrag.logging import get_logger
from finrag.types import Chunk, Filing, FilingType
from finrag.vectorstore.base import VectorStore


log = get_logger(__name__)


@dataclass(slots=True)
class IndexedFiling:
    filing: Filing
    n_sections: int
    n_chunks: int


class FilingIndexer:
    def __init__(
        self,
        edgar: EdgarClient,
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        *,
        collection: str = "finrag",
    ) -> None:
        self.edgar = edgar
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.collection = collection
        self._chunks: list[Chunk] = []  # accumulated for in-memory retrievers

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    async def ensure_collection(self) -> None:
        await self.store.ensure_collection(self.collection, self.embedder.dim)

    async def index_filing(self, meta: FilingMeta, *, sector: str | None = None) -> IndexedFiling:
        html = await self.edgar.fetch_filing_html(meta)
        parser = FilingParser(form=meta.form)
        parsed = parser.parse(html)

        shim = FilingMetaShim(
            cik=meta.cik,
            accession_number=meta.accession_number,
            form=meta.form,
            fiscal_year=meta.fiscal_year,
            fiscal_period=meta.fiscal_period,
        )
        chunks = self.chunker.chunk(parsed, shim)
        if not chunks:
            log.warning("index.no_chunks", accession=meta.accession_number)
            return IndexedFiling(
                filing=self._to_filing(meta, sector=sector),
                n_sections=len(parsed.sections),
                n_chunks=0,
            )

        # Embed in batches via the embedder (which already chunks internally).
        texts = [c.text for c in chunks]
        embeddings = await self.embedder.embed_texts(texts)
        await self.store.upsert(self.collection, chunks, embeddings)

        self._chunks.extend(chunks)
        log.info(
            "index.filing",
            accession=meta.accession_number,
            sections=len(parsed.sections),
            chunks=len(chunks),
        )
        return IndexedFiling(
            filing=self._to_filing(meta, sector=sector),
            n_sections=len(parsed.sections),
            n_chunks=len(chunks),
        )

    async def index_company(
        self,
        cik: str,
        *,
        forms: tuple[FilingType, ...] = ("10-K", "10-Q"),
        max_per_form: int = 2,
        sector: str | None = None,
    ) -> list[IndexedFiling]:
        filings = await self.edgar.list_filings(cik, forms=forms, max_per_form=max_per_form)
        results: list[IndexedFiling] = []
        for f in filings:
            try:
                results.append(await self.index_filing(f, sector=sector))
            except Exception as e:  # keep going on per-filing failures
                log.error("index.filing.failed", accession=f.accession_number, err=str(e))
        return results

    async def index_companies(
        self,
        ciks: list[tuple[str, str | None]],
        *,
        max_per_form: int = 2,
        max_concurrency: int = 4,
    ) -> list[IndexedFiling]:
        sem = asyncio.Semaphore(max_concurrency)

        async def one(cik: str, sector: str | None) -> list[IndexedFiling]:
            async with sem:
                return await self.index_company(cik, max_per_form=max_per_form, sector=sector)

        batches = await asyncio.gather(*(one(c, s) for c, s in ciks))
        return [item for batch in batches for item in batch]

    @staticmethod
    def _to_filing(meta: FilingMeta, *, sector: str | None) -> Filing:
        return Filing(
            cik=meta.cik,
            ticker=meta.ticker,
            company_name=meta.company_name,
            form=meta.form,
            accession_number=meta.accession_number,
            fiscal_year=meta.fiscal_year,
            fiscal_period=meta.fiscal_period,
            filing_date=meta.filing_date,
            period_of_report=meta.period_of_report,
            primary_doc_url=meta.primary_doc_url,
            sector=sector,
        )
