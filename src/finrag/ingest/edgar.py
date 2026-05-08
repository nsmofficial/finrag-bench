"""Polite, rate-limited SEC EDGAR client.

The SEC's Fair Access policy requires (1) a User-Agent that identifies a real contact
email and (2) a soft cap of 10 requests/second. We respect both with a token-bucket
limiter and structured retries.

Reference: https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from finrag.config import get_settings
from finrag.logging import get_logger
from finrag.types import FilingType

log = get_logger(__name__)

EDGAR_BASE = "https://www.sec.gov"
DATA_BASE = "https://data.sec.gov"
RATE_LIMIT_RPS = 9  # below the 10/s SEC soft cap


@dataclass(slots=True, frozen=True)
class FilingMeta:
    cik: str
    ticker: str | None
    company_name: str
    form: FilingType
    accession_number: str
    primary_document: str
    filing_date: date
    period_of_report: date
    fiscal_year: int
    fiscal_period: str  # FY, Q1, Q2, Q3

    @property
    def primary_doc_url(self) -> str:
        accession = self.accession_number.replace("-", "")
        return f"{EDGAR_BASE}/Archives/edgar/data/{int(self.cik)}/{accession}/{self.primary_document}"


class _TokenBucket:
    """Tiny async token bucket — keeps us under the SEC rate cap regardless of concurrency."""

    def __init__(self, rate_per_sec: float) -> None:
        self._rate = rate_per_sec
        self._tokens = rate_per_sec
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._updated
            self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
            self._updated = now
            if self._tokens < 1:
                wait = (1 - self._tokens) / self._rate
                await asyncio.sleep(wait)
                self._tokens = 0
            else:
                self._tokens -= 1


class EdgarClient:
    """Async EDGAR client with caching, rate limiting, and typed responses."""

    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: Path | None = None,
        rate_per_sec: float = RATE_LIMIT_RPS,
    ) -> None:
        settings = get_settings()
        self._user_agent = user_agent or settings.sec_user_agent
        self._cache_dir = cache_dir or settings.cache_dir / "edgar"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._bucket = _TokenBucket(rate_per_sec)
        self._client = httpx.AsyncClient(
            headers={
                "User-Agent": self._user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Host": "www.sec.gov",
            },
            timeout=30.0,
            follow_redirects=True,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "EdgarClient":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    # ── Low-level GET with retries + cache ────────────────────────
    async def _get(self, url: str, *, host: str | None = None) -> str:
        cache_key = url.replace("https://", "").replace("/", "_")[:240]
        cache_file = self._cache_dir / cache_key
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8", errors="replace")

        await self._bucket.acquire()
        headers = {"Host": host} if host else {}
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type((httpx.HTTPError,)),
            reraise=True,
        ):
            with attempt:
                resp = await self._client.get(url, headers=headers)
                resp.raise_for_status()
                text = resp.text
                cache_file.write_text(text, encoding="utf-8")
                log.debug("edgar.get", url=url, bytes=len(text))
                return text
        raise RuntimeError("unreachable")

    # ── Public API ────────────────────────────────────────────────
    async def submissions(self, cik: str) -> dict[str, Any]:
        cik_padded = cik.zfill(10)
        url = f"{DATA_BASE}/submissions/CIK{cik_padded}.json"
        import json

        return json.loads(await self._get(url, host="data.sec.gov"))

    async def list_filings(
        self,
        cik: str,
        forms: tuple[FilingType, ...] = ("10-K", "10-Q"),
        max_per_form: int = 4,
    ) -> list[FilingMeta]:
        sub = await self.submissions(cik)
        recent = sub.get("filings", {}).get("recent", {})
        rows: list[FilingMeta] = []
        per_form_count: dict[str, int] = {}

        for i in range(len(recent.get("accessionNumber", []))):
            form = recent["form"][i]
            if form not in forms:
                continue
            if per_form_count.get(form, 0) >= max_per_form:
                continue
            per_form_count[form] = per_form_count.get(form, 0) + 1

            accession = recent["accessionNumber"][i]
            primary_doc = recent["primaryDocument"][i]
            filed = datetime.strptime(recent["filingDate"][i], "%Y-%m-%d").date()
            por = datetime.strptime(recent["reportDate"][i], "%Y-%m-%d").date()
            fy, fp = self._infer_fiscal(form, por)

            rows.append(
                FilingMeta(
                    cik=cik.zfill(10),
                    ticker=(sub.get("tickers") or [None])[0],
                    company_name=sub.get("name", "Unknown"),
                    form=form,  # type: ignore[arg-type]
                    accession_number=accession,
                    primary_document=primary_doc,
                    filing_date=filed,
                    period_of_report=por,
                    fiscal_year=fy,
                    fiscal_period=fp,
                )
            )
        return rows

    async def fetch_filing_html(self, meta: FilingMeta) -> str:
        return await self._get(meta.primary_doc_url, host="www.sec.gov")

    @staticmethod
    def _infer_fiscal(form: str, period_of_report: date) -> tuple[int, str]:
        """Map calendar period-of-report to fiscal year / Q. Approximate — a real
        implementation would consult the company's fiscal calendar."""
        year = period_of_report.year
        if form.startswith("10-K"):
            return year, "FY"
        # 10-Q
        m = period_of_report.month
        q = ((m - 1) // 3) + 1
        return year, f"Q{q}"

    async def lookup_ticker(self, ticker: str) -> str:
        """Best-effort ticker → CIK mapping using SEC's company_tickers.json."""
        url = f"{EDGAR_BASE}/files/company_tickers.json"
        import json

        data = json.loads(await self._get(url))
        ticker_u = ticker.upper()
        for row in data.values():
            if row.get("ticker") == ticker_u:
                return str(row["cik_str"]).zfill(10)
        raise KeyError(f"ticker not found: {ticker}")
