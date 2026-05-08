"""Hand-picked sample of 50 companies across 5 sectors. Used by `finrag ingest --sample`.

Sector picks favour large-caps with stable filings — easier for first-time runs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SampleCompany:
    ticker: str
    cik: str
    name: str
    sector: str


SAMPLE_COMPANIES: tuple[SampleCompany, ...] = (
    # ── Tech ────────────────────────────────────────────────────────
    SampleCompany("AAPL", "0000320193", "Apple Inc.", "tech"),
    SampleCompany("MSFT", "0000789019", "Microsoft Corp.", "tech"),
    SampleCompany("GOOGL", "0001652044", "Alphabet Inc.", "tech"),
    SampleCompany("AMZN", "0001018724", "Amazon.com Inc.", "tech"),
    SampleCompany("META", "0001326801", "Meta Platforms Inc.", "tech"),
    SampleCompany("NVDA", "0001045810", "NVIDIA Corp.", "tech"),
    SampleCompany("ORCL", "0001341439", "Oracle Corp.", "tech"),
    SampleCompany("CRM", "0001108524", "Salesforce Inc.", "tech"),
    SampleCompany("ADBE", "0000796343", "Adobe Inc.", "tech"),
    SampleCompany("INTC", "0000050863", "Intel Corp.", "tech"),
    # ── Banking / financials ────────────────────────────────────────
    SampleCompany("JPM", "0000019617", "JPMorgan Chase & Co.", "banking"),
    SampleCompany("BAC", "0000070858", "Bank of America Corp.", "banking"),
    SampleCompany("WFC", "0000072971", "Wells Fargo & Co.", "banking"),
    SampleCompany("GS", "0000886982", "Goldman Sachs Group", "banking"),
    SampleCompany("MS", "0000895421", "Morgan Stanley", "banking"),
    SampleCompany("C", "0000831001", "Citigroup Inc.", "banking"),
    SampleCompany("BK", "0001390777", "Bank of New York Mellon", "banking"),
    SampleCompany("AXP", "0000004962", "American Express Co.", "banking"),
    SampleCompany("BLK", "0001364742", "BlackRock Inc.", "banking"),
    SampleCompany("SCHW", "0000316709", "Charles Schwab Corp.", "banking"),
    # ── Pharma / healthcare ─────────────────────────────────────────
    SampleCompany("JNJ", "0000200406", "Johnson & Johnson", "pharma"),
    SampleCompany("PFE", "0000078003", "Pfizer Inc.", "pharma"),
    SampleCompany("MRK", "0000310158", "Merck & Co.", "pharma"),
    SampleCompany("ABBV", "0001551152", "AbbVie Inc.", "pharma"),
    SampleCompany("LLY", "0000059478", "Eli Lilly and Co.", "pharma"),
    SampleCompany("BMY", "0000014272", "Bristol-Myers Squibb", "pharma"),
    SampleCompany("AMGN", "0000318154", "Amgen Inc.", "pharma"),
    SampleCompany("GILD", "0000882095", "Gilead Sciences Inc.", "pharma"),
    SampleCompany("REGN", "0000872589", "Regeneron Pharmaceuticals", "pharma"),
    SampleCompany("VRTX", "0000875320", "Vertex Pharmaceuticals", "pharma"),
    # ── Energy ──────────────────────────────────────────────────────
    SampleCompany("XOM", "0000034088", "Exxon Mobil Corp.", "energy"),
    SampleCompany("CVX", "0000093410", "Chevron Corp.", "energy"),
    SampleCompany("COP", "0001163165", "ConocoPhillips", "energy"),
    SampleCompany("SLB", "0000087347", "Schlumberger Ltd.", "energy"),
    SampleCompany("EOG", "0000821189", "EOG Resources Inc.", "energy"),
    SampleCompany("PSX", "0001534701", "Phillips 66", "energy"),
    SampleCompany("MPC", "0001510295", "Marathon Petroleum Corp.", "energy"),
    SampleCompany("VLO", "0001035002", "Valero Energy Corp.", "energy"),
    SampleCompany("OXY", "0000797468", "Occidental Petroleum", "energy"),
    SampleCompany("HAL", "0000045012", "Halliburton Co.", "energy"),
    # ── Retail / consumer ───────────────────────────────────────────
    SampleCompany("WMT", "0000104169", "Walmart Inc.", "retail"),
    SampleCompany("HD", "0000354950", "Home Depot Inc.", "retail"),
    SampleCompany("COST", "0000909832", "Costco Wholesale Corp.", "retail"),
    SampleCompany("TGT", "0000027419", "Target Corp.", "retail"),
    SampleCompany("LOW", "0000060667", "Lowe's Companies", "retail"),
    SampleCompany("NKE", "0000320187", "Nike Inc.", "retail"),
    SampleCompany("MCD", "0000063908", "McDonald's Corp.", "retail"),
    SampleCompany("SBUX", "0000829224", "Starbucks Corp.", "retail"),
    SampleCompany("TJX", "0000109198", "TJX Companies Inc.", "retail"),
    SampleCompany("DG", "0000029534", "Dollar General Corp.", "retail"),
)


def get_sample_companies(
    sectors: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> list[SampleCompany]:
    rows = list(SAMPLE_COMPANIES)
    if sectors:
        rows = [r for r in rows if r.sector in sectors]
    if limit:
        rows = rows[:limit]
    return rows
