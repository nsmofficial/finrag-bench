"""Generate a tiny offline demo corpus so `finrag query` works without API keys.

Writes data/cache/chunks.jsonl with hand-authored fake-but-plausible 10-K text,
then prints the path. Useful for screen-recording a demo or running a live
session without hitting EDGAR or any LLM API.
"""

from __future__ import annotations

from pathlib import Path

from finrag.chunking.base import FilingMetaShim
from finrag.chunking.fixed import FixedTokenChunker
from finrag.ingest.parser import ParsedFiling
from finrag.types import Section


_DEMO = [
    (
        "0000320193", "10-K", 2023, "FY",
        "Apple Inc. designs, manufactures, and markets smartphones, personal computers, "
        "tablets, wearables, and accessories worldwide. Total net sales for fiscal 2023 "
        "were $383.3 billion, compared to $394.3 billion in the prior year, a decline of "
        "approximately 2.8%. Services revenue reached an all-time high. Total assets at "
        "fiscal year end were $352.6 billion. Risk factors include supply-chain "
        "concentration in China and exposure to foreign-exchange volatility.",
    ),
    (
        "0000789019", "10-K", 2023, "FY",
        "Microsoft Corporation reported total revenue of $211.9 billion for fiscal year "
        "2023, with operating income of $88.5 billion. Productivity and Business Processes "
        "delivered higher gross margin than Intelligent Cloud. The Activision acquisition "
        "closed in October 2023.",
    ),
    (
        "0001318605", "10-Q", 2024, "Q2",
        "Tesla, Inc. automotive gross margin in the second quarter of 2024 contracted "
        "year-over-year, reflecting vehicle-price reductions, raw-material and freight "
        "costs, and a higher mix of Model 3 and Model Y. Management cited ongoing "
        "demand-pricing trade-offs as the primary driver.",
    ),
    (
        "0000019617", "10-K", 2023, "FY",
        "JPMorgan Chase & Co. ended 2023 with total assets of $3.875 trillion. Goodwill "
        "was approximately $51.7 billion, representing roughly 1.3% of total assets.",
    ),
]


def main() -> None:
    out = Path("data/cache/chunks.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    chunker = FixedTokenChunker()
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for cik, form, fy, fp, text in _DEMO:
            section = Section(item_id="item_7", title="MD&A", text=text, char_offset=0)
            parsed = ParsedFiling(title="demo", full_text=text, sections=[section])
            meta = FilingMetaShim(
                cik=cik,
                accession_number=f"acc-{cik}-{fy}{fp}",
                form=form,  # type: ignore[arg-type]
                fiscal_year=fy,
                fiscal_period=fp,
            )
            for c in chunker.chunk(parsed, meta):
                fh.write(c.model_dump_json() + "\n")
                n += 1
    print(f"wrote {n} demo chunks to {out}")


if __name__ == "__main__":
    main()
