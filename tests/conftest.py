from __future__ import annotations

from datetime import date

import pytest

from finrag.types import Chunk


@pytest.fixture
def toy_chunks() -> list[Chunk]:
    """Tiny, deterministic chunk corpus used across unit tests."""

    def make(i: int, text: str, section: str = "item_7", fy: int = 2023, fp: str = "FY") -> Chunk:
        return Chunk(
            chunk_id=f"c-{i:03d}",
            text=text,
            cik="0000320193",
            accession_number="acc-1",
            form="10-K",
            fiscal_year=fy,
            fiscal_period=fp,
            section_id=section,
            char_offset=i * 100,
            token_count=len(text.split()),
        )

    return [
        make(1, "Apple total net sales were $383.3 billion in fiscal 2023, a slight decline year-over-year."),
        make(2, "The Services segment grew double-digits and reached an all-time high in fiscal 2023.", section="item_7"),
        make(3, "iPhone revenue was the largest contributor to net sales, despite a modest decline."),
        make(4, "Operating expenses increased modestly while gross margin expanded.", section="item_7"),
        make(5, "Total assets were $352.6 billion at fiscal year-end 2023.", section="item_8"),
        make(6, "Risk factors include supplier concentration in China and foreign-exchange exposure.", section="item_1a"),
        make(7, "Microsoft fiscal 2023 revenue was $211.9 billion, up materially from the prior year.", section="item_7"),
    ]
