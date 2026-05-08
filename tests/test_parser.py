from __future__ import annotations

from finrag.ingest.parser import FilingParser


_HTML_10K = """
<html><head><title>Apple Inc 10-K</title></head><body>
<p>Table of contents...</p>
<h1>PART I</h1>
<h2>ITEM 1. Business</h2>
<p>Apple designs and markets consumer electronics, software and services worldwide.
The Company's hardware lines include iPhone, Mac, iPad, and Wearables. Services
include the App Store, AppleCare, advertising, cloud, and subscription products.</p>
<h2>ITEM 1A. Risk Factors</h2>
<p>The Company faces various risks including supply-chain concentration, especially in
China, where a substantial portion of manufacturing is performed by a small number
of partners. Foreign-exchange volatility, regulatory risk, and intellectual-property
exposure are additional risk factors.</p>
<h1>PART II</h1>
<h2>ITEM 7. Management's Discussion and Analysis</h2>
<p>Net sales declined modestly in fiscal 2023, reflecting macroeconomic headwinds and
foreign-exchange pressure. Services revenue reached an all-time high, partially
offsetting weakness in iPhone and Mac. Operating expenses grew at a measured pace.</p>
<h2>ITEM 8. Financial Statements</h2>
<p>Total net sales for fiscal 2023 were $383.3 billion, compared to $394.3 billion in
the prior year. Total assets at year-end were $352.6 billion. Cash and cash equivalents
were approximately $30 billion.</p>
</body></html>
"""


def test_parser_extracts_named_sections():
    parsed = FilingParser(form="10-K").parse(_HTML_10K)
    ids = {s.item_id for s in parsed.sections}
    assert "item_1" in ids
    assert "item_1a" in ids
    assert "item_7" in ids
    assert "item_8" in ids


def test_parser_section_text_contains_expected_facts():
    parsed = FilingParser(form="10-K").parse(_HTML_10K)
    by_id = {s.item_id: s for s in parsed.sections}
    assert "supply-chain concentration" in by_id["item_1a"].text
    assert "$383.3 billion" in by_id["item_8"].text
