"""Parse 10-K / 10-Q HTML into ordered, identified Sections.

The SEC standardises section headers (Item 1, Item 1A, Item 7, ...) but the actual
HTML is wildly inconsistent between filers. We use a tolerant regex-driven detector
that walks the linearised text and labels each segment.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString
from bs4 import XMLParsedAsHTMLWarning

from finrag.types import Section

# SEC filings are usually XHTML. We deliberately parse them as HTML because the
# section detector relies on tolerant tag handling. Suppress the bs4 warning that
# fires when XHTML is fed to the lxml HTML parser.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


# Canonical 10-K item map (a 10-Q is a strict subset)
ITEM_MAP_10K: dict[str, str] = {
    "item_1": "Business",
    "item_1a": "Risk Factors",
    "item_1b": "Unresolved Staff Comments",
    "item_2": "Properties",
    "item_3": "Legal Proceedings",
    "item_4": "Mine Safety Disclosures",
    "item_5": "Market for Registrant's Common Equity",
    "item_6": "Selected Financial Data",
    "item_7": "Management's Discussion and Analysis (MD&A)",
    "item_7a": "Quantitative and Qualitative Disclosures About Market Risk",
    "item_8": "Financial Statements and Supplementary Data",
    "item_9": "Changes in and Disagreements with Accountants",
    "item_9a": "Controls and Procedures",
    "item_9b": "Other Information",
    "item_10": "Directors, Executive Officers and Corporate Governance",
    "item_11": "Executive Compensation",
    "item_12": "Security Ownership",
    "item_13": "Certain Relationships and Related Transactions",
    "item_14": "Principal Accountant Fees and Services",
    "item_15": "Exhibits and Financial Statement Schedules",
}

ITEM_MAP_10Q: dict[str, str] = {
    "item_1": "Financial Statements",
    "item_2": "Management's Discussion and Analysis (MD&A)",
    "item_3": "Quantitative and Qualitative Disclosures About Market Risk",
    "item_4": "Controls and Procedures",
    "part_ii_item_1": "Legal Proceedings",
    "part_ii_item_1a": "Risk Factors",
    "part_ii_item_2": "Unregistered Sales of Equity",
    "part_ii_item_3": "Defaults Upon Senior Securities",
    "part_ii_item_4": "Mine Safety Disclosures",
    "part_ii_item_5": "Other Information",
    "part_ii_item_6": "Exhibits",
}


# Tolerates: "ITEM 1.", "Item 1A —", "ITEM&nbsp;7.", "Item 7A.", with optional period and dash
ITEM_HEADER_RE = re.compile(
    r"""
    (?:^|\n)\s*
    (?:PART\s+(?P<part>[IV]+)\s*[\.\-—]?\s*)?
    ITEM\s+
    (?P<num>\d{1,2})
    (?P<sub>[A-Z])?
    \s*[\.\-—:]?\s*
    """,
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(slots=True)
class ParsedFiling:
    """Output of parsing a single filing."""

    title: str
    full_text: str
    sections: list[Section]


class FilingParser:
    """Tolerant HTML → Sections parser.

    Strategy:
    1. Strip script/style/page-break artifacts.
    2. Linearise: extract text blocks while preserving newlines.
    3. Run an item-header regex; record start char-offsets.
    4. Slice the linearised text between successive offsets.
    5. Map item codes to friendly titles.
    """

    def __init__(self, *, form: str = "10-K") -> None:
        self.form = form
        self._item_map = ITEM_MAP_10K if form.startswith("10-K") else ITEM_MAP_10Q

    def parse(self, html: str) -> ParsedFiling:
        text = self._html_to_text(html)
        sections = self._split_into_sections(text)
        title = self._guess_title(html) or "Filing"
        return ParsedFiling(title=title, full_text=text, sections=sections)

    # ── Helpers ───────────────────────────────────────────────────
    def _html_to_text(self, html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        # Drop SEC XBRL inline tags but keep their displayed text
        for ix in soup.find_all(re.compile(r"^ix:", re.IGNORECASE)):
            ix.unwrap()

        # Replace block-level tags with newlines
        for block in soup.find_all(["br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4"]):
            block.append(NavigableString("\n"))

        text = soup.get_text(separator=" ")
        text = re.sub(r" ", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _guess_title(self, html: str) -> str | None:
        soup = BeautifulSoup(html, "lxml")
        if soup.title and soup.title.string:
            return soup.title.string.strip()
        return None

    def _split_into_sections(self, text: str) -> list[Section]:
        matches = list(ITEM_HEADER_RE.finditer(text))
        if not matches:
            # No detectable headers — return a single all-text section
            return [Section(item_id="full_text", title="Full filing", text=text, char_offset=0)]

        sections: list[Section] = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            num = m.group("num").lower()
            sub = (m.group("sub") or "").lower()
            part = m.group("part")
            if part and self.form.startswith("10-Q") and part.upper() == "II":
                code = f"part_ii_item_{num}{sub}"
            else:
                code = f"item_{num}{sub}"

            title = self._item_map.get(code, code.replace("_", " ").title())
            body = text[start:end].strip()
            if len(body) < 80:
                continue
            sections.append(
                Section(item_id=code, title=title, text=body, char_offset=start)
            )

        # Deduplicate: filers often emit a TOC that re-states every header above the body.
        # Keep the longest occurrence of each item_id.
        best: dict[str, Section] = {}
        for s in sections:
            existing = best.get(s.item_id)
            if existing is None or len(s.text) > len(existing.text):
                best[s.item_id] = s
        return sorted(best.values(), key=lambda s: s.char_offset)
