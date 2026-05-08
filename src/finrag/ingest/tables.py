"""Table extraction from filing HTML.

We detect <table> elements, normalise into a tidy 2-D grid, and emit a markdown
representation that survives chunking. Numerical cells preserve $ and % so downstream
table-QA retrievers can match digits and units.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

from bs4 import XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from bs4 import BeautifulSoup, Tag


@dataclass(slots=True)
class Table:
    table_id: str
    caption: str | None
    rows: list[list[str]] = field(default_factory=list)

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        head = self.rows[0]
        body = self.rows[1:]
        out = ["| " + " | ".join(head) + " |"]
        out.append("|" + "|".join(["---"] * len(head)) + "|")
        for row in body:
            # pad short rows
            row = list(row) + [""] * (len(head) - len(row))
            out.append("| " + " | ".join(row[: len(head)]) + " |")
        prefix = f"**Table:** {self.caption}\n\n" if self.caption else ""
        return prefix + "\n".join(out)


class TableExtractor:
    def extract(self, html: str) -> list[Table]:
        soup = BeautifulSoup(html, "lxml")
        tables: list[Table] = []
        for i, tbl in enumerate(soup.find_all("table")):
            rows = self._rows(tbl)
            if not self._looks_like_data_table(rows):
                continue
            caption = self._caption(tbl)
            tables.append(Table(table_id=f"tbl_{i:04d}", caption=caption, rows=rows))
        return tables

    @staticmethod
    def _rows(tbl: Tag) -> list[list[str]]:
        rows: list[list[str]] = []
        for tr in tbl.find_all("tr"):
            cells: list[str] = []
            for td in tr.find_all(["th", "td"]):
                cell = re.sub(r"\s+", " ", td.get_text(separator=" ").strip())
                cells.append(cell)
            if any(c for c in cells):
                rows.append(cells)
        return rows

    @staticmethod
    def _caption(tbl: Tag) -> str | None:
        cap = tbl.find("caption")
        if cap:
            return cap.get_text(strip=True)
        # SEC filers often use a <b> tag immediately preceding the table
        prev = tbl.find_previous(["b", "strong", "p"])
        if prev:
            txt = prev.get_text(strip=True)
            if 3 < len(txt) < 200:
                return txt
        return None

    @staticmethod
    def _looks_like_data_table(rows: list[list[str]]) -> bool:
        """Heuristic to skip layout tables: data tables have ≥2 rows and at least one numeric cell."""
        if len(rows) < 2:
            return False
        numeric_re = re.compile(r"[\$\(\d][\d,\.]+%?\)?")
        numeric_cells = sum(
            1 for row in rows for cell in row if numeric_re.search(cell)
        )
        return numeric_cells >= 2
