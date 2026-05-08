"""Convenience wrapper around `finrag ingest --sample`."""

from __future__ import annotations

import sys

from finrag.cli.main import app


def main() -> None:
    sys.argv = ["finrag", "ingest", "--sample"]
    app()


if __name__ == "__main__":
    main()
