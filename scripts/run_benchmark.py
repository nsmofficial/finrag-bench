"""Convenience wrapper around `finrag bench` — equivalent to:
    finrag bench --suite smoke --strategies bm25,hybrid_rerank,contextual --output results/run.json

Useful in CI or when invoked from a scheduler."""

from __future__ import annotations

import sys

from finrag.cli.main import app


def main() -> None:
    sys.argv = [
        "finrag",
        "bench",
        "--suite",
        "smoke",
        "--strategies",
        "bm25,hybrid_rerank,contextual",
        "--output",
        "results/run.json",
    ]
    app()


if __name__ == "__main__":
    main()
