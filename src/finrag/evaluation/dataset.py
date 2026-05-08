"""Load EvalQuestion JSONL files."""

from __future__ import annotations

import json
from pathlib import Path

from finrag.types import EvalQuestion


def load_questions(path: str | Path) -> list[EvalQuestion]:
    p = Path(path)
    out: list[EvalQuestion] = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(EvalQuestion.model_validate(json.loads(line)))
    return out


def load_smoke() -> list[EvalQuestion]:
    return load_questions(Path(__file__).parents[3] / "data" / "eval" / "smoke.jsonl")
