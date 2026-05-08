"""LLM-as-judge for end-to-end answer quality.

Returns a single label in {correct, partial, wrong, abstain}. The runner aggregates
these across the dataset; metrics.cohens_kappa() validates them against human labels.

Default judge: Claude Opus (set via FINRAG_DEFAULT_JUDGE_LLM). The class accepts any
LLM, so cross-judge consistency studies are straightforward."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from finrag.llm.base import LLM, Message


JudgeLabel = Literal["correct", "partial", "wrong", "abstain"]


_JUDGE_PROMPT = """You are evaluating a retrieval-augmented answer to a financial-research \
question against a known gold answer. Output ONE JSON object with two fields:

  {{"label": "correct" | "partial" | "wrong" | "abstain", "rationale": "<one short sentence>"}}

Definitions:
  - "correct"  : The answer fully captures the gold answer's facts (no missing or wrong facts).
  - "partial"  : The answer captures some but not all of the gold answer, with no contradictions.
  - "wrong"    : The answer contradicts the gold answer or invents facts not in it.
  - "abstain"  : The answer explicitly says it cannot answer / refuses / says "unknown".

Question: {question}
Gold answer: {gold}
Model answer: {answer}
"""


@dataclass(slots=True)
class JudgeVerdict:
    label: JudgeLabel
    rationale: str


class LLMJudge:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    async def judge(self, question: str, model_answer: str, gold_answer: str) -> JudgeVerdict:
        prompt = _JUDGE_PROMPT.format(question=question, gold=gold_answer, answer=model_answer)
        resp = await self._llm.complete(
            [Message(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=200,
        )
        return self._parse(resp.text)

    @staticmethod
    def _parse(text: str) -> JudgeVerdict:
        # Find first JSON object
        m = re.search(r"\{[\s\S]*?\}", text)
        if m:
            try:
                obj = json.loads(m.group(0))
                label = obj.get("label", "wrong").lower()
                if label not in {"correct", "partial", "wrong", "abstain"}:
                    label = "wrong"
                return JudgeVerdict(label=label, rationale=str(obj.get("rationale", "")))
            except json.JSONDecodeError:
                pass
        # Fallback: look for keyword
        low = text.lower()
        for lab in ("correct", "partial", "wrong", "abstain"):
            if lab in low:
                return JudgeVerdict(label=lab, rationale=text.strip()[:200])
        return JudgeVerdict(label="wrong", rationale="judge parse failed")
