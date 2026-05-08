"""RAGAS-style end-to-end metrics computed via LLM scoring.

We implement two of the three canonical RAGAS metrics inline (faithfulness and
answer_relevancy) because they're the most informative and the simplest to make
deterministic. context_precision is implementable but adds judge cost without much
new signal once recall@k is already reported.
"""

from __future__ import annotations

import json
import re

from finrag.llm.base import LLM, Message


_FAITHFULNESS_PROMPT = """Decide whether each claim in the ANSWER is supported by the CONTEXT.

Output strict JSON: {{"claims": [{{"text": "<claim>", "supported": true|false}}]}}

Decompose the answer into atomic claims first, then mark each. A claim is "supported" only \
if a span of the context entails it. Numbers and dates must match exactly. If the answer is \
empty or refuses to answer, output {{"claims": []}}.

CONTEXT:
{context}

ANSWER:
{answer}
"""


_RELEVANCY_PROMPT = """Generate {n} alternative questions that the following ANSWER would \
answer. Output one per line. Do not number or comment.

ANSWER:
{answer}
"""


class RagasFaithfulness:
    """Fraction of atomic claims in the answer that are entailed by the context."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    async def score(self, answer: str, context: str) -> float:
        if not answer.strip():
            return 0.0
        resp = await self._llm.complete(
            [Message(role="user", content=_FAITHFULNESS_PROMPT.format(context=context, answer=answer))],
            temperature=0.0,
            max_tokens=600,
        )
        m = re.search(r"\{[\s\S]*\}", resp.text)
        if not m:
            return 0.0
        try:
            data = json.loads(m.group(0))
            claims = data.get("claims") or []
            if not claims:
                return 0.0
            ok = sum(1 for c in claims if bool(c.get("supported")))
            return ok / len(claims)
        except json.JSONDecodeError:
            return 0.0


class RagasAnswerRelevancy:
    """Cosine similarity between the original question and N regenerated questions."""

    def __init__(self, llm: LLM, embedder, n: int = 3) -> None:
        self._llm = llm
        self._embedder = embedder
        self._n = n

    async def score(self, question: str, answer: str) -> float:
        import numpy as np

        if not answer.strip():
            return 0.0
        resp = await self._llm.complete(
            [Message(role="user", content=_RELEVANCY_PROMPT.format(n=self._n, answer=answer))],
            temperature=0.4,
            max_tokens=300,
        )
        regen = [line.strip() for line in resp.text.splitlines() if len(line.strip()) > 5]
        if not regen:
            return 0.0
        q_vec = np.asarray(await self._embedder.embed_query(question))
        sims: list[float] = []
        for r in regen[: self._n]:
            r_vec = np.asarray(await self._embedder.embed_query(r))
            sims.append(float(np.dot(q_vec, r_vec)))
        return float(sum(sims) / len(sims))
