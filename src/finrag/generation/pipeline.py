"""RAG pipeline. Wires a Retriever to an LLM, with a citation-friendly prompt and
explicit abstention semantics for unanswerable questions."""

from __future__ import annotations

import time
from dataclasses import dataclass

from finrag.llm.base import LLM, Message
from finrag.retrieval.base import Retriever
from finrag.types import GenerationResult, RetrievedChunk


_SYSTEM = """You are a careful financial-research analyst. Answer the user's question \
USING ONLY the provided CONTEXT, which contains excerpts from SEC 10-K and 10-Q filings.

Rules:
1. If the CONTEXT does not contain the information needed to answer, reply exactly: \
"I cannot answer this from the provided filings."
2. Cite each fact with the bracketed source id, like [1] or [3].
3. Quote numbers exactly as they appear (preserve $, %, parentheses for negatives).
4. Do not infer information that is not explicitly in the CONTEXT.
"""


@dataclass(slots=True)
class RAGPipeline:
    retriever: Retriever
    llm: LLM
    top_k: int = 6
    max_context_tokens: int = 6000

    async def answer(self, question_id: str, question: str) -> GenerationResult:
        t0 = time.perf_counter()
        retrieved = await self.retriever.retrieve(question, top_k=self.top_k)
        prompt = self._format_prompt(question, retrieved)
        resp = await self.llm.complete(
            [Message(role="system", content=_SYSTEM), Message(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=600,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        abstained = "cannot answer" in resp.text.lower()
        return GenerationResult(
            question_id=question_id,
            answer=resp.text,
            retrieved=retrieved,
            latency_ms=latency_ms,
            model=self.llm.name,
            retriever_name=self.retriever.name,
            abstained=abstained,
            raw_prompt_tokens=resp.prompt_tokens,
            raw_completion_tokens=resp.completion_tokens,
        )

    @staticmethod
    def _format_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
        bits: list[str] = ["CONTEXT:"]
        for i, rc in enumerate(retrieved, start=1):
            ch = rc.chunk
            tag = f"[{i}] {ch.form} {ch.fiscal_year}{ch.fiscal_period} §{ch.section_id}"
            bits.append(f"{tag}\n{ch.text}\n")
        bits.append("---")
        bits.append(f"QUESTION: {question}")
        bits.append("ANSWER:")
        return "\n\n".join(bits)
