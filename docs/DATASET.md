# Dataset Construction Protocol

The 500-question evaluation set is the project's single most expensive artefact and
the one most worth documenting carefully. This file is the playbook.

## Goals

- **Realistic.** Mirror the kinds of questions an analyst, compliance officer, or
  investor would actually ask. No general-knowledge trivia.
- **Sourceable.** Every answerable question must trace to one or more specific
  passages in indexed filings. The grading function must be able to reward the
  retriever for finding them.
- **Hard in known ways.** Categories isolate distinct failure modes (multi-hop,
  table reasoning, temporal cross-period, hallucination on unanswerable inputs).

## Categories and their failure modes

| Category               | Failure mode it stresses                                        | Count |
|------------------------|------------------------------------------------------------------|------:|
| `single_fact`          | Plain recall — does retrieval find the obvious chunk?           |   100 |
| `multi_hop`            | Cross-section synthesis (Item 7 + Item 8)                        |   100 |
| `temporal`             | Cross-period (Q2 2023 vs Q2 2024)                                |   100 |
| `table_numerical`      | Numbers buried in tables; tests table extraction + units         |    80 |
| `unanswerable`         | Tests calibration / abstention; reveals hallucination tendency   |    70 |
| `aggregation`          | Cross-company synthesis (e.g. "which of A, B, C is highest?")    |    50 |

## Construction protocol

1. **Stratified sampling.** For each `(sector, fiscal_year)` cell, sample one or
   more filings to source questions from. Keep at least 4 sectors represented per
   category to avoid sector-specific overfitting in the leaderboard.

2. **Question authoring.** Two annotators independently draft candidate questions
   from the same set of filings. Cross-review removes leading questions, paraphrases,
   and questions whose answer is in the question stem.

3. **Gold answer + sources.** Each question carries a free-form gold answer and a
   list of `GoldSource` records. Every `GoldSource` points at one section of one
   filing. The post-ingest `finrag dataset link` step resolves each `GoldSource`
   to the chunk_id of its closest match in the indexed corpus.

4. **Difficulty labelling.** `easy` ≈ a single sentence in a single filing. `medium`
   ≈ a single section but requiring some interpretation. `hard` ≈ multi-section,
   multi-filing, or table-numerical reasoning.

5. **Adversarial unanswerables.** Plant questions whose surface form looks
   answerable (e.g. "What is Apple's iCar revenue?") but whose answer is *not* in
   the filings. These questions stress the abstention mechanism and define the
   hallucination rate metric.

6. **Inter-annotator agreement.** A third annotator independently grades 100
   model responses on a held-out run. We compute Cohen's κ between the LLM judge
   and the human labels (`evaluation/metrics.py:cohens_kappa`). The harness
   publishes the leaderboard *only* when κ ≥ 0.80.

## File format

JSONL, one record per line. Schema in `data/eval/README.md`.

## Why we don't ship the full set in the repo

The 50-question `smoke.jsonl` is enough for CI signal and for a first-time clone.
The 500-question set involves human grading and copyrighted-style paraphrasing of
public filings; we ship the *protocol* here and an attached HuggingFace Datasets
release for the artefact. This keeps the repo size small and makes the dataset
independently citable.

## Reproducing the smoke set

The 50 rows in `smoke.jsonl` were authored against fiscal-2023 and fiscal-2024
filings of the 50 sample companies in `src/finrag/ingest/sample.py`. Re-running
`finrag ingest --sample` and `finrag dataset link --questions data/eval/smoke.jsonl`
populates the `chunk_id` field of every gold source in-place.
