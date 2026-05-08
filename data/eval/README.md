# Evaluation Dataset

This folder ships two JSONL files:

| File              | Rows | Purpose                                             |
|-------------------|-----:|-----------------------------------------------------|
| `smoke.jsonl`     |   50 | Runs on every CI build. Covers all 6 categories.    |
| `questions.jsonl` |  500 | Full benchmark. Hand-curated, see `docs/DATASET.md`. |

The full 500-question set is built outside the repo by the dataset construction
protocol in `docs/DATASET.md`. Only the smoke subset and a placeholder for the full
set are committed here so the project is runnable on first clone.

## Schema

```jsonc
{
  "id": "Q-0001",                          // unique within file
  "category": "single_fact",               // enum: see types.QuestionCategory
  "difficulty": "easy",                    // enum: easy | medium | hard
  "question": "What was Apple's revenue in fiscal year 2023?",
  "gold_answer": "$383.3 billion",
  "gold_sources": [
    {
      "cik": "0000320193",
      "form": "10-K",
      "fiscal_year": 2023,
      "fiscal_period": "FY",
      "section_id": "item_8",
      "chunk_id": null                     // populated post-ingestion
    }
  ],
  "answerable": true,
  "fiscal_period_anchor": "FY2023",
  "notes": "AAPL FY ends late Sept, so FY2023 ≈ Sept 2022 – Sept 2023."
}
```

`chunk_id` is null until `finrag dataset link --questions data/eval/smoke.jsonl` runs
and resolves each gold source to the closest matching chunk in the indexed corpus.
