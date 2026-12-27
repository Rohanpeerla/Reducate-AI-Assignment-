# Preliminary Technical Evaluation Report (BM25 vs. Hybrid RRF)

> **Important:** This report contains **technical execution metrics only**. Final answer accuracy, hallucination frequency, and factual citation correctness are **not** reported until manual human scoring of `evaluation/runs/manual_review.xlsx` is complete. Valid citation identifiers confirm schema/page mapping only—not factual correctness.

## 1. Experiment Configuration & Checksums
- **Model:** `qwen2.5:1.5b` (`temperature=0`, `seed=42`, `num_ctx=2048`, `num_predict=192`, `num_thread=4`, `num_gpu=0`)
- **Top-K:** `3` | **Chunking:** `200` words, `40`-word overlap (`301` chunks)
- **Dataset SHA-256:** `a28b3b02cc82df290c0f524602377f8eed6d620912d0cf890e8bbbf414dd46b5` (identical for both runs)
- **Document SHA-256:** `2b60b80659a47056f5465ae55fa525b6d7447fbcd3981f4d28a72b6675d83dcc`
- **BM25 Run Timestamp:** `2026-12-27T16:45:00`
- **Hybrid Run Timestamp:** `2026-12-27T16:53:57` (run immediately after BM25 with warm model in RAM)

## 2. Actual Technical Measurements

| Metric | BM25 (Baseline) | Hybrid (RRF) |
| :--- | :---: | :---: |
| Completed Unique Questions | 25 / 25 | 25 / 25 |
| Average Response Time | 19.06 s | 15.39 s |
| Median Response Time | 18.45 s | 15.38 s |
| Minimum Response Time | 13.17 s | 10.42 s |
| Maximum Response Time | 29.25 s | 21.47 s |
| Total Inference Runtime | 476.58 s | 384.66 s |
| Valid Citation Identifier Count | 18 | 15 |
| Insufficient-Evidence Refusals | 7 | 8 |
| Citation Validation Failures | 0 | 1 |
| Truncated Responses (`done_reason=length`) | 0 | 1 |
| Technical Failures | 0 | 0 |
| Python Process RSS | avg 116.85 MB (max 129.26 MB) | avg 129.99 MB (max 130.49 MB) |
| Ollama + Runner OS RSS | avg 1507.28 MB (max 1837.83 MB) | avg 1548.77 MB (max 1829.30 MB) |
| Ollama `/api/ps` Model Allocation | avg 1060.79 MB (max 1060.79 MB) | avg 1060.79 MB (max 1060.79 MB) |
| Available System RAM | avg 0.21 GB (max 0.35 GB) | avg 0.34 GB (max 0.52 GB) |
| Approx. Peak Python RSS | avg 118.67 MB (max 129.29 MB) | avg 130.02 MB (max 130.52 MB) |
| Approx. Peak Ollama+Runner RSS | avg 1508.00 MB (max 1837.83 MB) | avg 1572.68 MB (max 1829.30 MB) |

## 3. Next Steps (Human Scoring)
1. Open `evaluation/runs/manual_review.xlsx` and complete the yellow human-scoring columns in `BM25 Results` and `Hybrid Results`.
2. Transfer scores back into the scoring CSVs without touching raw results:
   ```powershell
   python -m evaluation.transfer_scores
   ```
3. Compute the final scored comparison table:
   ```powershell
   python -m evaluation.summarize_results --bm25-csv evaluation/runs/scoring_bm25.csv --hybrid-csv evaluation/runs/scoring_hybrid.csv
   ```
