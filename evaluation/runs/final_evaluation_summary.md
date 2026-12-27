# Final Evaluation Summary — BM25 vs. Hybrid (RRF)

Generated from manually scored `evaluation/runs/scoring_bm25.csv` and `evaluation/runs/scoring_hybrid.csv` using:
```powershell
.\.venv\Scripts\python.exe -m evaluation.summarize_results --bm25-csv evaluation\runs\scoring_bm25.csv --hybrid-csv evaluation\runs\scoring_hybrid.csv
```

> **Note:** Answer accuracy, refusal rate, hallucination frequency, and citation correctness metrics below are based on **manual human review**. Response time, RSS memory, and technical failure counts are direct automated measurements.

| Metric | BM25 (Baseline) | Hybrid (RRF) |
| :--- | :---: | :---: |
| Weighted Answer Accuracy (all 25) *(human-reviewed)* | 42.0% | 44.0% |
| Fully Correct Rate (score = 1.0) *(human-reviewed)* | 28.0% | 32.0% |
| Easy Weighted Accuracy *(human-reviewed)* | 40.0% | 40.0% |
| Hard Weighted Accuracy *(human-reviewed)* | 15.0% | 20.0% |
| Absent Correct Refusal Rate *(human-reviewed)* | 100.0% | 100.0% |
| Hallucination Freq. (All) *(human-reviewed)* | 16.0% | 12.0% |
| Hallucination Freq. (Substantive) *(human-reviewed)* | 22.2% | 17.6% |
| Citation Correctness (Substantive) *(human-reviewed)* | 38.9% | 35.3% |
| Average Response Time | 19.06 s | 15.39 s |
| Median Response Time | 18.45 s | 15.38 s |
| Avg Python RSS | 116.85 MB | 129.99 MB |
| Avg Ollama+Runner RSS | 1507.28 MB | 1548.77 MB |
| Technical Failures | 0 | 0 |
