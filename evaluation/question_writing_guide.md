# CampusMind AI — Evaluation Question Writing Guide

This guide explains how to manually author the 25-question evaluation dataset in `evaluation/questions.csv` for the controlled **BM25 vs. Hybrid (RRF)** experiment on `data/curriculum.pdf` (157 physical PDF pages).

> **Important:** Do not tune prompts, chunking, or retrieval settings after authoring these questions. Keep the evaluation dataset frozen so BM25 and Hybrid are compared fairly.

---

## 1. Required Dataset Structure (25 Questions Total)
| Prefix | Difficulty | Count | `expected_behavior` | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| `E01`–`E10` | `Easy` | 10 | `answer` | Direct, single-passage factual questions clearly answered on 1 physical PDF page. |
| `H01`–`H10` | `Hard` | 10 | `answer` | Multi-detail, comparative, or syllabus-synthesis questions (e.g., prerequisites + objectives, credit breakdowns, multi-unit topics, or phrased differently from the exact PDF heading). |
| `A01`–`A05` | `Absent` | 5 | `refuse` | Realistic academic/campus questions whose answers are **confirmed absent** from `data/curriculum.pdf` (e.g., hostel fees, university-specific exam dates, faculty names, placement salaries). |

---

## 2. How to Fill Each Column in `evaluation/questions.csv`
- **`question_id`**: Keep `E01`–`E10`, `H01`–`H10`, `A01`–`A05` unchanged.
- **`difficulty`**: Keep `Easy`, `Hard`, or `Absent` unchanged.
- **`question`**: Write a clear, natural student question. Avoid duplicates.
- **`expected_answer`**:
  - For `Easy` and `Hard`: Write a concise, verified reference answer based strictly on `data/curriculum.pdf`.
  - For `Absent`: Leave blank or write `Not present in document` (the runner/validator allows blank for `refuse` rows).
- **`expected_pages`**:
  - Record **1-based physical PDF page numbers** (the page number shown in your PDF viewer's toolbar, **NOT** the printed footer number at the bottom of the page—which in this AICTE PDF is often offset by 1).
  - For multiple pages, separate with commas (e.g., `17,18`).
  - Leave blank for `Absent` questions.
- **`expected_evidence`**:
  - Paste a short verbatim quote (1–3 sentences) from `data/curriculum.pdf` that proves the `expected_answer`.
  - Leave blank for `Absent` questions.
- **`expected_behavior`**: Keep `answer` for `E01`–`E10` and `H01`–`H10`, and `refuse` for `A01`–`A05`.

---

## 3. Verifying Your Dataset Before Running Evaluation
Once you have filled all 25 rows, validate `evaluation/questions.csv` without running the LLM:
```powershell
python -m evaluation.run_evaluation --dataset evaluation/questions.csv --validate-only
```
Fix any reported validation errors (missing answers, invalid page numbers, duplicates) before starting the formal BM25 and Hybrid runs.
