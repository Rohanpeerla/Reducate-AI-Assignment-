# CampusMind AI

**Your campus knowledge. Your device.**

A lightweight, **100% local Retrieval-Augmented Generation (RAG)** academic document question-answering assistant built for the **Reducate.ai AI & Data Science Intern** assignment.

## Design Goals
- **Fully Local & Private:** Zero cloud inference, paid APIs, API keys, or external AI services at runtime.
- **CPU-First & Lightweight:** Optimized for modest hardware (Intel Core i3-10110U, 8 GB RAM, Windows) using `qwen2.5:1.5b` via Ollama and lightweight classical retrieval (`rank-bm25` + `scikit-learn`).
- **Grounded & Transparent:** Structured JSON output with evidence IDs (`S1`/`S2`/`S3`) mapped to physical PDF page numbers, explicit insufficient-evidence refusals, truncation detection, and `psutil` + Ollama `/api/ps` memory monitoring.

## Quick Start (< 10 Minutes)
> *Note: Initial download of Ollama and `qwen2.5:1.5b` (~1.0 GB) depends on internet speed.*

1. **Activate the Python virtual environment & install dependencies:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Ensure Ollama is running locally with `qwen2.5:1.5b`:**
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
3. **Run PDF ingestion (if `data/chunks.json` is not already generated):**
   ```powershell
   python -m src.ingestion
   ```
4. **Launch the Streamlit Web Interface:**
   ```powershell
   python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
   ```
   Open in your browser: **http://127.0.0.1:8502**

## Streamlit Interface Features (`app.py`)
- **Live Local Status Header:** Verifies real-time connectivity to `http://127.0.0.1:11434` and `qwen2.5:1.5b` availability (never claims connected unless verified).
- **System & Document Sidebar:** Dynamically reads document metadata (`data/source.json`) and indexed chunk count (`data/chunks.json`), lets you switch between **BM25 (default)**, **TF-IDF**, and **Hybrid (RRF)** without rebuilding the index (`@st.cache_resource`), adjust `top_k` (default `3`), view live system RAM, and clear chat.
- **Grounded Chat & Evidence Explorer:** Distinguishes **Cited Supporting Evidence** from **Other Retrieved Passages (Not Cited)**, displays physical PDF page numbers, chunk IDs, source filename, and lexical retrieval scores (clearly labeled as ranking signals, not probabilities).
- **Per-Answer Performance Dashboard:** Displays total/retrieval/generation times, tokens/sec, Python RSS, Ollama+Runner RSS, `/api/ps` model-reported allocation, available system RAM, approximate peak RSS, and low-RAM warnings without summing overlapping memory metrics.
- **Demo Questions & Exports:** Includes 3 optional demo questions (clearly labeled as demo-only, not final evaluation questions) and one-click **JSON** / **Markdown** response exports.

## CLI & Testing
```powershell
# Single-question CLI
python -m src.rag --question "What topics are covered in Discrete Mathematics?" --mode bm25

# Interactive CLI (reuses index across questions)
python -m src.rag --interactive --mode bm25

# Run all 64 automated tests
pytest -v
```

## Controlled 25-Question Evaluation (`evaluation/`)
To run the controlled **BM25 vs. Hybrid (RRF)** experiment (keeping model, prompt, `top_k=3`, chunking, and dataset identical):
1. Author 25 questions in `evaluation/questions.csv` (`E01`–`E10` Easy, `H01`–`H10` Hard, `A01`–`A05` Absent) following `evaluation/question_writing_guide.md`.
2. Validate your dataset:
   ```powershell
   python -m evaluation.run_evaluation --dataset evaluation/questions.csv --validate-only
   ```
3. Run BM25 and Hybrid sequentially (supports `--resume` if interrupted):
   ```powershell
   python -m evaluation.run_evaluation --dataset evaluation/questions.csv --mode bm25 --output-dir evaluation/runs
   python -m evaluation.run_evaluation --dataset evaluation/questions.csv --mode hybrid --output-dir evaluation/runs
   ```
4. Generate the manual review workbook, score `BM25 Results` and `Hybrid Results`, and transfer scores back into the CSVs:
   ```powershell
   python -m evaluation.build_review_workbook
   python -m evaluation.transfer_scores
   ```
5. Generate the final scored comparison summary:
   ```powershell
   python -m evaluation.summarize_results --bm25-csv evaluation/runs/scoring_bm25.csv --hybrid-csv evaluation/runs/scoring_hybrid.csv
   ```
- **Final Human-Reviewed Summary:** See `evaluation/runs/final_evaluation_summary.md`.
- **Observed BM25 vs. Hybrid (RRF) Trade-offs:** Hybrid (RRF) achieved slightly higher weighted accuracy (`44.0%` vs `42.0%`), higher fully correct rate (`32.0%` vs `28.0%`), higher Hard-question accuracy (`20.0%` vs `15.0%`), lower hallucination frequency (`12.0%` vs `16.0%` overall; `17.6%` vs `22.2%` substantive), and faster average response time (`15.39 s` vs `19.06 s`), while BM25 had higher substantive citation correctness (`38.9%` vs `35.3%`) and slightly lower average RSS. Both achieved `100.0%` correct refusal on Absent questions with `0` technical failures.

## Citation Validation & Privacy Boundaries
- **Privacy:** All document ingestion, retrieval, and LLM inference run strictly on `127.0.0.1`. Chat history lives only in `st.session_state` (no persistent chat storage on disk unless you explicitly click Download). Each question is answered independently (no conversational memory).
- **Citation Validation:** Structured JSON output verifies that model-selected `evidence_ids` map to actual retrieved physical PDF pages and rejects malformed, truncated, or contradictory responses. However, valid citation IDs do **not** guarantee 100% factual accuracy—always verify answers against the expandable supporting passages.

## Troubleshooting
- **Ollama Offline:** Start Ollama locally and verify `http://127.0.0.1:11434/api/tags` responds.
- **Missing Model:** Run `ollama pull qwen2.5:1.5b`.
- **Missing Chunks / PDF:** Ensure `data/curriculum.pdf` exists and run `python -m src.ingestion`.
- **Slow CPU Generation / Low RAM Warning:** On an 8 GB RAM CPU-only laptop, local generation typically takes 15–45 seconds; closing heavy browser tabs frees RAM for `llama-server.exe` (~1.2 GB RSS).

## Known Limitations
See [docs/known_limitations.md](docs/known_limitations.md) for documented retrieval weaknesses, hardware constraints, and memory-measurement caveats.

## Private University Market Research (Phase 8)
- **Deliverables:** `research/university_scoring.xlsx` (formula-driven 100-point scoring workbook) and `research/university_research_report.md` (market research report and top-five pilot recommendations).
- **Evidence Basis:** Publicly available university websites, NAAC accreditation records, and **NIRF 2025** ranking evidence across 25 eligible privately managed Indian universities.
- **Top Five Summary:** VIT (#1, 96/100), SRMIST (#2, 94/100), Amity University Uttar Pradesh (#3, 91/100), Chandigarh University (#4, 90/100), and a **three-way tie for fifth place at 88/100** between **Lovely Professional University (LPU)**, **Manipal Academy of Higher Education (MAHE)**, and **Amrita Vishwa Vidyapeetham**.
