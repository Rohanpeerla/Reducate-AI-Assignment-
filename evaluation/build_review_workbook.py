"""Build the human-review Excel workbook (evaluation/runs/manual_review.xlsx).

Creates 5 formatted worksheets using ``openpyxl``:
  1. Evaluation Overview (experiment metadata, checksums, run stats)
  2. BM25 Results (all 25 questions + editable blank human-scoring columns)
  3. Hybrid Results (all 25 questions + editable blank human-scoring columns)
  4. Side-by-Side Comparison (BM25 vs Hybrid with editable blank scoring columns)
  5. Scoring Rubric (rubric definitions + fair scoring guide for PDF inconsistencies)

Run from the project root:
    python -m evaluation.build_review_workbook
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HEADER_FILL = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
SCORE_FILL = PatternFill(start_color="FFF9DB", end_color="FFF9DB", fill_type="solid")
WRAP_TOP = Alignment(vertical="top", wrap_text=True)

FAILURE_CATEGORIES = [
    "none",
    "retrieval_miss",
    "header_contamination",
    "hallucination",
    "incomplete_answer",
    "wrong_citation",
    "false_refusal",
    "missed_refusal",
    "truncated",
    "technical_error",
]


def _format_passages(rag_result: dict[str, Any]) -> str:
    cited = rag_result.get("cited_sources") or []
    if not cited:
        return ""
    parts = []
    for s in cited:
        parts.append(f"[{s['evidence_id']}] p.{s['page_number']}: {s['text'][:300]}")
    return "\n\n".join(parts)


def _cited_pages_str(rag_result: dict[str, Any]) -> str:
    return ", ".join(str(s["page_number"]) for s in (rag_result.get("cited_sources") or []))


def _style_sheet(ws: Any, col_widths: dict[int, int], score_cols: list[int]) -> None:
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = WRAP_TOP
            if cell.column in score_cols:
                cell.fill = SCORE_FILL

    for col_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def _add_scoring_validations(ws: Any, start_col: int, max_row: int) -> None:
    """Attach dropdown validations to answer_score, booleans, and failure_category."""
    dv_score = DataValidation(type="list", formula1='"0.0,0.5,1.0"', allow_blank=True)
    dv_bool = DataValidation(type="list", formula1='"true,false"', allow_blank=True)
    dv_fail = DataValidation(
        type="list",
        formula1='"' + ",".join(FAILURE_CATEGORIES) + '"',
        allow_blank=True,
    )
    ws.add_data_validation(dv_score)
    ws.add_data_validation(dv_bool)
    ws.add_data_validation(dv_fail)

    c_score = get_column_letter(start_col)
    c_cit = get_column_letter(start_col + 1)
    c_hal = get_column_letter(start_col + 2)
    c_ref = get_column_letter(start_col + 3)
    c_fail = get_column_letter(start_col + 5)

    dv_score.add(f"{c_score}2:{c_score}{max_row}")
    dv_bool.add(f"{c_cit}2:{c_cit}{max_row}")
    dv_bool.add(f"{c_hal}2:{c_hal}{max_row}")
    dv_bool.add(f"{c_ref}2:{c_ref}{max_row}")
    dv_fail.add(f"{c_fail}2:{c_fail}{max_row}")


def _populate_single_mode_sheet(ws: Any, results: list[dict[str, Any]]) -> None:
    headers = [
        "question_id",
        "difficulty",
        "question",
        "expected_answer",
        "expected_pages",
        "expected_evidence",
        "actual_answer",
        "actual_status",
        "cited_pdf_pages",
        "supporting_passages",
        "total_response_time_seconds",
        "python_rss_mb",
        "ollama_runner_rss_mb",
        "answer_score",
        "citation_correct",
        "hallucination_present",
        "refusal_correct",
        "reviewer_notes",
        "failure_category",
    ]
    ws.append(headers)
    for rec in results:
        raw = rec["rag_result"]
        mem = raw.get("memory_stats") or {}
        ws.append(
            [
                rec["question_id"],
                rec["difficulty"],
                rec["question"],
                rec["expected_answer"],
                rec["expected_pages"],
                rec["expected_evidence"],
                raw.get("answer", ""),
                raw.get("status", ""),
                _cited_pages_str(raw),
                _format_passages(raw),
                raw.get("total_response_time_seconds"),
                mem.get("python_process_rss_mb"),
                mem.get("ollama_process_rss_mb"),
                "", "", "", "", "", "",  # Blank human scoring fields
            ]
        )

    widths = {
        1: 12, 2: 10, 3: 36, 4: 40, 5: 14, 6: 36, 7: 42, 8: 20, 9: 14,
        10: 44, 11: 14, 12: 14, 13: 16, 14: 13, 15: 15, 16: 18, 17: 15, 18: 28, 19: 18,
    }
    _style_sheet(ws, widths, score_cols=list(range(14, 20)))
    _add_scoring_validations(ws, start_col=14, max_row=len(results) + 1)


def build_workbook(
    bm25_json: Path = Path("evaluation/runs/results_bm25.json"),
    hybrid_json: Path = Path("evaluation/runs/results_hybrid.json"),
    output_xlsx: Path = Path("evaluation/runs/manual_review.xlsx"),
) -> Path:
    bm25_data = json.loads(bm25_json.read_text(encoding="utf-8"))
    hybrid_data = json.loads(hybrid_json.read_text(encoding="utf-8"))

    bm25_results = bm25_data["results"]
    hybrid_results = hybrid_data["results"]
    hybrid_by_id = {r["question_id"]: r for r in hybrid_results}

    wb = openpyxl.Workbook()

    # 1. Evaluation Overview
    ws_over = wb.active
    ws_over.title = "Evaluation Overview"
    ws_over.append(["Field", "BM25 (Baseline)", "Hybrid (RRF)"])
    b_cfg = bm25_data["experiment_config"]
    h_cfg = hybrid_data["experiment_config"]
    b_times = [r["rag_result"]["total_response_time_seconds"] for r in bm25_results]
    h_times = [r["rag_result"]["total_response_time_seconds"] for r in hybrid_results]

    overview_rows = [
        ("Run Timestamp", bm25_data["run_timestamp"], hybrid_data["run_timestamp"]),
        ("Completed Questions", len(bm25_results), len(hybrid_results)),
        ("Model", b_cfg["model"], h_cfg["model"]),
        ("Top-K", b_cfg["top_k"], h_cfg["top_k"]),
        ("Dataset SHA-256", b_cfg["dataset_sha256"], h_cfg["dataset_sha256"]),
        ("Document SHA-256", b_cfg["document_sha256"], h_cfg["document_sha256"]),
        ("Avg Response Time (s)", round(sum(b_times) / len(b_times), 2), round(sum(h_times) / len(h_times), 2)),
        ("Median Response Time (s)", round(statistics.median(b_times), 2), round(statistics.median(h_times), 2)),
        ("Total Runtime (s)", round(sum(b_times), 2), round(sum(h_times), 2)),
    ]
    for row in overview_rows:
        ws_over.append(list(row))
    _style_sheet(ws_over, {1: 28, 2: 46, 3: 46}, score_cols=[])

    # 2. BM25 Results
    ws_bm25 = wb.create_sheet("BM25 Results")
    _populate_single_mode_sheet(ws_bm25, bm25_results)

    # 3. Hybrid Results
    ws_hybrid = wb.create_sheet("Hybrid Results")
    _populate_single_mode_sheet(ws_hybrid, hybrid_results)

    # 4. Side-by-Side Comparison
    ws_cmp = wb.create_sheet("Side-by-Side Comparison")
    cmp_headers = [
        "Question ID", "Difficulty", "Question", "Expected Answer", "Expected PDF Pages",
        "Expected Supporting Evidence",
        "BM25 Answer", "BM25 Status", "BM25 Cited Pages", "BM25 Supporting Passages", "BM25 Response Time (s)",
        "BM25 Answer Score", "BM25 Citation Correct", "BM25 Hallucination Present", "BM25 Refusal Correct", "BM25 Reviewer Notes",
        "Hybrid Answer", "Hybrid Status", "Hybrid Cited Pages", "Hybrid Supporting Passages", "Hybrid Response Time (s)",
        "Hybrid Answer Score", "Hybrid Citation Correct", "Hybrid Hallucination Present", "Hybrid Refusal Correct", "Hybrid Reviewer Notes",
    ]
    ws_cmp.append(cmp_headers)
    for b_rec in bm25_results:
        qid = b_rec["question_id"]
        h_rec = hybrid_by_id[qid]
        b_raw = b_rec["rag_result"]
        h_raw = h_rec["rag_result"]
        ws_cmp.append(
            [
                qid, b_rec["difficulty"], b_rec["question"], b_rec["expected_answer"],
                b_rec["expected_pages"], b_rec["expected_evidence"],
                b_raw.get("answer", ""), b_raw.get("status", ""), _cited_pages_str(b_raw),
                _format_passages(b_raw), b_raw.get("total_response_time_seconds"),
                "", "", "", "", "",
                h_raw.get("answer", ""), h_raw.get("status", ""), _cited_pages_str(h_raw),
                _format_passages(h_raw), h_raw.get("total_response_time_seconds"),
                "", "", "", "", "",
            ]
        )
    cmp_widths = {
        1: 12, 2: 10, 3: 34, 4: 38, 5: 14, 6: 34,
        7: 40, 8: 18, 9: 14, 10: 40, 11: 14, 12: 14, 13: 15, 14: 18, 15: 15, 16: 24,
        17: 40, 18: 18, 19: 14, 20: 40, 21: 14, 22: 14, 23: 15, 24: 18, 25: 15, 26: 24,
    }
    _style_sheet(ws_cmp, cmp_widths, score_cols=[12, 13, 14, 15, 16, 22, 23, 24, 25, 26])

    # 5. Scoring Rubric
    ws_rubric = wb.create_sheet("Scoring Rubric")
    ws_rubric.append(["Field / Rule", "Allowed Values", "Scoring Guidance"])
    rubric_rows = [
        ("answer_score", "1.0, 0.5, 0.0", "1.0 = Correct and sufficiently complete answer (or correct refusal for Absent). 0.5 = Partially correct or incomplete. 0.0 = Incorrect, unsupported, wrong refusal, or technical failure."),
        ("citation_correct", "true, false", "true ONLY if the cited PDF page(s) actually support the generated answer. Valid citation IDs do NOT automatically mean factually correct citations. Set false for Absent refusals."),
        ("hallucination_present", "true, false", "true if the answer contains an unsupported or contradicted factual claim relative to the PDF. Do not automatically label every incorrect or incomplete answer as a hallucination."),
        ("refusal_correct", "true, false", "true if an Absent question received an insufficient-evidence refusal. false otherwise (including false refusals on answerable questions)."),
        ("Conflicting PDF Source Info (E02)", "Fair Scoring", "Mathematics-I is listed as BS103 on PDF Page 17 and MT-102 on PDF Page 39. Award full credit (1.0) if the assistant accurately reports either code with its matching page, or both."),
        ("Conflicting PDF Source Info (H08)", "Fair Scoring", "Program Core Credits total 54 on PDF Pages 15 & 18, while the Page 17 section header prints 55. Award full credit (1.0) if the assistant accurately cites 54 (or notes the 54/55 discrepancy) alongside 18 PE credits."),
        ("Transferring Scores", "CLI Command", "Fill scores in 'BM25 Results' and 'Hybrid Results' sheets, save, then run: python -m evaluation.transfer_scores"),
    ]
    for row in rubric_rows:
        ws_rubric.append(list(row))
    _style_sheet(ws_rubric, {1: 30, 2: 20, 3: 85}, score_cols=[])

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_xlsx)
    return output_xlsx


if __name__ == "__main__":
    out = build_workbook()
    print(f"Saved manual review workbook to: {out}")
