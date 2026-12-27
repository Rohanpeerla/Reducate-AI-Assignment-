"""Transfer completed human scores from manual_review.xlsx back into scoring CSVs.

Reads the 'BM25 Results' and 'Hybrid Results' worksheets from
``evaluation/runs/manual_review.xlsx`` and updates ONLY the 6 manual scoring
columns in ``scoring_bm25.csv`` and ``scoring_hybrid.csv`` without modifying
any raw experimental results or JSON files.

Run from the project root:
    python -m evaluation.transfer_scores
"""

from __future__ import annotations

import csv
from pathlib import Path

import openpyxl

from evaluation.run_evaluation import MANUAL_SCORING_COLUMNS


def _transfer_sheet_to_csv(wb: openpyxl.Workbook, sheet_name: str, csv_path: Path) -> int:
    ws = wb[sheet_name]
    headers = [cell.value for cell in ws[1]]
    col_idx = {name: i for i, name in enumerate(headers)}

    scores_by_qid: dict[str, dict[str, str]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        qid = str(row[col_idx["question_id"]] or "").strip()
        if not qid:
            continue
        scores_by_qid[qid] = {
            col: "" if row[col_idx[col]] is None else str(row[col_idx[col]]).strip()
            for col in MANUAL_SCORING_COLUMNS
        }

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    updated = 0
    for row in rows:
        qid = row["question_id"].strip()
        if qid in scores_by_qid:
            for col in MANUAL_SCORING_COLUMNS:
                row[col] = scores_by_qid[qid][col]
            updated += 1

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return updated


def transfer_scores(
    workbook_path: Path = Path("evaluation/runs/manual_review.xlsx"),
    bm25_csv: Path = Path("evaluation/runs/scoring_bm25.csv"),
    hybrid_csv: Path = Path("evaluation/runs/scoring_hybrid.csv"),
) -> tuple[int, int]:
    wb = openpyxl.load_workbook(workbook_path, data_only=True)
    b_count = _transfer_sheet_to_csv(wb, "BM25 Results", bm25_csv)
    h_count = _transfer_sheet_to_csv(wb, "Hybrid Results", hybrid_csv)
    return b_count, h_count


if __name__ == "__main__":
    b_n, h_n = transfer_scores()
    print(f"Transferred scores: BM25={b_n} rows, Hybrid={h_n} rows.")
