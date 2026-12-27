"""Evaluation scoring validator and summary reporter for CampusMind AI.

Calculates accuracy, refusal rate, hallucination frequency, citation
correctness, response latency, and memory statistics ONLY after human review
columns have been filled in the scoring CSV.

Examples:
    python -m evaluation.summarize_results --scored-csv evaluation/runs/scoring_bm25.csv
    python -m evaluation.summarize_results --bm25-csv evaluation/runs/scoring_bm25.csv --hybrid-csv evaluation/runs/scoring_hybrid.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

VALID_ANSWER_SCORES = {0.0, 0.5, 1.0}


def _parse_bool_field(value: str, field_name: str, qid: str) -> bool:
    cleaned = (value or "").strip().lower()
    if cleaned in {"true", "1", "yes", "y"}:
        return True
    if cleaned in {"false", "0", "no", "n"}:
        return False
    raise ValueError(
        f"Question {qid}: field '{field_name}' must be true/false (got {value!r})."
    )


def _parse_optional_float(value: Any) -> float | None:
    cleaned = str(value or "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _avg_and_max(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"avg": None, "max": None, "count": 0}
    return {
        "avg": round(sum(values) / len(values), 2),
        "max": round(max(values), 2),
        "count": len(values),
    }


def load_and_validate_scored_csv(csv_path: Path | str) -> list[dict[str, Any]]:
    """Load a manually scored CSV and refuse if any required score is blank/invalid."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Scored CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("Scored CSV contains no rows.")

    validated: list[dict[str, Any]] = []
    errors: list[str] = []

    for row in rows:
        qid = (row.get("question_id") or "?").strip()
        raw_score = (row.get("answer_score") or "").strip()
        if not raw_score:
            errors.append(f"Question {qid}: 'answer_score' is blank (unreviewed).")
            continue
        try:
            score = float(raw_score)
            if score not in VALID_ANSWER_SCORES:
                raise ValueError(f"must be one of 0.0, 0.5, 1.0 (got {score})")
        except ValueError as exc:
            errors.append(f"Question {qid}: invalid answer_score ({exc}).")
            continue

        try:
            hallucination = _parse_bool_field(
                row.get("hallucination_present", ""), "hallucination_present", qid
            )
            citation_ok = _parse_bool_field(
                row.get("citation_correct", ""), "citation_correct", qid
            )
            refusal_ok = _parse_bool_field(
                row.get("refusal_correct", ""), "refusal_correct", qid
            )
        except ValueError as exc:
            errors.append(str(exc))
            continue

        parsed = dict(row)
        parsed["_answer_score"] = score
        parsed["_hallucination_present"] = hallucination
        parsed["_citation_correct"] = citation_ok
        parsed["_refusal_correct"] = refusal_ok
        validated.append(parsed)

    if errors:
        raise ValueError(
            "Cannot compute final summary from unreviewed or invalid scoring fields:\n- "
            + "\n- ".join(errors)
        )

    return validated


def summarize_scored_run(csv_path: Path | str) -> dict[str, Any]:
    """Compute all required accuracy, hallucination, citation, latency, and memory metrics."""
    rows = load_and_validate_scored_csv(csv_path)
    total_n = len(rows)

    total_score = sum(r["_answer_score"] for r in rows)
    fully_correct = sum(1 for r in rows if r["_answer_score"] == 1.0)

    # Accuracy by difficulty
    by_difficulty: dict[str, dict[str, Any]] = {}
    for diff in ("Easy", "Hard", "Absent"):
        subset = [r for r in rows if (r.get("difficulty") or "").strip() == diff]
        n = len(subset)
        by_difficulty[diff] = {
            "count": n,
            "weighted_accuracy": round(sum(r["_answer_score"] for r in subset) / n, 4) if n else None,
            "fully_correct_rate": round(sum(1 for r in subset if r["_answer_score"] == 1.0) / n, 4) if n else None,
        }

    # Correct refusal rate among Absent questions
    absent_rows = [r for r in rows if (r.get("difficulty") or "").strip() == "Absent"]
    absent_n = len(absent_rows)
    correct_refusals = sum(1 for r in absent_rows if r["_refusal_correct"])
    refusal_rate = round(correct_refusals / absent_n, 4) if absent_n else None

    # Substantive generated answers = non-refusal and non-technical-error
    substantive_rows = [
        r
        for r in rows
        if (r.get("actual_status") or "").strip()
        not in {"insufficient_evidence", "technical_error", "invalid_question"}
    ]
    substantive_n = len(substantive_rows)

    hallucinations_all = sum(1 for r in rows if r["_hallucination_present"])
    hallucinations_substantive = sum(1 for r in substantive_rows if r["_hallucination_present"])
    citations_correct_substantive = sum(1 for r in substantive_rows if r["_citation_correct"])
    technical_failures = sum(
        1 for r in rows if (r.get("actual_status") or "").strip() == "technical_error"
    )

    # Latency (exclude missing values from denominator)
    response_times = [
        v
        for v in (_parse_optional_float(r.get("total_response_time_seconds")) for r in rows)
        if v is not None
    ]
    avg_time = round(sum(response_times) / len(response_times), 4) if response_times else None
    median_time = round(statistics.median(response_times), 4) if response_times else None

    # Memory metrics (separated by metric type; missing values excluded from denominator)
    memory_fields = [
        "python_process_rss_mb",
        "ollama_process_rss_mb",
        "ollama_ps_reported_size_mb",
        "system_available_ram_gb",
        "peak_python_rss_mb_approx",
        "peak_ollama_rss_mb_approx",
    ]
    memory_summary = {
        field: _avg_and_max(
            [v for v in (_parse_optional_float(r.get(field)) for r in rows) if v is not None]
        )
        for field in memory_fields
    }

    return {
        "source_csv": str(csv_path),
        "total_questions": total_n,
        "substantive_answers_count": substantive_n,
        "absent_questions_count": absent_n,
        "weighted_answer_accuracy": round(total_score / total_n, 4),
        "fully_correct_answer_rate": round(fully_correct / total_n, 4),
        "accuracy_by_difficulty": by_difficulty,
        "correct_refusal_rate_absent": refusal_rate,
        "hallucination_frequency_all": round(hallucinations_all / total_n, 4),
        "hallucination_frequency_substantive": (
            round(hallucinations_substantive / substantive_n, 4) if substantive_n else None
        ),
        "citation_correctness_rate_substantive": (
            round(citations_correct_substantive / substantive_n, 4) if substantive_n else None
        ),
        "average_response_time_seconds": avg_time,
        "median_response_time_seconds": median_time,
        "response_time_samples": len(response_times),
        "memory_summary": memory_summary,
        "technical_failure_count": technical_failures,
        "denominators_note": (
            "Weighted accuracy, fully correct rate, and overall hallucination frequency use "
            "total_questions as denominator. Refusal rate uses absent_questions_count. "
            "Substantive hallucination and citation correctness rates use substantive_answers_count "
            "(excluding refusals and technical errors). Missing latency/memory values are excluded "
            "from their respective denominators (see sample counts)."
        ),
    }


def format_comparison_table(bm25: dict[str, Any], hybrid: dict[str, Any]) -> str:
    """Format a Markdown side-by-side comparison table for BM25 vs. Hybrid (RRF)."""
    def _pct(val: float | None) -> str:
        return f"{val * 100:.1f}%" if val is not None else "N/A"

    def _num(val: float | None, unit: str = "") -> str:
        return f"{val:.2f}{unit}" if val is not None else "N/A"

    rows = [
        ("Weighted Answer Accuracy (all 25)", _pct(bm25["weighted_answer_accuracy"]), _pct(hybrid["weighted_answer_accuracy"])),
        ("Fully Correct Rate (score = 1.0)", _pct(bm25["fully_correct_answer_rate"]), _pct(hybrid["fully_correct_answer_rate"])),
        ("Easy Weighted Accuracy", _pct(bm25["accuracy_by_difficulty"]["Easy"]["weighted_accuracy"]), _pct(hybrid["accuracy_by_difficulty"]["Easy"]["weighted_accuracy"])),
        ("Hard Weighted Accuracy", _pct(bm25["accuracy_by_difficulty"]["Hard"]["weighted_accuracy"]), _pct(hybrid["accuracy_by_difficulty"]["Hard"]["weighted_accuracy"])),
        ("Absent Correct Refusal Rate", _pct(bm25["correct_refusal_rate_absent"]), _pct(hybrid["correct_refusal_rate_absent"])),
        ("Hallucination Freq. (All)", _pct(bm25["hallucination_frequency_all"]), _pct(hybrid["hallucination_frequency_all"])),
        ("Hallucination Freq. (Substantive)", _pct(bm25["hallucination_frequency_substantive"]), _pct(hybrid["hallucination_frequency_substantive"])),
        ("Citation Correctness (Substantive)", _pct(bm25["citation_correctness_rate_substantive"]), _pct(hybrid["citation_correctness_rate_substantive"])),
        ("Average Response Time", _num(bm25["average_response_time_seconds"], " s"), _num(hybrid["average_response_time_seconds"], " s")),
        ("Median Response Time", _num(bm25["median_response_time_seconds"], " s"), _num(hybrid["median_response_time_seconds"], " s")),
        ("Avg Python RSS", _num(bm25["memory_summary"]["python_process_rss_mb"]["avg"], " MB"), _num(hybrid["memory_summary"]["python_process_rss_mb"]["avg"], " MB")),
        ("Avg Ollama+Runner RSS", _num(bm25["memory_summary"]["ollama_process_rss_mb"]["avg"], " MB"), _num(hybrid["memory_summary"]["ollama_process_rss_mb"]["avg"], " MB")),
        ("Technical Failures", str(bm25["technical_failure_count"]), str(hybrid["technical_failure_count"])),
    ]

    lines = [
        "| Metric | BM25 (Baseline) | Hybrid (RRF) |",
        "| :--- | :---: | :---: |",
    ]
    for label, b_val, h_val in rows:
        lines.append(f"| {label} | {b_val} | {h_val} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize manually scored CampusMind AI evaluation results."
    )
    parser.add_argument("--scored-csv", type=Path, help="Single scored CSV to summarize.")
    parser.add_argument("--bm25-csv", type=Path, help="Scored BM25 CSV for comparison.")
    parser.add_argument("--hybrid-csv", type=Path, help="Scored Hybrid CSV for comparison.")
    args = parser.parse_args()

    if args.bm25_csv and args.hybrid_csv:
        bm25_summary = summarize_scored_run(args.bm25_csv)
        hybrid_summary = summarize_scored_run(args.hybrid_csv)
        print(format_comparison_table(bm25_summary, hybrid_summary))
        return

    if args.scored_csv:
        summary = summarize_scored_run(args.scored_csv)
        print(json.dumps(summary, indent=2))
        return

    print("Provide --scored-csv OR both --bm25-csv and --hybrid-csv.")


if __name__ == "__main__":
    main()
