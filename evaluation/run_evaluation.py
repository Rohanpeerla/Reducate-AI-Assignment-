"""Reproducible evaluation runner for CampusMind AI (25-question benchmark).

Validates the manually authored dataset (`evaluation/questions.csv`), initializes
``CampusMindAssistant`` once, runs questions sequentially to keep RAM low, and
persists machine-readable JSON + a human-scoring CSV immediately after each
question so interrupted runs can be resumed safely.

Examples:
    python -m evaluation.run_evaluation --dataset evaluation/questions.csv --validate-only
    python -m evaluation.run_evaluation --dataset evaluation/questions.csv --mode bm25 --output-dir evaluation/runs
    python -m evaluation.run_evaluation --dataset evaluation/questions.csv --mode bm25 --output-dir evaluation/runs --resume
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import config
from src.rag import CampusMindAssistant
from src.retrieval import SUPPORTED_MODES

REQUIRED_DATASET_COLUMNS: list[str] = [
    "question_id",
    "difficulty",
    "question",
    "expected_answer",
    "expected_pages",
    "expected_evidence",
    "expected_behavior",
]

MANUAL_SCORING_COLUMNS: list[str] = [
    "answer_score",
    "citation_correct",
    "hallucination_present",
    "refusal_correct",
    "reviewer_notes",
    "failure_category",
]

SCORING_CSV_COLUMNS: list[str] = [
    "question_id",
    "difficulty",
    "question",
    "expected_answer",
    "expected_pages",
    "expected_behavior",
    "actual_answer",
    "actual_status",
    "retrieved_pdf_pages",
    "cited_pdf_pages",
    "citation_validation_status",
    "is_truncated",
    "retrieval_time_ms",
    "generation_time_seconds",
    "total_response_time_seconds",
    "python_process_rss_mb",
    "ollama_process_rss_mb",
    "ollama_ps_reported_size_mb",
    "system_available_ram_gb",
    "peak_python_rss_mb_approx",
    "peak_ollama_rss_mb_approx",
    "prompt_eval_count",
    "eval_count",
    "generated_tokens_per_second",
    "technical_error",
    *MANUAL_SCORING_COLUMNS,
]


def compute_file_sha256(path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parse_expected_pages(raw_pages: str, max_pdf_pages: int | None) -> list[int]:
    """Parse comma- or semicolon-separated 1-based physical PDF page numbers."""
    parts = [p.strip() for p in raw_pages.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("expected_pages is empty")
    pages: list[int] = []
    for part in parts:
        if not part.isdigit():
            raise ValueError(f"invalid page number '{part}' (must be a positive integer)")
        num = int(part)
        if num < 1:
            raise ValueError(f"page number {num} must be >= 1")
        if max_pdf_pages is not None and num > max_pdf_pages:
            raise ValueError(
                f"page number {num} exceeds document page count ({max_pdf_pages})"
            )
        pages.append(num)
    return pages


def _load_document_metadata() -> dict[str, Any]:
    if config.SOURCE_METADATA_PATH.exists():
        try:
            return json.loads(config.SOURCE_METADATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def validate_dataset(
    csv_path: Path | str,
    max_pdf_pages: int | None = None,
) -> list[dict[str, str]]:
    """Validate the 25-question evaluation CSV and return its rows.

    Raises FileNotFoundError or ValueError with detailed reasons on any issue.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    if max_pdf_pages is None:
        doc_meta = _load_document_metadata()
        if isinstance(doc_meta.get("page_count"), int):
            max_pdf_pages = doc_meta["page_count"]

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Dataset CSV has no header row.")
        missing_cols = [c for c in REQUIRED_DATASET_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Dataset CSV is missing required columns: {missing_cols}")
        rows = list(reader)

    errors: list[str] = []
    if len(rows) != 25:
        errors.append(f"Expected exactly 25 questions, found {len(rows)}.")

    diff_counts = {"Easy": 0, "Hard": 0, "Absent": 0}
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    for idx, row in enumerate(rows, start=2):  # CSV line number (header is line 1)
        qid = (row.get("question_id") or "").strip()
        diff = (row.get("difficulty") or "").strip()
        question = (row.get("question") or "").strip()
        exp_answer = (row.get("expected_answer") or "").strip()
        exp_pages = (row.get("expected_pages") or "").strip()
        exp_evidence = (row.get("expected_evidence") or "").strip()
        exp_behavior = (row.get("expected_behavior") or "").strip().lower()

        if not qid:
            errors.append(f"Row {idx}: missing question_id.")
        elif qid in seen_ids:
            errors.append(f"Row {idx}: duplicate question_id '{qid}'.")
        else:
            seen_ids.add(qid)

        if diff not in diff_counts:
            errors.append(
                f"Row {idx} ({qid}): invalid difficulty '{diff}' (expected Easy, Hard, or Absent)."
            )
        else:
            diff_counts[diff] += 1

        if not question:
            errors.append(f"Row {idx} ({qid}): question is empty.")
        else:
            norm_q = " ".join(question.lower().split())
            if norm_q in seen_questions:
                errors.append(f"Row {idx} ({qid}): duplicate question text.")
            else:
                seen_questions.add(norm_q)

        expected_beh_for_diff = "refuse" if diff == "Absent" else "answer"
        if exp_behavior != expected_beh_for_diff:
            errors.append(
                f"Row {idx} ({qid}): expected_behavior is '{exp_behavior}', "
                f"expected '{expected_beh_for_diff}' for difficulty '{diff}'."
            )

        if diff in {"Easy", "Hard"}:
            if not exp_answer:
                errors.append(f"Row {idx} ({qid}): expected_answer is required for {diff} questions.")
            if not exp_evidence:
                errors.append(f"Row {idx} ({qid}): expected_evidence is required for {diff} questions.")
            try:
                _parse_expected_pages(exp_pages, max_pdf_pages=max_pdf_pages)
            except ValueError as exc:
                errors.append(f"Row {idx} ({qid}): invalid expected_pages ({exc}).")

    if diff_counts != {"Easy": 10, "Hard": 10, "Absent": 5}:
        errors.append(
            f"Expected difficulty distribution Easy=10, Hard=10, Absent=5; "
            f"found {diff_counts}."
        )

    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))

    return rows


def _build_experiment_config(
    dataset_path: Path,
    mode: str,
    top_k: int,
) -> dict[str, Any]:
    doc_meta = _load_document_metadata()
    return {
        "dataset_path": str(dataset_path),
        "dataset_sha256": compute_file_sha256(dataset_path),
        "document_sha256": doc_meta.get("sha256"),
        "document_title": doc_meta.get("title"),
        "retrieval_mode": mode,
        "top_k": top_k,
        "model": config.OLLAMA_MODEL,
        "model_options": {
            "temperature": config.DEFAULT_TEMPERATURE,
            "seed": config.DEFAULT_SEED,
            "num_ctx": config.DEFAULT_NUM_CTX,
            "num_predict": config.DEFAULT_NUM_PREDICT,
            "num_thread": config.DEFAULT_NUM_THREAD,
            "num_gpu": config.DEFAULT_NUM_GPU,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
        },
        "chunk_size": config.DEFAULT_CHUNK_SIZE,
        "chunk_overlap": config.DEFAULT_CHUNK_OVERLAP,
    }


def _result_to_csv_row(item: dict[str, Any]) -> dict[str, Any]:
    """Flatten one evaluation record into a scoring-template CSV row (blank human scores)."""
    raw = item["rag_result"]
    mem = raw.get("memory_stats") or {}
    stats = raw.get("ollama_stats") or {}
    ps_models = mem.get("ollama_ps_loaded_models") or []
    ps_size = ps_models[0].get("reported_size_mb") if ps_models else ""

    retrieved_pages = ",".join(
        str(c["page_number"]) for c in (raw.get("retrieved_chunks") or [])
    )
    cited_pages = ",".join(
        str(c["page_number"]) for c in (raw.get("cited_sources") or [])
    )
    err = raw.get("error")
    err_str = f"{err.get('type')}: {err.get('message')}" if isinstance(err, dict) else ""

    return {
        "question_id": item["question_id"],
        "difficulty": item["difficulty"],
        "question": item["question"],
        "expected_answer": item["expected_answer"],
        "expected_pages": item["expected_pages"],
        "expected_behavior": item["expected_behavior"],
        "actual_answer": raw.get("answer", ""),
        "actual_status": raw.get("status", ""),
        "retrieved_pdf_pages": retrieved_pages,
        "cited_pdf_pages": cited_pages,
        "citation_validation_status": raw.get("citation_validation_status", ""),
        "is_truncated": bool(stats.get("is_truncated", False)),
        "retrieval_time_ms": raw.get("retrieval_time_ms", ""),
        "generation_time_seconds": raw.get("generation_time_seconds", ""),
        "total_response_time_seconds": raw.get("total_response_time_seconds", ""),
        "python_process_rss_mb": mem.get("python_process_rss_mb", ""),
        "ollama_process_rss_mb": mem.get("ollama_process_rss_mb", ""),
        "ollama_ps_reported_size_mb": ps_size if ps_size is not None else "",
        "system_available_ram_gb": mem.get("system_available_ram_gb", ""),
        "peak_python_rss_mb_approx": mem.get("peak_python_rss_mb_approx", ""),
        "peak_ollama_rss_mb_approx": mem.get("peak_ollama_rss_mb_approx", ""),
        "prompt_eval_count": stats.get("prompt_eval_count", ""),
        "eval_count": stats.get("eval_count", ""),
        "generated_tokens_per_second": stats.get("generated_tokens_per_second", ""),
        "technical_error": err_str if raw.get("status") == "technical_error" else "",
        # Leave all manual human-scoring columns blank for reviewer
        "answer_score": "",
        "citation_correct": "",
        "hallucination_present": "",
        "refusal_correct": "",
        "reviewer_notes": "",
        "failure_category": "",
    }


def _persist_outputs(
    json_path: Path,
    csv_path: Path,
    experiment_config: dict[str, Any],
    run_timestamp: str,
    records: list[dict[str, Any]],
) -> None:
    """Save machine-readable JSON and scoring-template CSV atomically."""
    payload = {
        "run_timestamp": run_timestamp,
        "experiment_config": experiment_config,
        "completed_count": len(records),
        "results": records,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORING_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(_result_to_csv_row(rec))


def run_evaluation(
    dataset_path: Path | str,
    mode: str = config.DEFAULT_RETRIEVAL_MODE,
    output_dir: Path | str = Path("evaluation/runs"),
    top_k: int = config.DEFAULT_TOP_K,
    resume: bool = False,
    limit: int | None = None,
    assistant: CampusMindAssistant | None = None,
    max_pdf_pages: int | None = None,
) -> dict[str, Any]:
    """Execute the sequential evaluation benchmark with immediate per-item saving."""
    ds_path = Path(dataset_path)
    rows = validate_dataset(ds_path, max_pdf_pages=max_pdf_pages)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"results_{mode}.json"
    csv_path = out_dir / f"scoring_{mode}.csv"

    exp_config = _build_experiment_config(ds_path, mode=mode, top_k=top_k)
    run_timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    records: list[dict[str, Any]] = []
    completed_ids: set[str] = set()

    if resume and json_path.exists():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        prev_cfg = existing.get("experiment_config") or {}
        for key in ("dataset_sha256", "retrieval_mode", "top_k", "model"):
            if prev_cfg.get(key) != exp_config.get(key):
                raise ValueError(
                    f"Cannot resume: mismatch in '{key}' "
                    f"(previous={prev_cfg.get(key)!r}, current={exp_config.get(key)!r})."
                )
        records = list(existing.get("results") or [])
        completed_ids = {r["question_id"] for r in records}
        run_timestamp = existing.get("run_timestamp", run_timestamp)

    # Initialize CampusMindAssistant ONCE per evaluation run
    active_assistant = assistant or CampusMindAssistant()

    target_rows = rows[:limit] if limit is not None else rows
    for row in target_rows:
        qid = row["question_id"].strip()
        if qid in completed_ids:
            continue

        rag_result = active_assistant.answer_question(
            question=row["question"].strip(),
            mode=mode,
            top_k=top_k,
        )
        record = {
            "question_id": qid,
            "difficulty": row["difficulty"].strip(),
            "question": row["question"].strip(),
            "expected_answer": (row.get("expected_answer") or "").strip(),
            "expected_pages": (row.get("expected_pages") or "").strip(),
            "expected_evidence": (row.get("expected_evidence") or "").strip(),
            "expected_behavior": (row.get("expected_behavior") or "").strip().lower(),
            "rag_result": rag_result,
        }
        records.append(record)
        completed_ids.add(qid)

        # Persist immediately after each question so interruptions lose zero work
        _persist_outputs(json_path, csv_path, exp_config, run_timestamp, records)

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "completed_count": len(records),
        "experiment_config": exp_config,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CampusMind AI 25-question local evaluation runner."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/questions.csv"),
        help="Path to the 25-question CSV dataset.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=SUPPORTED_MODES,
        default=config.DEFAULT_RETRIEVAL_MODE,
        help="Retrieval mode to evaluate (default: bm25).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/runs"),
        help="Directory to write JSON results and scoring CSV.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        help="Number of chunks to retrieve (default: 3).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run in --output-dir (verifies matching config).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of questions for debugging.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the dataset CSV and exit without running the LLM.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.validate_only:
        rows = validate_dataset(args.dataset)
        print(f"Dataset valid: {len(rows)} questions (SHA-256: {compute_file_sha256(args.dataset)})")
        return

    summary = run_evaluation(
        dataset_path=args.dataset,
        mode=args.mode,
        output_dir=args.output_dir,
        top_k=args.top_k,
        resume=args.resume,
        limit=args.limit,
    )
    print(f"Evaluation complete ({summary['completed_count']} questions).")
    print(f"JSON results : {summary['json_path']}")
    print(f"Scoring CSV  : {summary['csv_path']}")


if __name__ == "__main__":
    main()
