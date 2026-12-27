"""Unit tests for the CampusMind AI evaluation framework (evaluation/)."""

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from evaluation.run_evaluation import (
    MANUAL_SCORING_COLUMNS,
    REQUIRED_DATASET_COLUMNS,
    run_evaluation,
    validate_dataset,
)
from evaluation.summarize_results import (
    format_comparison_table,
    summarize_scored_run,
)


def _write_valid_25_csv(path: Path) -> Path:
    """Create a synthetic valid 25-question CSV for unit testing only."""
    rows = []
    for i in range(1, 11):
        rows.append(
            {
                "question_id": f"E{i:02d}",
                "difficulty": "Easy",
                "question": f"Easy sample question {i}?",
                "expected_answer": f"Easy answer {i}",
                "expected_pages": str(i),
                "expected_evidence": f"Evidence quote {i}",
                "expected_behavior": "answer",
            }
        )
    for i in range(1, 11):
        rows.append(
            {
                "question_id": f"H{i:02d}",
                "difficulty": "Hard",
                "question": f"Hard sample question {i}?",
                "expected_answer": f"Hard answer {i}",
                "expected_pages": f"{i},{i + 1}",
                "expected_evidence": f"Hard evidence quote {i}",
                "expected_behavior": "answer",
            }
        )
    for i in range(1, 6):
        rows.append(
            {
                "question_id": f"A{i:02d}",
                "difficulty": "Absent",
                "question": f"Absent sample question {i}?",
                "expected_answer": "",
                "expected_pages": "",
                "expected_evidence": "",
                "expected_behavior": "refuse",
            }
        )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_DATASET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _mock_assistant() -> MagicMock:
    assistant = MagicMock()

    def _fake_answer(question: str, mode: str = "bm25", top_k: int = 3) -> dict:
        if "Absent" in question:
            return {
                "question": question,
                "answer": "The provided document does not contain sufficient information to answer this question.",
                "status": "insufficient_evidence",
                "retrieval_mode": mode,
                "retrieved_chunks": [],
                "cited_sources": [],
                "citation_validation_status": "not_applicable_refusal",
                "retrieval_time_ms": 2.0,
                "generation_time_seconds": 10.0,
                "total_response_time_seconds": 10.01,
                "ollama_stats": {"eval_count": 12, "is_truncated": False},
                "memory_stats": {
                    "python_process_rss_mb": 125.0,
                    "ollama_process_rss_mb": 1200.0,
                    "ollama_ps_loaded_models": [{"reported_size_mb": 1060.0}],
                    "system_available_ram_gb": 1.2,
                    "peak_python_rss_mb_approx": 126.0,
                    "peak_ollama_rss_mb_approx": 1210.0,
                },
                "error": None,
            }
        return {
            "question": question,
            "answer": f"Mock answer for {question}",
            "status": "answered",
            "retrieval_mode": mode,
            "retrieved_chunks": [{"page_number": 10, "chunk_id": "curriculum_p010_c001"}],
            "cited_sources": [{"evidence_id": "S1", "page_number": 10, "chunk_id": "curriculum_p010_c001"}],
            "citation_validation_status": "valid",
            "retrieval_time_ms": 2.5,
            "generation_time_seconds": 20.0,
            "total_response_time_seconds": 20.05,
            "ollama_stats": {"prompt_eval_count": 100, "eval_count": 30, "generated_tokens_per_second": 1.5, "is_truncated": False},
            "memory_stats": {
                "python_process_rss_mb": 128.0,
                "ollama_process_rss_mb": 1210.0,
                "ollama_ps_loaded_models": [{"reported_size_mb": 1060.0}],
                "system_available_ram_gb": 1.1,
                "peak_python_rss_mb_approx": 129.0,
                "peak_ollama_rss_mb_approx": 1220.0,
            },
            "error": None,
        }

    assistant.answer_question.side_effect = _fake_answer
    return assistant


def test_validate_dataset_accepts_valid_25_questions(tmp_path: Path) -> None:
    ds = _write_valid_25_csv(tmp_path / "valid.csv")
    rows = validate_dataset(ds, max_pdf_pages=157)
    assert len(rows) == 25


def test_validate_dataset_rejects_placeholder_template(tmp_path: Path) -> None:
    """Verify a CSV containing a blank placeholder row fails validation."""
    placeholder_csv = tmp_path / "placeholder_questions.csv"
    with placeholder_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_DATASET_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "E01",
                "difficulty": "Easy",
                "question": "",
                "expected_answer": "",
                "expected_pages": "",
                "expected_evidence": "",
                "expected_behavior": "answer",
            }
        )

    with pytest.raises(ValueError, match="question is empty"):
        validate_dataset(placeholder_csv, max_pdf_pages=157)


def test_validate_dataset_catches_invalid_pages_and_duplicates(tmp_path: Path) -> None:
    ds = _write_valid_25_csv(tmp_path / "bad.csv")
    text = ds.read_text(encoding="utf-8")
    # Introduce out-of-range page number and duplicate question
    text = text.replace(",1,Evidence quote 1,", ",999,Evidence quote 1,")
    text = text.replace("Easy sample question 2?", "Easy sample question 1?")
    ds.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        validate_dataset(ds, max_pdf_pages=157)
    msg = str(exc_info.value)
    assert "exceeds document page count" in msg
    assert "duplicate question" in msg


def test_runner_serialization_and_interrupted_resume(tmp_path: Path) -> None:
    """Verify per-item persistence, blank human-scoring columns, and --resume recovery."""
    ds = _write_valid_25_csv(tmp_path / "questions.csv")
    out_dir = tmp_path / "runs"
    mock_asst = _mock_assistant()

    # Simulate partial run of first 2 questions
    first = run_evaluation(
        dataset_path=ds,
        mode="bm25",
        output_dir=out_dir,
        limit=2,
        assistant=mock_asst,
        max_pdf_pages=157,
    )
    assert first["completed_count"] == 2
    assert mock_asst.answer_question.call_count == 2

    # Resume up to 4 questions: only 2 new calls should be made
    resumed = run_evaluation(
        dataset_path=ds,
        mode="bm25",
        output_dir=out_dir,
        resume=True,
        limit=4,
        assistant=mock_asst,
        max_pdf_pages=157,
    )
    assert resumed["completed_count"] == 4
    assert mock_asst.answer_question.call_count == 4

    # Verify JSON metadata and blank manual scoring fields in CSV
    json_data = json.loads(Path(resumed["json_path"]).read_text(encoding="utf-8"))
    assert json_data["experiment_config"]["retrieval_mode"] == "bm25"
    assert len(json_data["experiment_config"]["dataset_sha256"]) == 64

    with Path(resumed["csv_path"]).open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4
    for col in MANUAL_SCORING_COLUMNS:
        assert csv_rows[0][col] == ""


def test_resume_rejects_mismatched_dataset(tmp_path: Path) -> None:
    ds = _write_valid_25_csv(tmp_path / "questions.csv")
    out_dir = tmp_path / "runs"
    run_evaluation(
        dataset_path=ds,
        mode="bm25",
        output_dir=out_dir,
        limit=1,
        assistant=_mock_assistant(),
        max_pdf_pages=157,
    )
    # Modify dataset to change its SHA-256
    ds.write_text(
        ds.read_text(encoding="utf-8").replace("Easy sample question 10?", "Modified question 10?"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dataset_sha256"):
        run_evaluation(
            dataset_path=ds,
            mode="bm25",
            output_dir=out_dir,
            resume=True,
            limit=2,
            assistant=_mock_assistant(),
            max_pdf_pages=157,
        )


def test_summarize_rejects_unreviewed_csv_and_computes_metrics(tmp_path: Path) -> None:
    """Verify unreviewed CSVs are rejected and scored CSVs compute exact metrics."""
    ds = _write_valid_25_csv(tmp_path / "questions.csv")
    out_dir = tmp_path / "runs"
    res = run_evaluation(
        dataset_path=ds,
        mode="bm25",
        output_dir=out_dir,
        assistant=_mock_assistant(),
        max_pdf_pages=157,
    )
    csv_path = Path(res["csv_path"])

    # Unreviewed CSV must be rejected
    with pytest.raises(ValueError, match="unreviewed"):
        summarize_scored_run(csv_path)

    # Fill manual scores and verify calculations
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0].keys())

    for r in rows:
        if r["difficulty"] == "Easy":
            r["answer_score"] = "1.0"
            r["citation_correct"] = "true"
            r["hallucination_present"] = "false"
            r["refusal_correct"] = "false"
        elif r["difficulty"] == "Hard":
            r["answer_score"] = "0.5"
            r["citation_correct"] = "true"
            r["hallucination_present"] = "false"
            r["refusal_correct"] = "false"
        else:
            r["answer_score"] = "1.0"
            r["citation_correct"] = "false"
            r["hallucination_present"] = "false"
            r["refusal_correct"] = "true"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_scored_run(csv_path)
    # 10*1.0 + 10*0.5 + 5*1.0 = 20.0 / 25 = 0.80
    assert summary["weighted_answer_accuracy"] == 0.8
    assert summary["fully_correct_answer_rate"] == 0.6  # 15 / 25
    assert summary["correct_refusal_rate_absent"] == 1.0
    assert summary["hallucination_frequency_all"] == 0.0
    assert summary["citation_correctness_rate_substantive"] == 1.0

    table = format_comparison_table(summary, summary)
    assert "| Weighted Answer Accuracy (all 25) | 80.0% | 80.0% |" in table
