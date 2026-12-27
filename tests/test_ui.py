"""Unit tests for Streamlit UI helpers and formatting (app.py) without model calls."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import requests

import app


MOCK_RESULT = {
    "question": "What topics are covered in Discrete Mathematics?",
    "answer": "Discrete Mathematics covers graph theory and combinatorics.",
    "status": "answered",
    "retrieval_mode": "bm25",
    "citation_validation_status": "valid",
    "retrieved_chunks": [
        {
            "chunk_id": "curriculum_p081_c001",
            "source": "curriculum.pdf",
            "page_number": 81,
            "text": "Graph theory problems including minimal spanning tree.",
            "word_count": 7,
            "retrieval_score": 12.73,
            "rank": 1,
            "retrieval_method": "bm25",
        },
        {
            "chunk_id": "curriculum_p065_c002",
            "source": "curriculum.pdf",
            "page_number": 65,
            "text": "Unrelated passage.",
            "word_count": 2,
            "retrieval_score": 8.33,
            "rank": 2,
            "retrieval_method": "bm25",
        },
    ],
    "cited_sources": [
        {
            "evidence_id": "S1",
            "chunk_id": "curriculum_p081_c001",
            "source": "curriculum.pdf",
            "page_number": 81,
            "text": "Graph theory problems including minimal spanning tree.",
        }
    ],
    "retrieval_time_ms": 2.58,
    "generation_time_seconds": 31.98,
    "total_response_time_seconds": 32.04,
    "ollama_stats": {"generated_tokens_per_second": 4.2},
    "memory_stats": {
        "python_process_rss_mb": 129.3,
        "ollama_process_rss_mb": 1189.3,
        "ollama_ps_loaded_models": [{"name": "qwen2.5:1.5b", "reported_size_mb": 1060.79}],
        "system_available_ram_gb": 0.71,
        "system_total_ram_gb": 7.84,
        "peak_python_rss_mb_approx": 129.5,
        "peak_ollama_rss_mb_approx": 1190.1,
        "low_ram_warning": True,
        "low_ram_warning_message": "Low available system RAM",
    },
    "error": None,
}


def test_status_presentation_covers_all_states() -> None:
    """Verify UI status presentation maps every RAG status to the right severity."""
    assert app.get_status_presentation({"status": "answered"})["level"] == "success"
    assert app.get_status_presentation({"status": "insufficient_evidence"})["level"] == "info"
    assert app.get_status_presentation({"status": "truncated_answer"})["level"] == "warning"
    assert app.get_status_presentation({"status": "citation_validation_failed"})["level"] == "warning"
    assert app.get_status_presentation({"status": "technical_error", "error": {"type": "timeout", "message": "timed out"}})["level"] == "error"


def test_split_cited_and_other_passages() -> None:
    """Verify cited passages are separated from uncited retrieved passages with scores preserved."""
    cited, other = app.split_cited_and_other_passages(MOCK_RESULT)
    assert len(cited) == 1
    assert cited[0]["evidence_id"] == "S1"
    assert cited[0]["retrieval_score"] == 12.73
    assert len(other) == 1
    assert other[0]["chunk_id"] == "curriculum_p065_c002"


def test_format_metric_handles_none_as_na() -> None:
    assert app.format_metric(None, " MB") == "N/A"
    assert app.format_metric(12.3456, " ms") == "12.35 ms"


def test_export_json_and_markdown_formats() -> None:
    """Verify JSON and Markdown export helpers produce valid, complete output."""
    exported_json = app.format_response_json(MOCK_RESULT)
    parsed = json.loads(exported_json)
    assert parsed["question"] == MOCK_RESULT["question"]
    assert parsed["cited_sources"][0]["page_number"] == 81

    exported_md = app.format_response_markdown(MOCK_RESULT)
    assert "Physical PDF Page 81" in exported_md
    assert "1060.79 MB" in exported_md
    assert "32.04 s" in exported_md


def test_load_source_metadata_missing_file_fallback(tmp_path: Path) -> None:
    """Verify missing metadata file returns empty dict instead of crashing."""
    assert app.load_source_metadata(tmp_path / "missing.json") == {}


def test_check_ollama_status_connected_and_disconnected() -> None:
    """Verify Ollama connectivity badge accurately reflects live API state."""
    mock_ok = MagicMock(status_code=200)
    mock_ok.json.return_value = {"models": [{"name": "qwen2.5:1.5b"}]}
    with patch("app.requests.get", return_value=mock_ok):
        status = app.check_ollama_status()
    assert status["connected"] is True
    assert status["model_available"] is True

    with patch("app.requests.get", side_effect=requests.ConnectionError("refused")):
        offline = app.check_ollama_status()
    assert offline["connected"] is False
    assert offline["model_available"] is False
