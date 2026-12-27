"""Unit tests for CampusMindAssistant RAG pipeline (src/rag.py) with mocked LLM."""

import json
from unittest.mock import MagicMock, patch

import config
from src.llm import OllamaClientError
from src.metrics import get_ollama_ps_info
from src.rag import CampusMindAssistant, parse_citations
from src.retrieval import DocumentRetriever


TEST_CHUNKS = [
    {
        "chunk_id": "curriculum_p080_c003",
        "source": "curriculum.pdf",
        "page_number": 80,
        "text": "Discrete Mathematics covers proof systems, combinatorics, number theory, and graph theory.",
        "word_count": 11,
    },
    {
        "chunk_id": "curriculum_p081_c001",
        "source": "curriculum.pdf",
        "page_number": 81,
        "text": "Graph theory topics include minimal spanning tree and graph coloring problems.",
        "word_count": 11,
    },
    {
        "chunk_id": "curriculum_p120_c001",
        "source": "curriculum.pdf",
        "page_number": 120,
        "text": "Summer internship guidelines require industrial training and a final project report.",
        "word_count": 11,
    },
]


def _make_assistant(
    llm_return: dict | None = None,
    llm_error: Exception | None = None,
) -> CampusMindAssistant:
    retriever = DocumentRetriever(chunks=TEST_CHUNKS)
    mock_llm = MagicMock()
    if llm_error is not None:
        mock_llm.generate.side_effect = llm_error
    else:
        default_payload = json.dumps(
            {
                "answer": "Discrete Mathematics covers proof systems, combinatorics, number theory, and graph theory.",
                "evidence_ids": ["S1"],
                "insufficient_evidence": False,
            }
        )
        mock_llm.generate.return_value = llm_return or {
            "text": default_payload,
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 1.2,
            "done_reason": "stop",
            "is_truncated": False,
            "stats": {
                "eval_count": 15,
                "generated_tokens_per_second": 12.5,
                "done_reason": "stop",
                "is_truncated": False,
            },
        }
    return CampusMindAssistant(retriever=retriever, llm_client=mock_llm)


def test_valid_structured_json_output_and_fields() -> None:
    """Verify valid structured JSON maps evidence_ids to PDF pages and sets status=answered."""
    assistant = _make_assistant()
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25", top_k=2)

    assert res["status"] == "answered"
    assert res["citation_validation_status"] == "valid"
    assert len(res["cited_sources"]) == 1
    assert res["cited_sources"][0]["evidence_id"] == "S1"
    assert res["cited_sources"][0]["page_number"] in {80, 81}
    assert res["retrieval_time_ms"] >= 0.0
    assert res["generation_time_seconds"] is not None
    assert res["total_response_time_seconds"] >= 0.0
    assert res["ollama_stats"]["eval_count"] == 15
    assert "python_process_rss_mb" in res["memory_stats"]
    assert "peak_python_rss_mb_approx" in res["memory_stats"]
    assert res["error"] is None


def test_malformed_json_is_rejected() -> None:
    """Verify non-JSON output fails validation cleanly."""
    assistant = _make_assistant(
        llm_return={
            "text": "Not valid JSON at all",
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 0.5,
            "done_reason": "stop",
            "is_truncated": False,
            "stats": {},
        }
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "citation_validation_failed"
    assert res["citation_validation_status"] == "malformed_json"
    assert res["error"]["type"] == "malformed_json"


def test_unknown_evidence_id_is_flagged() -> None:
    """Verify fabricated evidence_ids like S9 fail validation."""
    payload = json.dumps(
        {
            "answer": "Graph theory is covered.",
            "evidence_ids": ["S9"],
            "insufficient_evidence": False,
        }
    )
    assistant = _make_assistant(
        llm_return={
            "text": payload,
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 0.5,
            "done_reason": "stop",
            "is_truncated": False,
            "stats": {},
        }
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "citation_validation_failed"
    assert res["citation_validation_status"] == "invalid_citation_ids"
    assert res["error"]["type"] == "invalid_citation_ids"


def test_missing_evidence_ids_are_flagged_as_unverified() -> None:
    """Verify factual answers with empty evidence_ids are flagged."""
    payload = json.dumps(
        {
            "answer": "Discrete Mathematics covers combinatorics and graph theory.",
            "evidence_ids": [],
            "insufficient_evidence": False,
        }
    )
    assistant = _make_assistant(
        llm_return={
            "text": payload,
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 0.5,
            "done_reason": "stop",
            "is_truncated": False,
            "stats": {},
        }
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "citation_validation_failed"
    assert res["citation_validation_status"] == "missing_citations"
    assert res["error"]["type"] == "missing_citations"


def test_contradictory_refusal_and_citations_rejected() -> None:
    """Verify insufficient_evidence=True combined with non-empty evidence_ids is rejected."""
    payload = json.dumps(
        {
            "answer": config.INSUFFICIENT_EVIDENCE_RESPONSE,
            "evidence_ids": ["S1"],
            "insufficient_evidence": True,
        }
    )
    assistant = _make_assistant(
        llm_return={
            "text": payload,
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 0.4,
            "done_reason": "stop",
            "is_truncated": False,
            "stats": {},
        }
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "citation_validation_failed"
    assert res["citation_validation_status"] == "contradictory_refusal"
    assert res["error"]["type"] == "contradictory_refusal"


def test_truncated_generation_is_flagged_and_not_verified() -> None:
    """Verify done_reason='length' (is_truncated=True) returns status=truncated_answer."""
    assistant = _make_assistant(
        llm_return={
            "text": '{"answer": "Partial answer...',
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 2.0,
            "done_reason": "length",
            "is_truncated": True,
            "stats": {"done_reason": "length", "is_truncated": True},
        }
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "truncated_answer"
    assert res["citation_validation_status"] == "truncated_generation"
    assert res["error"]["type"] == "truncated_generation"


def test_empty_question_returns_invalid_question() -> None:
    """Verify empty questions are rejected before retrieval or LLM calls."""
    assistant = _make_assistant()
    res = assistant.answer_question("   ")
    assert res["status"] == "invalid_question"
    assistant.llm_client.generate.assert_not_called()


def test_no_retrieval_evidence_refuses_without_calling_llm() -> None:
    """Verify queries with zero lexical evidence refuse safely without calling Ollama."""
    assistant = _make_assistant()
    res = assistant.answer_question("xylophone quantum_nebula_999", mode="bm25")
    assert res["status"] == "insufficient_evidence"
    assert res["answer"] == config.INSUFFICIENT_EVIDENCE_RESPONSE
    assert res["citation_validation_status"] == "not_applicable_no_evidence"
    assistant.llm_client.generate.assert_not_called()


def test_correct_structured_refusal() -> None:
    """Verify insufficient_evidence=True with empty evidence_ids classifies cleanly."""
    payload = json.dumps(
        {
            "answer": config.INSUFFICIENT_EVIDENCE_RESPONSE,
            "evidence_ids": [],
            "insufficient_evidence": True,
        }
    )
    assistant = _make_assistant(
        llm_return={
            "text": payload,
            "model": "qwen2.5:1.5b",
            "wall_time_seconds": 0.4,
            "done_reason": "stop",
            "is_truncated": False,
            "stats": {},
        }
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "insufficient_evidence"
    assert res["answer"] == config.INSUFFICIENT_EVIDENCE_RESPONSE
    assert res["citation_validation_status"] == "not_applicable_refusal"


def test_technical_error_not_misclassified_as_insufficient_evidence() -> None:
    """Verify Ollama connection/timeout errors return status=technical_error."""
    assistant = _make_assistant(
        llm_error=OllamaClientError("connection_error", "Ollama server down")
    )
    res = assistant.answer_question("What does Discrete Mathematics cover?", mode="bm25")
    assert res["status"] == "technical_error"
    assert res["error"]["type"] == "connection_error"
    assert "Ollama server down" in res["error"]["message"]


def test_memory_monitoring_ollama_ps_fallback() -> None:
    """Verify /api/ps returns None gracefully when Ollama is unreachable."""
    with patch("src.metrics.requests.get", side_effect=OSError("unreachable")):
        assert get_ollama_ps_info() is None


def test_parse_citations_deduplicates_preserving_order() -> None:
    assert parse_citations("See [S2], [S1], and [S2] again.") == ["S2", "S1"]


ELECTROMAGNETIC_CURRICULUM_CHUNK = {
    "chunk_id": "curriculum_p031_c001",
    "source": "curriculum.pdf",
    "page_number": 31,
    "text": (
        "SEMESTER I Course Code : BS101 Course Title : Physics- I Number of Credits : 5.5 "
        "(L: 3, T: 1, P: 3) Course Category : BS Course Contents in Physics (Any One) : "
        "i. Introduction to Electromagnetic Theory ii. Introduction to Mechanics "
        "Introduction to Electromagnetic Theory Pre-requisites (if any): Mathematics course "
        "with vector calculus Module 1: Electrostatics in vacuum Calculation of electric field "
        "and electrostatic potential for a charge distribution; Divergence and curl of "
        "electrostatic field; Module 2: Electrostatics in a linear dielectric medium"
    ),
    "word_count": 78,
}

UNRELATED_NPTEL_AND_MECHANICS_CHUNK = {
    "chunk_id": "curriculum_p033_c001",
    "source": "curriculum.pdf",
    "page_number": 33,
    "text": (
        "Alternative NPTEL/SWAYAM Course: 1 INTRODUCTION TO ELECTROMAGNETIC THEORY "
        "PROF. MANOJ HARBOLA IIT KANPUR "
        "-------------------------------------------------------------------------------- "
        "Introduction to Mechanics Pre-requisites (if any): High School Education "
        "Module 1 Transformation of scalars and vectors under Rotation transformation;"
    ),
    "word_count": 37,
}


def test_electromagnetic_theory_module_1_returns_exact_heading_without_course_title() -> None:
    """Regression test: Module 1 in Introduction to Electromagnetic Theory -> 'Electrostatics in vacuum.'"""
    retriever = DocumentRetriever(chunks=[ELECTROMAGNETIC_CURRICULUM_CHUNK, *TEST_CHUNKS])
    mock_llm = MagicMock()
    # Even if the model combines the course title with the module heading, the pipeline cleans it.
    mock_llm.generate.return_value = {
        "text": json.dumps(
            {
                "answer": "Introduction to Electromagnetic Theory - Module 1: Electrostatics in vacuum",
                "evidence_ids": ["S1"],
                "insufficient_evidence": False,
            }
        ),
        "model": "qwen2.5:1.5b",
        "wall_time_seconds": 0.6,
        "done_reason": "stop",
        "is_truncated": False,
        "stats": {},
    }
    assistant = CampusMindAssistant(retriever=retriever, llm_client=mock_llm)
    res = assistant.answer_question(
        "What is Module 1 in Introduction to Electromagnetic Theory?",
        mode="bm25",
        top_k=2,
    )

    assert res["status"] == "answered"
    assert res["answer"] == "Electrostatics in vacuum."
    assert res["citation_validation_status"] == "valid"
    assert len(res["cited_sources"]) == 1
    assert res["cited_sources"][0]["chunk_id"] == "curriculum_p031_c001"
    assert res["cited_sources"][0]["page_number"] == 31


def test_electromagnetic_theory_module_1_refuses_when_passage_absent() -> None:
    """Regression test: when the curriculum passage is absent, refuse instead of guessing even with a valid citation ID."""
    retriever = DocumentRetriever(chunks=[UNRELATED_NPTEL_AND_MECHANICS_CHUNK, *TEST_CHUNKS])
    mock_llm = MagicMock()
    # Simulate a model guessing/hallucinating with a valid citation ID (S1)
    mock_llm.generate.return_value = {
        "text": json.dumps(
            {
                "answer": "Transformation of scalars and vectors under Rotation transformation",
                "evidence_ids": ["S1"],
                "insufficient_evidence": False,
            }
        ),
        "model": "qwen2.5:1.5b",
        "wall_time_seconds": 0.5,
        "done_reason": "stop",
        "is_truncated": False,
        "stats": {},
    }
    assistant = CampusMindAssistant(retriever=retriever, llm_client=mock_llm)
    res = assistant.answer_question(
        "What is Module 1 in Introduction to Electromagnetic Theory?",
        mode="bm25",
        top_k=2,
    )

    assert res["status"] == "insufficient_evidence"
    assert res["answer"] == config.INSUFFICIENT_EVIDENCE_RESPONSE
    assert res["cited_sources"] == []
