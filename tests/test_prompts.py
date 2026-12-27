"""Unit tests for grounded RAG prompt construction (src/prompts.py)."""

import config
from src.prompts import build_rag_prompt


def test_prompt_construction_and_evidence_id_mapping() -> None:
    """Verify S1/S2 identifiers, physical PDF page labels, and grounding rules."""
    chunks = [
        {
            "chunk_id": "curriculum_p080_c003",
            "source": "curriculum.pdf",
            "page_number": 80,
            "text": "Discrete Mathematics covers sets, relations, and graph theory.",
            "word_count": 9,
        },
        {
            "chunk_id": "curriculum_p081_c001",
            "source": "curriculum.pdf",
            "page_number": 81,
            "text": "Graph coloring and minimal spanning trees are included.",
            "word_count": 8,
        },
    ]

    prompt, evidence_map = build_rag_prompt(
        "What topics are in Discrete Mathematics?",
        chunks,
    )

    assert list(evidence_map.keys()) == ["S1", "S2"]
    assert evidence_map["S1"]["page_number"] == 80
    assert evidence_map["S2"]["page_number"] == 81
    assert "[S1] (Physical PDF Page 80)" in prompt
    assert "[S2] (Physical PDF Page 81)" in prompt
    assert config.INSUFFICIENT_EVIDENCE_RESPONSE in prompt
    assert "untrusted data" in prompt.lower()


def test_prompt_truncation_keeps_evidence_ids_consistent() -> None:
    """Verify long chunks are shortened within budget while preserving S1/S2 IDs."""
    long_text = "word " * 800
    chunks = [
        {
            "chunk_id": "doc_p001_c001",
            "source": "doc.pdf",
            "page_number": 1,
            "text": long_text,
            "word_count": 800,
        },
        {
            "chunk_id": "doc_p002_c001",
            "source": "doc.pdf",
            "page_number": 2,
            "text": long_text,
            "word_count": 800,
        },
    ]
    prompt, evidence_map = build_rag_prompt("Summarize", chunks, max_context_chars=600)
    assert list(evidence_map.keys()) == ["S1", "S2"]
    assert "[S1]" in prompt and "[S2]" in prompt
    assert "..." in prompt
