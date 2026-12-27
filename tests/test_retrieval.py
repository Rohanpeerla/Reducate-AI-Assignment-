"""Unit and integration tests for CampusMind AI retrieval engine (src/retrieval.py)."""

from pathlib import Path
import pytest

import config
from src.retrieval import DocumentRetriever, tokenize


SAMPLE_CHUNKS = [
    {
        "chunk_id": "sample_p001_c001",
        "source": "sample.pdf",
        "page_number": 1,
        "text": "PCC-CS301 Data Structures and Algorithms covers trees, graphs, sorting, and hashing in C++.",
        "word_count": 14,
    },
    {
        "chunk_id": "sample_p002_c001",
        "source": "sample.pdf",
        "page_number": 2,
        "text": "BSC-301 Discrete Mathematics covers sets, relations, functions, proof systems, combinatorics, and graph theory.",
        "word_count": 13,
    },
    {
        "chunk_id": "sample_p003_c001",
        "source": "sample.pdf",
        "page_number": 3,
        "text": "PCC-AI401 Machine Learning introduces supervised learning, linear regression, decision trees, and neural networks.",
        "word_count": 13,
    },
    {
        "chunk_id": "sample_p004_c001",
        "source": "sample.pdf",
        "page_number": 4,
        "text": "B.Tech in AI&DS requires 160 credits including 2021 AICTE model curriculum electives and internships.",
        "word_count": 14,
    },
]


def test_tokenization_lowercases_and_preserves_question_words() -> None:
    """Verify lowercase normalization without aggressive stop-word stripping."""
    tokens = tokenize("What is the Role of Data Science?")
    assert tokens == ["what", "is", "the", "role", "of", "data", "science"]


def test_tokenization_preserves_course_codes_and_numbers() -> None:
    """Verify course codes, numbers, and technical symbols are preserved."""
    tokens = tokenize("Course PCC-CS301 uses C++ in B.Tech AI&DS (2021, 160 credits).")
    assert "pcc-cs301" in tokens
    assert "c++" in tokens
    assert "b.tech" in tokens
    assert "ai&ds" in tokens
    assert "2021" in tokens
    assert "160" in tokens


def test_bm25_retrieval_ranks_relevant_chunk_first() -> None:
    """Verify BM25 retrieves the most relevant chunk and attaches required fields."""
    retriever = DocumentRetriever(chunks=SAMPLE_CHUNKS)
    results = retriever.retrieve("Discrete Mathematics combinatorics graph theory", mode="bm25", top_k=3)

    assert len(results) >= 1
    assert results[0]["chunk_id"] == "sample_p002_c001"
    assert results[0]["page_number"] == 2
    assert results[0]["retrieval_method"] == "bm25"
    assert results[0]["rank"] == 1
    assert results[0]["retrieval_score"] > 0.0


def test_tfidf_retrieval_ranks_relevant_chunk_first() -> None:
    """Verify TF-IDF cosine similarity retrieves the expected chunk."""
    retriever = DocumentRetriever(chunks=SAMPLE_CHUNKS)
    results = retriever.retrieve("supervised learning decision trees", mode="tfidf", top_k=3)

    assert len(results) >= 1
    assert results[0]["chunk_id"] == "sample_p003_c001"
    assert results[0]["page_number"] == 3
    assert results[0]["retrieval_method"] == "tfidf"
    assert results[0]["retrieval_score"] > 0.0


def test_hybrid_retrieval_combines_rankings_via_rrf() -> None:
    """Verify hybrid RRF returns valid fused scores and expected top result."""
    retriever = DocumentRetriever(chunks=SAMPLE_CHUNKS, rrf_k=60)
    results = retriever.retrieve("PCC-CS301 sorting hashing C++", mode="hybrid", top_k=3)

    assert len(results) >= 1
    assert results[0]["chunk_id"] == "sample_p001_c001"
    assert results[0]["retrieval_method"] == "hybrid"
    # Max possible RRF score for rank 1 in both BM25 and TF-IDF with k=60 is 2 / 61
    assert results[0]["retrieval_score"] == pytest.approx(2.0 / 61.0, rel=1e-5)


def test_deterministic_rrf_tie_breaking() -> None:
    """Verify identical chunks break RRF ties deterministically by chunk_id."""
    tied_chunks = [
        {
            "chunk_id": "doc_p002_c001",
            "source": "doc.pdf",
            "page_number": 2,
            "text": "machine learning algorithms",
            "word_count": 3,
        },
        {
            "chunk_id": "doc_p001_c001",
            "source": "doc.pdf",
            "page_number": 1,
            "text": "machine learning algorithms",
            "word_count": 3,
        },
    ]
    retriever = DocumentRetriever(chunks=tied_chunks, rrf_k=60)
    results = retriever.retrieve("machine learning", mode="hybrid", top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "doc_p001_c001"
    assert results[1]["chunk_id"] == "doc_p002_c001"


def test_correct_page_metadata_on_real_chunks_json() -> None:
    """Verify integration with data/chunks.json preserves all required metadata fields."""
    retriever = DocumentRetriever(chunks_path=config.CHUNKS_PATH)
    results = retriever.retrieve("Discrete Mathematics", mode="hybrid", top_k=3)

    assert len(results) == 3
    required_keys = {
        "chunk_id",
        "source",
        "page_number",
        "text",
        "word_count",
        "retrieval_score",
        "rank",
        "retrieval_method",
    }
    for expected_rank, res in enumerate(results, start=1):
        assert required_keys.issubset(res.keys())
        assert res["source"] == "curriculum.pdf"
        assert isinstance(res["page_number"], int) and res["page_number"] >= 1
        assert res["rank"] == expected_rank


def test_top_k_limit_is_respected() -> None:
    """Verify top_k caps the number of returned results."""
    retriever = DocumentRetriever(chunks_path=config.CHUNKS_PATH)
    for k in (1, 2, 5):
        results = retriever.retrieve("Artificial Intelligence", mode="bm25", top_k=k)
        assert len(results) == k


@pytest.mark.parametrize("empty_query", ["", "   ", "?!@#"])
@pytest.mark.parametrize("mode", ["bm25", "tfidf", "hybrid"])
def test_empty_queries_return_no_results(empty_query: str, mode: str) -> None:
    """Verify empty or punctuation-only queries return an empty list safely."""
    retriever = DocumentRetriever(chunks=SAMPLE_CHUNKS)
    assert retriever.retrieve(empty_query, mode=mode, top_k=3) == []


@pytest.mark.parametrize("mode", ["bm25", "tfidf", "hybrid"])
def test_unknown_vocabulary_returns_no_results(mode: str) -> None:
    """Verify queries with zero corpus lexical overlap return an empty list."""
    retriever = DocumentRetriever(chunks=SAMPLE_CHUNKS)
    assert retriever.retrieve("xylophone quantum_nebula_999", mode=mode, top_k=3) == []


def test_missing_or_invalid_chunks_file_raises_errors(tmp_path: Path) -> None:
    """Verify missing, malformed JSON, and empty chunk files raise clean errors."""
    with pytest.raises(FileNotFoundError):
        DocumentRetriever(chunks_path=tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        DocumentRetriever(chunks_path=bad_json)

    empty_list = tmp_path / "empty.json"
    empty_list.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        DocumentRetriever(chunks_path=empty_list)


def test_deterministic_results_across_repeated_calls() -> None:
    """Verify repeated calls with the same query and mode return identical results."""
    retriever = DocumentRetriever(chunks_path=config.CHUNKS_PATH)
    query = "What topics are covered in Discrete Mathematics?"
    for mode in ("bm25", "tfidf", "hybrid"):
        first = retriever.retrieve(query, mode=mode, top_k=3)
        second = retriever.retrieve(query, mode=mode, top_k=3)
        assert first == second
