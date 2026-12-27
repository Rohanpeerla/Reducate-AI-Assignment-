"""Unit and integration tests for CampusMind AI PDF ingestion (src/ingestion.py)."""

from pathlib import Path
import pytest

import config
from src.ingestion import (
    chunk_page_text,
    clean_text,
    create_chunks,
    extract_pages,
    load_chunks,
    save_chunks,
    validate_pdf,
)


def test_pdf_validation_succeeds_on_curriculum() -> None:
    """Verify the downloaded curriculum.pdf passes validation."""
    meta = validate_pdf(config.PDF_PATH)
    assert meta["filename"] == "curriculum.pdf"
    assert meta["page_count"] >= config.MIN_PDF_PAGES
    assert len(meta["title"]) > 0


def test_minimum_page_count_enforced() -> None:
    """Verify validate_pdf raises ValueError when a PDF has fewer than min_pages."""
    meta = validate_pdf(config.PDF_PATH)
    with pytest.raises(ValueError, match="fewer than the required minimum"):
        validate_pdf(config.PDF_PATH, min_pages=meta["page_count"] + 1)


def test_text_extraction_from_curriculum() -> None:
    """Verify text is extracted page by page with 1-based page numbers."""
    pages, empty_pages = extract_pages(config.PDF_PATH)
    assert len(pages) > 0
    assert pages[0]["page_number"] == 1
    assert pages[0]["word_count"] > 0
    assert isinstance(empty_pages, list)


def test_clean_text_preserves_meaningful_content() -> None:
    """Verify whitespace cleaning collapses excess spaces without dropping words."""
    raw = "Unit 1:\t  Machine   Learning \r\n\r\n  Linear\u00a0Regression  "
    cleaned = clean_text(raw)
    assert cleaned == "Unit 1: Machine Learning\nLinear Regression"


def test_chunk_size_respects_limit() -> None:
    """Verify no chunk exceeds the configured word limit."""
    sample_text = " ".join(f"word{i}" for i in range(450))
    chunks = chunk_page_text(sample_text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk.split()) <= 200
    assert len(chunks[0].split()) == 200
    assert len(chunks[1].split()) == 200
    assert len(chunks[2].split()) == 130  # 450 - 320 = 130


def test_chunk_overlap_is_exact() -> None:
    """Verify consecutive chunks overlap by exactly 40 words."""
    sample_text = " ".join(f"w{i}" for i in range(420))
    chunks = chunk_page_text(sample_text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 2

    words_0 = chunks[0].split()
    words_1 = chunks[1].split()
    assert words_0[-40:] == words_1[:40]


def test_page_metadata_and_single_page_boundary() -> None:
    """Verify chunks preserve 1-based page numbers, unique IDs, and page boundaries."""
    pages = [
        {"page_number": 1, "text": " ".join(f"p1w{i}" for i in range(250)), "word_count": 250},
        {"page_number": 3, "text": " ".join(f"p3w{i}" for i in range(50)), "word_count": 50},
    ]
    chunks = create_chunks(pages, source_filename="curriculum.pdf", chunk_size=200, chunk_overlap=40)

    # Page 1 yields 2 chunks, page 3 yields 1 chunk
    assert len(chunks) == 3
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "chunk_id values must be unique"

    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 1
    assert chunks[2]["page_number"] == 3

    for c in chunks:
        assert c["source"] == "curriculum.pdf"
        assert c["word_count"] == len(c["text"].split())

    # Ensure page 1 text never leaks into page 3 chunk
    assert "p1w" not in chunks[2]["text"]


def test_json_serialization_round_trip(tmp_path: Path) -> None:
    """Verify saving and loading chunks preserves all fields accurately."""
    sample_chunks = [
        {
            "chunk_id": "curriculum_p001_c001",
            "source": "curriculum.pdf",
            "page_number": 1,
            "text": "Sample academic curriculum text.",
            "word_count": 4,
        }
    ]
    out_file = tmp_path / "chunks.json"
    save_chunks(sample_chunks, output_path=out_file)
    loaded = load_chunks(out_file)
    assert loaded == sample_chunks


def test_missing_or_invalid_pdf_handling(tmp_path: Path) -> None:
    """Verify missing files, non-PDF files, and corrupted PDFs raise clean errors."""
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError):
        validate_pdf(missing)

    wrong_ext = tmp_path / "notes.txt"
    wrong_ext.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="extension"):
        validate_pdf(wrong_ext)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"this is definitely not valid pdf content")
    with pytest.raises(ValueError, match="valid PDF"):
        validate_pdf(corrupt_pdf)
