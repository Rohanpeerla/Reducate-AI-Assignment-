"""PDF ingestion and page-aware chunking pipeline for CampusMind AI.

This module reads a local academic PDF using PyMuPDF (`import pymupdf`),
validates it, extracts and cleans text page by page, splits each page into
overlapping word chunks (keeping every chunk strictly within a single page
for accurate page citations), and persists the chunks as JSON.

Run from the project root:
    python -m src.ingestion
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pymupdf

import config


def validate_pdf(
    pdf_path: Path | str,
    min_pages: int = config.MIN_PDF_PAGES,
) -> dict[str, Any]:
    """Validate that a PDF exists, can be opened, and meets the minimum page count.

    Returns a dictionary with basic document metadata (`path`, `filename`,
    `page_count`, `title`). Raises FileNotFoundError or ValueError on failure.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory or special file: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File does not have a .pdf extension: {path.name}")

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise ValueError(f"Unable to open '{path.name}' as a valid PDF: {exc}") from exc

    try:
        page_count = len(doc)
        if page_count < min_pages:
            raise ValueError(
                f"PDF '{path.name}' has {page_count} pages, "
                f"which is fewer than the required minimum of {min_pages} pages."
            )
        title = (doc.metadata or {}).get("title") or path.stem
        return {
            "path": str(path),
            "filename": path.name,
            "page_count": page_count,
            "title": title.strip(),
        }
    finally:
        doc.close()


def clean_text(raw_text: str) -> str:
    """Clean extracted PDF whitespace without removing meaningful academic content.

    - Normalizes line endings and removes null/control characters.
    - Collapses repeated spaces/tabs on each line.
    - Collapses excessive blank lines while preserving paragraph structure.
    """
    if not raw_text:
        return ""

    # Normalize Windows/Mac line endings and replace non-breaking spaces
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")

    # Remove non-printable control characters except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Clean horizontal whitespace on every line and drop empty edge spaces
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    # Collapse consecutive blank lines into a single newline
    non_empty_lines = [line for line in cleaned_lines if line]
    return "\n".join(non_empty_lines).strip()


def extract_pages(pdf_path: Path | str) -> tuple[list[dict[str, Any]], list[int]]:
    """Extract and clean text page by page from a PDF.

    Returns:
        pages: List of dicts with 1-based `page_number`, `text`, and `word_count`
               for every non-empty page.
        empty_pages: List of 1-based page numbers that had no extractable text.
    """
    path = Path(pdf_path)
    pages: list[dict[str, Any]] = []
    empty_pages: list[int] = []

    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc):
            page_number = index + 1  # 1-based page number for citations
            cleaned = clean_text(page.get_text("text"))
            if not cleaned:
                empty_pages.append(page_number)
                continue

            words = cleaned.split()
            pages.append(
                {
                    "page_number": page_number,
                    "text": cleaned,
                    "word_count": len(words),
                }
            )

    return pages, empty_pages


def chunk_page_text(
    text: str,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split a single page's text into overlapping word chunks.

    Chunks never cross page boundaries because this function operates on one
    page at a time.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += step

    return chunks


def create_chunks(
    pages: list[dict[str, Any]],
    source_filename: str,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Convert extracted pages into structured chunk records with metadata."""
    stem = Path(source_filename).stem
    all_chunks: list[dict[str, Any]] = []

    for page in pages:
        page_number = page["page_number"]
        page_chunks = chunk_page_text(
            page["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_idx, chunk_text in enumerate(page_chunks, start=1):
            word_count = len(chunk_text.split())
            all_chunks.append(
                {
                    "chunk_id": f"{stem}_p{page_number:03d}_c{chunk_idx:03d}",
                    "source": source_filename,
                    "page_number": page_number,
                    "text": chunk_text,
                    "word_count": word_count,
                }
            )

    return all_chunks


def save_chunks(
    chunks: list[dict[str, Any]],
    output_path: Path | str = config.CHUNKS_PATH,
) -> Path:
    """Save chunk records to a UTF-8 JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def load_chunks(
    chunks_path: Path | str = config.CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """Load previously saved chunk records from a JSON file."""
    path = Path(chunks_path)
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def run_ingestion(
    pdf_path: Path | str = config.PDF_PATH,
    output_path: Path | str = config.CHUNKS_PATH,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
    min_pages: int = config.MIN_PDF_PAGES,
) -> dict[str, Any]:
    """Run the full local PDF ingestion pipeline and return summary statistics."""
    start_time = time.perf_counter()

    metadata = validate_pdf(pdf_path, min_pages=min_pages)
    pages, empty_pages = extract_pages(pdf_path)
    chunks = create_chunks(
        pages=pages,
        source_filename=metadata["filename"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    saved_path = save_chunks(chunks, output_path=output_path)

    elapsed_seconds = time.perf_counter() - start_time
    total_words = sum(page["word_count"] for page in pages)
    json_size_bytes = saved_path.stat().st_size

    return {
        "title": metadata["title"],
        "filename": metadata["filename"],
        "page_count": metadata["page_count"],
        "pages_with_text": len(pages),
        "empty_pages": empty_pages,
        "total_words": total_words,
        "total_chunks": len(chunks),
        "processing_time_seconds": round(elapsed_seconds, 4),
        "output_path": str(saved_path),
        "json_size_bytes": json_size_bytes,
        "chunks": chunks,
    }


def main() -> None:
    """Command-line entry point for `python -m src.ingestion`."""
    print(f"Starting CampusMind AI ingestion on: {config.PDF_PATH}")
    summary = run_ingestion()

    source_url = "N/A"
    if config.SOURCE_METADATA_PATH.exists():
        source_meta = json.loads(
            config.SOURCE_METADATA_PATH.read_text(encoding="utf-8")
        )
        source_url = source_meta.get("url", "N/A")

    print("\n=== Ingestion Summary ===")
    print(f"Document title          : {summary['title']}")
    print(f"Source URL              : {source_url}")
    print(f"Total pages             : {summary['page_count']}")
    print(f"Pages with text         : {summary['pages_with_text']}")
    print(f"Empty pages             : {summary['empty_pages'] or 'None'}")
    print(f"Total extracted words   : {summary['total_words']}")
    print(f"Total chunks generated  : {summary['total_chunks']}")
    print(f"Processing time         : {summary['processing_time_seconds']:.4f} s")
    print(
        f"JSON index size         : {summary['json_size_bytes']:,} bytes "
        f"({summary['json_size_bytes'] / 1024:.2f} KB)"
    )

    chunks = summary["chunks"]
    sample_indices = [0, len(chunks) // 2, len(chunks) - 1] if chunks else []
    print("\n=== Sample Chunks ===")
    for idx in sample_indices:
        c = chunks[idx]
        preview = c["text"][:220] + ("..." if len(c["text"]) > 220 else "")
        print(
            f"\n[{c['chunk_id']}] Page {c['page_number']} "
            f"({c['word_count']} words): {preview}"
        )


if __name__ == "__main__":
    main()
