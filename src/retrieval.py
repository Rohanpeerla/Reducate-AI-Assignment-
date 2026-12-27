"""Lightweight, fully local document retrieval engine for CampusMind AI.

Supports three classical, CPU-first retrieval modes with zero neural embeddings
or external services:
  - ``bm25``   : Exact-term probabilistic ranking via ``rank_bm25.BM25Okapi``.
  - ``tfidf``  : Sparse unigram + bigram TF-IDF cosine similarity via scikit-learn.
  - ``hybrid`` : Reciprocal Rank Fusion (RRF) combining BM25 and TF-IDF rankings
                 without directly adding raw uncalibrated scores.

Run from the project root:
    python -m src.retrieval --query "What topics are covered in Discrete Mathematics?" --mode bm25 --top-k 3
    python -m src.retrieval --query "What topics are covered in Discrete Mathematics?" --mode hybrid --top-k 3
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import config

SUPPORTED_MODES: tuple[str, ...] = ("bm25", "tfidf", "hybrid")

# Common CS / AI&DS curriculum acronyms expanded at query time (originals are kept)
QUERY_ACRONYM_EXPANSIONS: dict[str, str] = {
    "nlp": "natural language processing",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "os": "operating systems",
    "cn": "computer networks",
    "dsa": "data structure algorithms",
    "dbms": "database management systems",
    "cv": "computer vision",
    "ir": "information retrieval",
    "uhv": "universal human values",
    "sip": "student induction program",
    "nn": "neural networks",
    "cnn": "convolutional neural networks",
    "rnn": "recurrent neural networks",
    "gnn": "graph neural networks",
    "ai&ds": "artificial intelligence data science",
    "aids": "artificial intelligence data science",
}


def expand_query_acronyms(query: str) -> str:
    """Append full-form expansions for known academic acronyms in ``query``."""
    tokens = tokenize(query)
    if not tokens:
        return query
    extras: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        expansion = QUERY_ACRONYM_EXPANSIONS.get(tok)
        if expansion and expansion not in seen:
            seen.add(expansion)
            extras.append(expansion)
    if not extras:
        return query
    return f"{query} {' '.join(extras)}"

# Regex tokenizer that lowercases text while preserving:
# - alphanumeric words and numbers (e.g., "2021", "160", "python")
# - hyphenated course codes (e.g., "pcc-cs301", "esc-101")
# - technical tokens with +, #, &, or internal dots (e.g., "c++", "ai&ds", "b.tech")
_TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[+\-#&\.][a-z0-9]+)*[+#]*"
)


def tokenize(text: str) -> list[str]:
    """Normalize and tokenize text consistently for both chunks and queries.

    - Converts to lowercase.
    - Preserves technical terms, course codes (e.g., PCC-CS301), and numbers.
    - Avoids aggressive stop-word removal so question intent is not destroyed.
    - Safely returns an empty list for empty or whitespace-only input.
    """
    if not text or not text.strip():
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def _validate_chunks(chunks: Any) -> list[dict[str, Any]]:
    """Validate that loaded chunks form a non-empty list of well-formed dicts."""
    if not isinstance(chunks, list) or len(chunks) == 0:
        raise ValueError("Chunks data must be a non-empty JSON list.")

    required_fields = {"chunk_id", "source", "page_number", "text", "word_count"}
    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at index {idx} is not a JSON object.")
        missing = required_fields - set(chunk.keys())
        if missing:
            raise ValueError(
                f"Chunk at index {idx} is missing required fields: {sorted(missing)}"
            )
    return chunks


class DocumentRetriever:
    """In-memory BM25, TF-IDF, and RRF Hybrid retriever over chunked PDFs.

    Indices are built once at initialization time so repeated queries stay fast
    and lightweight on CPU-only hardware.
    """

    def __init__(
        self,
        chunks_path: Path | str | None = config.CHUNKS_PATH,
        chunks: list[dict[str, Any]] | None = None,
        rrf_k: int = config.RRF_K,
        tfidf_ngram_range: tuple[int, int] = config.TFIDF_NGRAM_RANGE,
        tfidf_sublinear_tf: bool = config.TFIDF_SUBLINEAR_TF,
        tfidf_min_df: int = config.TFIDF_MIN_DF,
        tfidf_max_df: float = config.TFIDF_MAX_DF,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")

        start_time = time.perf_counter()

        if chunks is not None:
            self.chunks = _validate_chunks(chunks)
            self.chunks_path: Path | None = None
        else:
            if chunks_path is None:
                raise ValueError("Either chunks_path or chunks must be provided.")
            path = Path(chunks_path)
            if not path.exists():
                raise FileNotFoundError(f"Chunks file not found: {path}")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in chunks file '{path}': {exc}") from exc
            self.chunks = _validate_chunks(raw)
            self.chunks_path = path

        self.rrf_k = rrf_k

        # Pre-tokenize all chunks once for BM25
        self._tokenized_corpus: list[list[str]] = [
            tokenize(chunk["text"]) for chunk in self.chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        # Build sparse TF-IDF matrix once using the exact same tokenizer
        # Note: max_df is safely clamped to 1.0 for tiny test corpora (<= 2 chunks)
        effective_max_df = 1.0 if len(self.chunks) <= 2 else tfidf_max_df
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,  # tokenize() already lowercases
            ngram_range=tfidf_ngram_range,
            sublinear_tf=tfidf_sublinear_tf,
            min_df=tfidf_min_df,
            max_df=effective_max_df,
        )
        raw_texts = [chunk["text"] for chunk in self.chunks]
        self._tfidf_matrix = self._vectorizer.fit_transform(raw_texts)

        self.init_time_seconds: float = time.perf_counter() - start_time

    def _format_results(
        self,
        scored_indices: list[tuple[int, float]],
        method: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Attach chunk metadata, rank, score, and retrieval_method."""
        results: list[dict[str, Any]] = []
        for rank, (chunk_idx, score) in enumerate(scored_indices[:top_k], start=1):
            chunk = self.chunks[chunk_idx]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "page_number": chunk["page_number"],
                    "text": chunk["text"],
                    "word_count": chunk["word_count"],
                    "retrieval_score": round(float(score), 6),
                    "rank": rank,
                    "retrieval_method": method,
                }
            )
        return results

    def _bm25_ranked(self, query_tokens: list[str]) -> list[tuple[int, float]]:
        """Return all chunk indices with positive BM25 score, deterministically sorted."""
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        positive = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if float(score) > 0.0
        ]
        # Deterministic tie-breaking: higher score first, then lexicographical chunk_id
        positive.sort(key=lambda item: (-item[1], self.chunks[item[0]]["chunk_id"]))
        return positive

    def _tfidf_ranked(self, query: str) -> list[tuple[int, float]]:
        """Return all chunk indices with positive TF-IDF cosine similarity."""
        if not query.strip():
            return []

        query_vec = self._vectorizer.transform([query])
        if query_vec.nnz == 0:
            # Query contains only unknown vocabulary not present in the corpus
            return []

        # linear_kernel equals cosine similarity because TfidfVectorizer L2-normalizes rows
        similarities = linear_kernel(query_vec, self._tfidf_matrix).ravel()
        positive = [
            (idx, float(score))
            for idx, score in enumerate(similarities)
            if float(score) > 0.0
        ]
        positive.sort(key=lambda item: (-item[1], self.chunks[item[0]]["chunk_id"]))
        return positive

    def _hybrid_rrf_ranked(
        self,
        query: str,
        query_tokens: list[str],
    ) -> list[tuple[int, float]]:
        """Combine BM25 and TF-IDF rankings using Reciprocal Rank Fusion (RRF).

        Only candidates with positive lexical evidence in at least one ranker
        enter fusion. Raw BM25 and cosine similarity scores are never added.
        """
        bm25_list = self._bm25_ranked(query_tokens)
        tfidf_list = self._tfidf_ranked(query)

        if not bm25_list and not tfidf_list:
            return []

        rrf_scores: dict[int, float] = {}
        for rank, (chunk_idx, _) in enumerate(bm25_list, start=1):
            rrf_scores[chunk_idx] = rrf_scores.get(chunk_idx, 0.0) + 1.0 / (
                self.rrf_k + rank
            )
        for rank, (chunk_idx, _) in enumerate(tfidf_list, start=1):
            rrf_scores[chunk_idx] = rrf_scores.get(chunk_idx, 0.0) + 1.0 / (
                self.rrf_k + rank
            )

        fused = list(rrf_scores.items())
        # Deterministic tie-breaking: higher RRF score first, then chunk_id
        fused.sort(key=lambda item: (-item[1], self.chunks[item[0]]["chunk_id"]))
        return fused

    def retrieve(
        self,
        query: str,
        mode: str = config.DEFAULT_RETRIEVAL_MODE,
        top_k: int = config.DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-k most relevant chunks for a query.

        Returns an empty list if the query is empty or has no positive lexical
        evidence in the corpus. Note that retrieval scores are ranking signals,
        not calibrated probabilities or proof that the document contains an answer.
        """
        if mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported retrieval mode '{mode}'. Choose from: {SUPPORTED_MODES}"
            )
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        expanded_query = expand_query_acronyms(query)
        query_tokens = tokenize(expanded_query)
        if not query_tokens:
            return []

        if mode == "bm25":
            ranked = self._bm25_ranked(query_tokens)
        elif mode == "tfidf":
            ranked = self._tfidf_ranked(expanded_query)
        else:
            ranked = self._hybrid_rrf_ranked(expanded_query, query_tokens)

        return self._format_results(ranked, method=mode, top_k=top_k)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `python -m src.retrieval`."""
    parser = argparse.ArgumentParser(
        description="CampusMind AI local document retrieval CLI."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User question or search query.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=SUPPORTED_MODES,
        default=config.DEFAULT_RETRIEVAL_MODE,
        help=f"Retrieval mode (default: {config.DEFAULT_RETRIEVAL_MODE}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        help=f"Number of chunks to return (default: {config.DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=config.CHUNKS_PATH,
        help=f"Path to chunks JSON file (default: {config.CHUNKS_PATH}).",
    )
    return parser


def main() -> None:
    """Command-line entry point for `python -m src.retrieval`."""
    args = build_arg_parser().parse_args()
    retriever = DocumentRetriever(chunks_path=args.chunks_path)

    start_time = time.perf_counter()
    results = retriever.retrieve(query=args.query, mode=args.mode, top_k=args.top_k)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    print(f"Query            : {args.query}")
    print(f"Mode             : {args.mode}")
    print(f"Index init time  : {retriever.init_time_seconds * 1000.0:.2f} ms")
    print(f"Retrieval time   : {elapsed_ms:.2f} ms")
    print(f"Results returned : {len(results)}")

    if not results:
        print("\nNo matching lexical evidence found in the indexed document.")
        return

    for res in results:
        snippet = res["text"][:200] + ("..." if len(res["text"]) > 200 else "")
        print(
            f"\n#{res['rank']} [{res['chunk_id']}] Page {res['page_number']} "
            f"| score={res['retrieval_score']} | words={res['word_count']}"
        )
        print(f"    {snippet}")


if __name__ == "__main__":
    main()
