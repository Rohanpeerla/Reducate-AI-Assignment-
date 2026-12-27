"""Centralized configuration for CampusMind AI.

Keeping paths, model names, and runtime settings in one file makes the project
easy to maintain and avoids hardcoding values across multiple modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
SRC_DIR: Path = BASE_DIR / "src"
TESTS_DIR: Path = BASE_DIR / "tests"
EVALUATION_DIR: Path = BASE_DIR / "evaluation"
RESEARCH_DIR: Path = BASE_DIR / "research"
DOCS_DIR: Path = BASE_DIR / "docs"

# ---------------------------------------------------------------------------
# Local Ollama LLM Configuration (100% offline / local, no cloud APIs)
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
OLLAMA_MODEL: str = "qwen2.5:1.5b"

# Timeout in seconds for local CPU inference requests.
# CPU-first inference on 8 GB RAM can take a few seconds on cold start.
OLLAMA_TIMEOUT_SECONDS: int = 180
OLLAMA_KEEP_ALIVE: str = "5m"

# Deterministic, CPU-first Ollama generation options
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_SEED: int = 42
DEFAULT_NUM_CTX: int = 2048
DEFAULT_NUM_PREDICT: int = 192
DEFAULT_NUM_THREAD: int = 4
DEFAULT_NUM_GPU: int = 0
DEFAULT_STREAM: bool = False

# Grounded prompt & refusal settings
INSUFFICIENT_EVIDENCE_RESPONSE: str = (
    "The provided document does not contain sufficient information to answer this question."
)
MAX_PROMPT_CONTEXT_CHARS: int = 3600  # Conservative budget for num_ctx=2048

# Performance monitoring settings
LOW_AVAILABLE_RAM_MB: float = 1024.0
MEMORY_SAMPLE_INTERVAL_SECONDS: float = 0.25

# ---------------------------------------------------------------------------
# Ingestion, Chunking & Retrieval Defaults
# ---------------------------------------------------------------------------
PDF_PATH: Path = DATA_DIR / "curriculum.pdf"
CHUNKS_PATH: Path = DATA_DIR / "chunks.json"
SOURCE_METADATA_PATH: Path = DATA_DIR / "source.json"

MIN_PDF_PAGES: int = 40
DEFAULT_CHUNK_SIZE: int = 200      # words per chunk
DEFAULT_CHUNK_OVERLAP: int = 40    # overlapping words between consecutive chunks

# Retrieval settings (classical, lightweight, CPU-first)
DEFAULT_TOP_K: int = 3
DEFAULT_RETRIEVAL_MODE: str = "bm25"  # Supported: "bm25", "tfidf", "hybrid"
RRF_K: int = 60                       # Reciprocal Rank Fusion smoothing constant

# TF-IDF vectorizer settings (sparse matrix for low RAM usage)
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_SUBLINEAR_TF: bool = True
TFIDF_MIN_DF: int = 1
TFIDF_MAX_DF: float = 0.95
