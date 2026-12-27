"""CampusMind AI — Lightweight, 100% Local Academic RAG Streamlit Interface.

Run locally from the project root:
    python -m streamlit run app.py --server.address 127.0.0.1

Architecture:
- Reuses ``CampusMindAssistant`` (BM25 / TF-IDF / RRF Hybrid retrieval + local
  Ollama ``qwen2.5:1.5b`` structured JSON generation + ``psutil`` metrics).
- Caches the assistant and retrieval index once via ``@st.cache_resource`` so
  changing retrieval mode or top_k never rebuilds the index.
- Keeps chat history strictly in ``st.session_state`` (no persistent storage).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests
import streamlit as st

import config
from src.metrics import get_memory_snapshot
from src.rag import CampusMindAssistant
from src.retrieval import SUPPORTED_MODES

# Optional demo questions (explicitly NOT the final 25-question evaluation set)
DEMO_QUESTIONS: list[str] = [
    "What topics are covered in Discrete Mathematics?",
    "What are the course objectives and key topics for Machine Learning?",
    "What is the hostel fee structure and mess menu at IIT Bombay?",
]

MODEL_PARAMETER_LABEL = "1.5B (Q4_K_M)"


# ---------------------------------------------------------------------------
# Pure helper functions (modular and unit-testable without running Streamlit)
# ---------------------------------------------------------------------------
def load_source_metadata(
    path: Path = config.SOURCE_METADATA_PATH,
) -> dict[str, Any]:
    """Load document provenance metadata from data/source.json safely."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def check_ollama_status(
    base_url: str = config.OLLAMA_BASE_URL,
    model: str = config.OLLAMA_MODEL,
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    """Verify live local Ollama reachability and model availability.

    Never reports connected/healthy unless /api/tags actually succeeds.
    """
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_seconds)
        if resp.status_code != 200:
            return {
                "connected": False,
                "model_available": False,
                "message": f"Ollama returned HTTP {resp.status_code} at {base_url}.",
            }
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        has_model = any(
            name == model or name.startswith(f"{model}:") for name in models
        )
        if not has_model:
            return {
                "connected": True,
                "model_available": False,
                "message": (
                    f"Ollama is running at {base_url}, but model '{model}' is not installed. "
                    f"Run: ollama pull {model}"
                ),
            }
        return {
            "connected": True,
            "model_available": True,
            "message": f"Local Ollama Connected ({model} @ {base_url})",
        }
    except requests.ConnectionError:
        return {
            "connected": False,
            "model_available": False,
            "message": f"Ollama Offline — could not reach {base_url}. Start Ollama locally.",
        }
    except Exception as exc:
        return {
            "connected": False,
            "model_available": False,
            "message": f"Ollama status check failed: {exc}",
        }


def format_metric(value: Any, suffix: str = "", decimals: int = 2) -> str:
    """Format a numeric metric cleanly, returning 'N/A' when unavailable."""
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}{suffix}"
    return str(value)


def get_status_presentation(result: dict[str, Any]) -> dict[str, str]:
    """Map a structured RAG result status to a clear UI badge, level, and note."""
    status = result.get("status", "unknown")
    if status == "answered":
        return {
            "level": "success",
            "label": "Grounded Answer (Valid Citation IDs)",
            "detail": (
                "Citation IDs map to retrieved physical PDF pages. "
                "Note: valid citation IDs do not guarantee 100% factual accuracy—inspect "
                "the supporting passages below."
            ),
        }
    if status == "insufficient_evidence":
        return {
            "level": "info",
            "label": "Insufficient Evidence Refusal",
            "detail": "The retrieved passages did not contain enough information to answer this question.",
        }
    if status == "truncated_answer":
        return {
            "level": "warning",
            "label": "Truncated Generation (Unverified)",
            "detail": (
                "The model reached the configured token limit before finishing. "
                "This output is NOT verified."
            ),
        }
    if status == "citation_validation_failed":
        err_msg = (result.get("error") or {}).get("message", "Citation validation failed.")
        return {
            "level": "warning",
            "label": "Citation Validation Failed (Unverified)",
            "detail": f"{err_msg} Do not treat this answer as verified.",
        }
    if status == "technical_error":
        err = result.get("error") or {}
        return {
            "level": "error",
            "label": f"Technical Error ({err.get('type', 'error')})",
            "detail": (
                f"{err.get('message', 'An unexpected error occurred.')} "
                "Recovery: verify Ollama is running locally (http://127.0.0.1:11434) "
                f"and that '{config.OLLAMA_MODEL}' is available."
            ),
        }
    return {
        "level": "warning",
        "label": f"Status: {status}",
        "detail": "",
    }


def split_cited_and_other_passages(
    result: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate cited supporting passages from other retrieved (uncited) passages."""
    retrieved = result.get("retrieved_chunks") or []
    cited = result.get("cited_sources") or []

    score_by_chunk_id = {
        c.get("chunk_id"): c.get("retrieval_score") for c in retrieved
    }
    cited_chunk_ids = {c.get("chunk_id") for c in cited}

    enriched_cited: list[dict[str, Any]] = []
    for src in cited:
        enriched = dict(src)
        enriched["retrieval_score"] = score_by_chunk_id.get(src.get("chunk_id"))
        enriched_cited.append(enriched)

    other_retrieved = [
        c for c in retrieved if c.get("chunk_id") not in cited_chunk_ids
    ]
    return enriched_cited, other_retrieved


def format_response_json(result: dict[str, Any]) -> str:
    """Serialize a structured response, citations, and metrics to indented JSON."""
    return json.dumps(result, indent=2, ensure_ascii=False)


def format_response_markdown(result: dict[str, Any]) -> str:
    """Format a structured response, citations, and metrics as clean Markdown."""
    lines = [
        "# CampusMind AI — Exported Response",
        "",
        f"**Question:** {result.get('question', '')}",
        f"**Status:** `{result.get('status', '')}`",
        f"**Retrieval Mode:** `{result.get('retrieval_mode', '')}`",
        f"**Citation Validation:** `{result.get('citation_validation_status', '')}`",
        "",
        "## Answer",
        result.get("answer") or "_No answer generated._",
        "",
    ]

    cited = result.get("cited_sources") or []
    if cited:
        lines.append("## Cited Supporting Evidence")
        for src in cited:
            lines.append(
                f"- **[{src['evidence_id']}] Physical PDF Page {src['page_number']}** "
                f"(`{src['chunk_id']}`, `{src['source']}`): {src['text']}"
            )
        lines.append("")

    mem = result.get("memory_stats") or {}
    ollama_stats = result.get("ollama_stats") or {}
    ps_models = mem.get("ollama_ps_loaded_models") or []
    ps_alloc = (
        format_metric(ps_models[0].get("reported_size_mb"), " MB")
        if ps_models
        else "N/A"
    )

    lines.extend(
        [
            "## Performance & Memory Metrics",
            f"- **Total Response Time:** {format_metric(result.get('total_response_time_seconds'), ' s')}",
            f"- **Retrieval Time:** {format_metric(result.get('retrieval_time_ms'), ' ms')}",
            f"- **Generation Time:** {format_metric(result.get('generation_time_seconds'), ' s')}",
            f"- **Tokens / sec:** {format_metric(ollama_stats.get('generated_tokens_per_second'), ' tok/s')}",
            f"- **Python Process RSS:** {format_metric(mem.get('python_process_rss_mb'), ' MB')}",
            f"- **Ollama + Runner RSS:** {format_metric(mem.get('ollama_process_rss_mb'), ' MB')}",
            f"- **Model-Reported Allocation (/api/ps):** {ps_alloc}",
            f"- **Available System RAM:** {format_metric(mem.get('system_available_ram_gb'), ' GB')} / "
            f"{format_metric(mem.get('system_total_ram_gb'), ' GB')}",
            f"- **Approx. Peak Python RSS:** {format_metric(mem.get('peak_python_rss_mb_approx'), ' MB')}",
            f"- **Approx. Peak Ollama+Runner RSS:** {format_metric(mem.get('peak_ollama_rss_mb_approx'), ' MB')}",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cached Backend Initialization (built once; never rebuilt on mode change)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading local document index...")
def get_assistant() -> CampusMindAssistant:
    """Initialize CampusMindAssistant once per Streamlit server process."""
    return CampusMindAssistant()


# ---------------------------------------------------------------------------
# UI Rendering Helpers
# ---------------------------------------------------------------------------
def _render_performance_dashboard(result: dict[str, Any]) -> None:
    """Render per-answer timing and clearly separated memory metrics."""
    mem = result.get("memory_stats") or {}
    ollama_stats = result.get("ollama_stats") or {}
    ps_models = mem.get("ollama_ps_loaded_models") or []
    ps_alloc = (
        format_metric(ps_models[0].get("reported_size_mb"), " MB")
        if ps_models
        else "N/A"
    )

    with st.expander("Performance & Memory Dashboard", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Time", format_metric(result.get("total_response_time_seconds"), " s"))
        c2.metric("Retrieval Time", format_metric(result.get("retrieval_time_ms"), " ms"))
        c3.metric("Generation Time", format_metric(result.get("generation_time_seconds"), " s"))
        c4.metric(
            "Tokens / sec",
            format_metric(ollama_stats.get("generated_tokens_per_second"), " tok/s"),
        )

        st.markdown("**Memory Breakdown** *(separate measurements — not summed together)*")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Python RSS", format_metric(mem.get("python_process_rss_mb"), " MB"))
        m2.metric("Ollama+Runner RSS", format_metric(mem.get("ollama_process_rss_mb"), " MB"))
        m3.metric("Model Alloc (/api/ps)", ps_alloc)
        m4.metric(
            "Avail System RAM",
            f"{format_metric(mem.get('system_available_ram_gb'), ' GB')} / "
            f"{format_metric(mem.get('system_total_ram_gb'), ' GB')}",
        )

        p1, p2 = st.columns(2)
        p1.caption(
            f"Approx. Peak Python RSS: {format_metric(mem.get('peak_python_rss_mb_approx'), ' MB')}"
        )
        p2.caption(
            f"Approx. Peak Ollama+Runner RSS: {format_metric(mem.get('peak_ollama_rss_mb_approx'), ' MB')}"
        )

        if mem.get("low_ram_warning"):
            st.warning(mem.get("low_ram_warning_message"))


def _render_evidence_sections(result: dict[str, Any]) -> None:
    """Render expandable cited evidence and other retrieved passages separately."""
    cited, other = split_cited_and_other_passages(result)

    if cited:
        page_badges = ", ".join(
            f"[{s['evidence_id']}] Physical PDF Page {s['page_number']}" for s in cited
        )
        st.markdown(f"**Cited Physical PDF Pages:** `{page_badges}`")

        with st.expander(f"Cited Supporting Evidence ({len(cited)})", expanded=False):
            st.caption(
                "Retrieval scores are lexical ranking signals, NOT calibrated probabilities."
            )
            for src in cited:
                st.markdown(
                    f"**[{src['evidence_id']}] Physical PDF Page {src['page_number']}** | "
                    f"Chunk: `{src['chunk_id']}` | Source: `{src['source']}` | "
                    f"Retrieval Score: `{format_metric(src.get('retrieval_score'), decimals=4)}`"
                )
                st.info(src["text"])

    if other:
        with st.expander(
            f"Other Retrieved Passages — Not Cited ({len(other)})", expanded=False
        ):
            st.caption(
                "Retrieved by the search index but not selected as supporting citations by the model. "
                "Retrieval scores are ranking signals, NOT probabilities."
            )
            for ch in other:
                st.markdown(
                    f"**Rank #{ch.get('rank')} — Physical PDF Page {ch['page_number']}** | "
                    f"Chunk: `{ch['chunk_id']}` | Source: `{ch['source']}` | "
                    f"Retrieval Score: `{format_metric(ch.get('retrieval_score'), decimals=4)}`"
                )
                st.code(ch["text"], language=None)


def _render_assistant_message(result: dict[str, Any], msg_index: int) -> None:
    """Render a complete assistant turn: status, answer, evidence, metrics, exports."""
    pres = get_status_presentation(result)
    level = pres["level"]
    if level == "success":
        st.success(f"**{pres['label']}** — {pres['detail']}")
    elif level == "info":
        st.info(f"**{pres['label']}** — {pres['detail']}")
    elif level == "warning":
        st.warning(f"**{pres['label']}** — {pres['detail']}")
    else:
        st.error(f"**{pres['label']}** — {pres['detail']}")

    if result.get("status") != "technical_error":
        st.markdown(result.get("answer") or "_No answer generated._")

    _render_evidence_sections(result)
    _render_performance_dashboard(result)

    col_json, col_md = st.columns(2)
    with col_json:
        st.download_button(
            label="Download JSON",
            data=format_response_json(result),
            file_name=f"campusmind_response_{msg_index + 1}.json",
            mime="application/json",
            key=f"dl_json_{msg_index}",
        )
    with col_md:
        st.download_button(
            label="Download Markdown",
            data=format_response_markdown(result),
            file_name=f"campusmind_response_{msg_index + 1}.md",
            mime="text/markdown",
            key=f"dl_md_{msg_index}",
        )


# ---------------------------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="CampusMind AI",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Subtle native-compatible dark styling accents
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; }
        div[data-testid="stMetric"] {
            background-color: #111A2E;
            border: 1px solid #1E2D4A;
            border-radius: 8px;
            padding: 0.6rem 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Session state initialization (in-memory only; no persistent chat storage)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    # Live connectivity check & backend initialization
    ollama_status = check_ollama_status()
    source_meta = load_source_metadata()

    assistant: CampusMindAssistant | None = None
    backend_error: str | None = None
    try:
        assistant = get_assistant()
    except Exception as exc:
        backend_error = str(exc)

    # --- Header ---
    header_left, header_right = st.columns([3, 2])
    with header_left:
        st.title("CampusMind AI")
        st.caption("Your campus knowledge. Your device.")
    with header_right:
        if ollama_status["connected"] and ollama_status["model_available"]:
            st.success(f"● {ollama_status['message']}")
        elif ollama_status["connected"]:
            st.warning(f"▲ {ollama_status['message']}")
        else:
            st.error(f"✕ {ollama_status['message']}")

    # --- Sidebar ---
    with st.sidebar:
        st.header("System & Document")
        st.markdown(f"**Model:** `{config.OLLAMA_MODEL}` ({MODEL_PARAMETER_LABEL})")

        doc_title = source_meta.get("title") or "Metadata unavailable (data/source.json missing)"
        doc_publisher = source_meta.get("publisher") or "N/A"
        doc_pages = source_meta.get("page_count", "N/A")
        doc_url = source_meta.get("url")
        chunk_count = len(assistant.retriever.chunks) if assistant is not None else "N/A"

        st.markdown(f"**Document:** {doc_title}")
        st.markdown(f"**Publisher:** {doc_publisher}")
        st.markdown(f"**Physical PDF Pages:** `{doc_pages}` | **Indexed Chunks:** `{chunk_count}`")
        if doc_url:
            st.markdown(f"**Public Source:** [Official PDF]({doc_url})")

        st.divider()
        st.subheader("Retrieval Settings")
        retrieval_mode = st.selectbox(
            "Retrieval Mode",
            options=list(SUPPORTED_MODES),
            index=0,  # BM25 default
            format_func=lambda m: {"bm25": "BM25 (Baseline)", "tfidf": "TF-IDF (Sparse)", "hybrid": "Hybrid (RRF)"}[m],
            help="Switching retrieval mode reuses the already-loaded index without rebuilding.",
        )
        top_k = st.slider(
            "Top-K Passages",
            min_value=1,
            max_value=5,
            value=config.DEFAULT_TOP_K,
            help="Number of document chunks retrieved per question (default: 3).",
        )

        st.divider()
        st.subheader("Current System Memory")
        live_mem = get_memory_snapshot(include_ollama_ps=True)
        st.caption(
            f"Python RSS: `{format_metric(live_mem.get('python_process_rss_mb'), ' MB')}`\n\n"
            f"Ollama+Runner RSS: `{format_metric(live_mem.get('ollama_process_rss_mb'), ' MB')}`\n\n"
            f"Avail System RAM: `{format_metric(live_mem.get('system_available_ram_gb'), ' GB')} / "
            f"{format_metric(live_mem.get('system_total_ram_gb'), ' GB')}` "
            f"({format_metric(live_mem.get('system_memory_percent'), '%', decimals=1)} used)"
        )
        if live_mem.get("low_ram_warning"):
            st.warning(live_mem.get("low_ram_warning_message"))

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

        st.divider()
        st.caption(
            "**Privacy & Limitations:** 100% local processing—no cloud APIs or external AI calls. "
            "Chat history is kept in session memory only and is not saved to disk. "
            "Each question is answered independently (no conversational memory). "
            "Valid citation IDs map to physical PDF pages but do not guarantee factual accuracy."
        )

    # --- Backend error guard ---
    if backend_error is not None or assistant is None:
        st.error(
            f"Unable to initialize CampusMind AI backend: {backend_error}\n\n"
            "Ensure `data/curriculum.pdf` and `data/chunks.json` exist (run `python -m src.ingestion`)."
        )
        return

    # --- Demo Questions (explicitly not final evaluation questions) ---
    with st.expander("Optional Demo Questions (for UI demonstration — NOT final evaluation questions)", expanded=len(st.session_state.messages) == 0):
        demo_cols = st.columns(len(DEMO_QUESTIONS))
        for idx, dq in enumerate(DEMO_QUESTIONS):
            if demo_cols[idx].button(dq, key=f"demo_q_{idx}", use_container_width=True):
                if st.session_state.pending_question != dq:
                    st.session_state.pending_question = dq
                    st.rerun()

    st.caption(
        "Note: Each question is answered independently against the indexed document "
        "(displayed chat history is for reading convenience, not conversational memory)."
    )

    # --- Render Existing Chat History ---
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_message(msg["result"], msg_index=idx)

    # --- Chat Input ---
    user_input = st.chat_input("Ask a question about the AICTE AI & Data Science curriculum...")
    if user_input and user_input.strip():
        cleaned = user_input.strip()
        if st.session_state.pending_question != cleaned:
            st.session_state.pending_question = cleaned
            st.rerun()

    # --- Execute Pending Question Exactly Once ---
    if st.session_state.pending_question:
        question_to_run = st.session_state.pending_question
        st.session_state.pending_question = None

        st.session_state.messages.append({"role": "user", "content": question_to_run})
        with st.chat_message("user"):
            st.markdown(question_to_run)

        with st.chat_message("assistant"):
            with st.spinner(
                f"Retrieving ({retrieval_mode.upper()}) and generating locally with "
                f"{config.OLLAMA_MODEL} on CPU... This may take 15–45 seconds."
            ):
                result = assistant.answer_question(
                    question=question_to_run,
                    mode=retrieval_mode,
                    top_k=top_k,
                )
            msg_idx = len(st.session_state.messages)
            _render_assistant_message(result, msg_index=msg_idx)

        st.session_state.messages.append({"role": "assistant", "result": result})


if __name__ == "__main__":
    main()
