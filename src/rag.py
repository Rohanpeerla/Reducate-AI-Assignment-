"""End-to-end local RAG question-answering pipeline and CLI for CampusMind AI.

Combines:
- ``DocumentRetriever`` (BM25, TF-IDF, or RRF Hybrid; initialized once)
- ``build_rag_prompt`` (grounded prompt with S1/S2/S3 evidence identifiers)
- ``OllamaClient`` (local CPU-first structured JSON generation with qwen2.5:1.5b)
- ``PeakMemorySampler`` & ``get_memory_snapshot`` (psutil + Ollama /api/ps)

Run a single question:
    python -m src.rag --question "What topics are covered in Discrete Mathematics?" --mode bm25

Run interactive mode (reuses the retrieval index across questions):
    python -m src.rag --interactive --mode bm25
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import config
from src.llm import OllamaClient, OllamaClientError, RAG_RESPONSE_SCHEMA
from src.metrics import PeakMemorySampler, get_memory_snapshot
from src.prompts import build_rag_prompt
from src.retrieval import DocumentRetriever, SUPPORTED_MODES

_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")
_MODULE_UNIT_Q_PATTERN = re.compile(
    r"\b(?P<kind>module|unit)\s+(?P<num>\d+|[ivx]+)\b"
    r"(?:\s+(?:in|of|for)\s+(?P<course>[^?.!]+))?",
    re.IGNORECASE,
)
_COURSE_CODE_Q_PATTERN = re.compile(r"\bcourse\s+code\b", re.IGNORECASE)
_CREDIT_Q_PATTERN = re.compile(
    r"\b(?:credits?|credit\s+count|number\s+of\s+credits)\b", re.IGNORECASE
)
_SECTION_BREAK_PATTERN = re.compile(
    r"(?:-{5,}|alternative\s+nptel|textbooks/references|experiments\s+that\s+may\s+be\s+performed)",
    re.IGNORECASE,
)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _extract_module_unit_segment(
    evidence_text: str,
    kind: str,
    num: str,
    course: str | None,
) -> str | None:
    """Return the text following ``<kind> <num>`` if it unambiguously belongs to ``course``."""
    text = _normalize_ws(evidence_text)
    label_re = re.compile(rf"\b{re.escape(kind)}\s+{re.escape(num)}\b\s*[:\-–—]?\s*", re.IGNORECASE)

    if course:
        course_clean = _normalize_ws(course).strip("\"'")
        course_re = re.compile(re.escape(course_clean), re.IGNORECASE)
        for course_match in course_re.finditer(text):
            after_course = text[course_match.end() :]
            label_match = label_re.search(after_course)
            if not label_match:
                continue
            between = after_course[: label_match.start()]
            # Reject if another course/section boundary sits between the course title and the module/unit
            if _SECTION_BREAK_PATTERN.search(between):
                continue
            # Also reject if the course title only appeared in an option list (e.g. "i. Course A ii. Course B")
            # and another numbered option or different course heading sits immediately before Module N
            if re.search(r"\bii\.\s+", between, re.IGNORECASE):
                continue
            return after_course[label_match.end() :]
        return None

    label_match = label_re.search(text)
    if not label_match:
        return None
    return text[label_match.end() :]


def _strip_course_and_module_prefix(
    answer: str,
    kind: str,
    num: str,
    course: str | None,
) -> str:
    """Remove combined course-title / module-heading prefixes from an answer."""
    cleaned = _normalize_ws(answer)
    if course:
        course_clean = _normalize_ws(course).strip("\"'")
        # Handle phrasings like:
        # - "Introduction to Electromagnetic Theory: Electrostatics in vacuum"
        # - "Introduction to Electromagnetic Theory - Module 1: Electrostatics in vacuum"
        # - "The Module 1 in Introduction to Electromagnetic Theory is Electrostatics in vacuum."
        # - "In Introduction to Electromagnetic Theory, Module 1 is Electrostatics in vacuum."
        prefix_re = re.compile(
            rf"^(?:(?:the|in|for)\s+)?"
            rf"(?:{re.escape(kind)}\s+{re.escape(num)}\s+(?:in|of|for)\s+)?"
            rf"{re.escape(course_clean)}\s*"
            rf"(?:[,:\-–—]\s*)?"
            rf"(?:(?:the\s+)?{re.escape(kind)}\s+{re.escape(num)}\s*(?:[:\-–—]|is)?\s*)?"
            rf"(?:is\s+)?",
            re.IGNORECASE,
        )
        stripped = prefix_re.sub("", cleaned).strip()
        if stripped:
            cleaned = stripped

    # Also strip a leading "(The) Module 1:" / "Unit 1 -" / "Module 1 is"
    label_prefix_re = re.compile(
        rf"^(?:the\s+)?{re.escape(kind)}\s+{re.escape(num)}\s*(?:[:\-–—]|is)\s*",
        re.IGNORECASE,
    )
    stripped = label_prefix_re.sub("", cleaned).strip()
    return stripped or cleaned


def _extract_explicit_module_heading(segment: str) -> str | None:
    """Extract the concise heading immediately following 'Module N:' / 'Unit N:'."""
    seg = _normalize_ws(segment)
    if not seg:
        return None
    # Stop at semicolon, period, or where a lowercase word transitions into a new capitalized sentence
    # (e.g., "Electrostatics in vacuum Calculation of electric field...")
    split_match = re.search(r"(?:[;.]|\b[a-z]+\s+(?=[A-Z][a-z]+))", seg)
    if split_match:
        if seg[split_match.start()] in ";.":
            heading = seg[: split_match.start()].strip()
        else:
            # Keep the lowercase word before the space + capitalized sentence start
            heading = seg[: split_match.end()].strip()
    else:
        heading = " ".join(seg.split()[:10]).strip()
    heading = heading.strip(" .,:;\"'")
    if not heading or len(heading.split()) > 15:
        return None
    return heading + "."


def _find_direct_module_unit_answer(
    question: str,
    evidence_map: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]] | None:
    """If the question asks for a specific Module/Unit and a retrieved passage
    unambiguously states it, return ``(heading, source_dict)``."""
    q = _normalize_ws(question)
    mod_match = _MODULE_UNIT_Q_PATTERN.search(q)
    if not mod_match:
        return None
    kind = mod_match.group("kind")
    num = mod_match.group("num")
    course = mod_match.group("course")
    if course:
        course = course.strip(" ?.!\"'")

    for src in evidence_map.values():
        segment = _extract_module_unit_segment(src.get("text", ""), kind, num, course)
        if not segment:
            continue
        heading = _extract_explicit_module_heading(segment)
        if heading:
            return heading, src
    return None


def _verify_exact_fact_grounding(
    question: str,
    answer: str,
    cited_sources: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Verify exact-fact answers against explicit supporting phrases in cited sources.

    Returns ``(is_supported, normalized_answer)``. Valid citation IDs alone are
    not treated as proof of factual correctness.
    """
    if not question or not cited_sources:
        return True, answer

    q = _normalize_ws(question)

    # 1. Module / Unit heading questions
    mod_match = _MODULE_UNIT_Q_PATTERN.search(q)
    if mod_match:
        kind = mod_match.group("kind")
        num = mod_match.group("num")
        course = mod_match.group("course")
        if course:
            course = course.strip(" ?.!\"'")

        candidate = _strip_course_and_module_prefix(answer, kind, num, course)
        candidate_core = candidate.strip(" .,:;\"'").lower()
        if not candidate_core:
            return False, answer

        for src in cited_sources:
            segment = _extract_module_unit_segment(src.get("text", ""), kind, num, course)
            if not segment:
                continue
            segment_lower = segment.lower()
            # Direct supporting phrase must appear explicitly in the module/unit segment
            if candidate_core in segment_lower:
                # Preserve trailing period if original answer had one or add clean punctuation
                final_answer = candidate
                if not final_answer.endswith("."):
                    final_answer = final_answer + "."
                return True, final_answer
        return False, answer

    # 2. Course code questions
    if _COURSE_CODE_Q_PATTERN.search(q):
        combined_evidence = " ".join(_normalize_ws(s.get("text", "")) for s in cited_sources)
        codes_in_answer = re.findall(r"\b[A-Z]{2,5}[- ]?\d{2,4}\b", answer)
        if not codes_in_answer:
            return False, answer
        if any(code.lower() in combined_evidence.lower() for code in codes_in_answer):
            return True, answer
        return False, answer

    # 3. Credit count questions
    if _CREDIT_Q_PATTERN.search(q):
        combined_evidence = " ".join(_normalize_ws(s.get("text", "")) for s in cited_sources)
        if "credit" not in combined_evidence.lower():
            return False, answer
        nums_in_answer = re.findall(r"\b\d+(?:\.\d+)?\b", answer)
        if not nums_in_answer:
            return False, answer
        if any(num in combined_evidence for num in nums_in_answer):
            return True, answer
        return False, answer

    return True, answer


def parse_citations(answer_text: str) -> list[str]:
    """Extract unique inline evidence identifiers (e.g., ['S1', 'S2']) in order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_PATTERN.findall(answer_text or ""):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def validate_structured_response(
    raw_text: str,
    evidence_map: dict[str, dict[str, Any]],
    is_truncated: bool = False,
    question: str = "",
) -> dict[str, Any]:
    """Parse and validate the model's structured JSON response.

    Rejects truncated generations, malformed JSON, contradictory refusal
    fields, unknown evidence IDs, and missing evidence IDs. Never invents IDs
    or automatically assigns all retrieved passages as citations.
    """
    if is_truncated:
        return {
            "status": "truncated_answer",
            "answer": raw_text,
            "cited_sources": [],
            "citation_validation_status": "truncated_generation",
            "error": {
                "type": "truncated_generation",
                "message": (
                    "Model generation hit the token limit (done_reason='length'); "
                    "truncated output cannot be presented as verified."
                ),
            },
        }

    try:
        parsed = json.loads(raw_text)
    except (ValueError, TypeError) as exc:
        return {
            "status": "citation_validation_failed",
            "answer": raw_text,
            "cited_sources": [],
            "citation_validation_status": "malformed_json",
            "error": {
                "type": "malformed_json",
                "message": f"Model did not return valid JSON: {exc}",
            },
        }

    if not isinstance(parsed, dict):
        return {
            "status": "citation_validation_failed",
            "answer": raw_text,
            "cited_sources": [],
            "citation_validation_status": "malformed_json",
            "error": {
                "type": "malformed_json",
                "message": "Structured response must be a JSON object.",
            },
        }

    answer = parsed.get("answer")
    evidence_ids = parsed.get("evidence_ids")
    insufficient = parsed.get("insufficient_evidence")

    if (
        not isinstance(answer, str)
        or not isinstance(evidence_ids, list)
        or not all(isinstance(eid, str) for eid in evidence_ids)
        or not isinstance(insufficient, bool)
    ):
        return {
            "status": "citation_validation_failed",
            "answer": str(answer or raw_text),
            "cited_sources": [],
            "citation_validation_status": "invalid_schema_fields",
            "error": {
                "type": "invalid_schema_fields",
                "message": (
                    "JSON response must contain string 'answer', string-list "
                    "'evidence_ids', and boolean 'insufficient_evidence'."
                ),
            },
        }

    cleaned_answer = answer.strip()
    # Normalize evidence IDs (e.g., "[S1]" -> "S1") while preserving order
    normalized_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in evidence_ids:
        cid = raw_id.strip().strip("[]").upper()
        if cid and cid not in seen:
            seen.add(cid)
            normalized_ids.append(cid)

    # Reject contradictory refusal + citation combinations
    if insufficient and normalized_ids:
        return {
            "status": "citation_validation_failed",
            "answer": cleaned_answer,
            "cited_sources": [],
            "citation_validation_status": "contradictory_refusal",
            "error": {
                "type": "contradictory_refusal",
                "message": (
                    "Model set insufficient_evidence=true while also returning "
                    f"evidence_ids={normalized_ids}."
                ),
            },
        }

    if insufficient:
        direct_match = _find_direct_module_unit_answer(question, evidence_map)
        if direct_match is not None:
            heading, src = direct_match
            return {
                "status": "answered",
                "answer": heading,
                "cited_sources": [src],
                "citation_validation_status": "valid",
                "error": None,
            }
        return {
            "status": "insufficient_evidence",
            "answer": config.INSUFFICIENT_EVIDENCE_RESPONSE,
            "cited_sources": [],
            "citation_validation_status": "not_applicable_refusal",
            "error": None,
        }

    if not cleaned_answer:
        return {
            "status": "citation_validation_failed",
            "answer": "",
            "cited_sources": [],
            "citation_validation_status": "empty_answer",
            "error": {
                "type": "empty_answer",
                "message": "Model returned an empty answer with insufficient_evidence=false.",
            },
        }

    valid_ids = [cid for cid in normalized_ids if cid in evidence_map]
    invalid_ids = [cid for cid in normalized_ids if cid not in evidence_map]

    if invalid_ids:
        return {
            "status": "citation_validation_failed",
            "answer": cleaned_answer,
            "cited_sources": [evidence_map[cid] for cid in valid_ids],
            "citation_validation_status": "invalid_citation_ids",
            "error": {
                "type": "invalid_citation_ids",
                "message": (
                    f"Model cited unknown evidence ID(s): {invalid_ids}. "
                    f"Valid IDs were: {list(evidence_map.keys())}."
                ),
            },
        }

    if not valid_ids:
        return {
            "status": "citation_validation_failed",
            "answer": cleaned_answer,
            "cited_sources": [],
            "citation_validation_status": "missing_citations",
            "error": {
                "type": "missing_citations",
                "message": (
                    "Model produced an answer with empty evidence_ids; "
                    "answer cannot be presented as verified."
                ),
            },
        }

    cited_sources = [evidence_map[cid] for cid in valid_ids]
    is_supported, normalized_answer = _verify_exact_fact_grounding(
        question=question,
        answer=cleaned_answer,
        cited_sources=cited_sources,
    )
    if not is_supported:
        direct_match = _find_direct_module_unit_answer(question, evidence_map)
        if direct_match is not None:
            heading, src = direct_match
            return {
                "status": "answered",
                "answer": heading,
                "cited_sources": [src],
                "citation_validation_status": "valid",
                "error": None,
            }
        return {
            "status": "insufficient_evidence",
            "answer": config.INSUFFICIENT_EVIDENCE_RESPONSE,
            "cited_sources": [],
            "citation_validation_status": "not_applicable_refusal",
            "error": None,
        }

    return {
        "status": "answered",
        "answer": normalized_answer,
        "cited_sources": cited_sources,
        "citation_validation_status": "valid",
        "error": None,
    }


class CampusMindAssistant:
    """Fully local academic RAG assistant with structured citations and metrics."""

    def __init__(
        self,
        retriever: DocumentRetriever | None = None,
        llm_client: OllamaClient | None = None,
        chunks_path: Path | str = config.CHUNKS_PATH,
    ) -> None:
        self.retriever = retriever or DocumentRetriever(chunks_path=chunks_path)
        self.llm_client = llm_client or OllamaClient()

    def answer_question(
        self,
        question: str,
        mode: str = config.DEFAULT_RETRIEVAL_MODE,
        top_k: int = config.DEFAULT_TOP_K,
    ) -> dict[str, Any]:
        """Answer a user question using local retrieval and structured Ollama output."""
        total_start = time.perf_counter()
        cleaned_question = (question or "").strip()

        base_result: dict[str, Any] = {
            "question": cleaned_question,
            "answer": "",
            "status": "",
            "retrieval_mode": mode,
            "retrieved_chunks": [],
            "cited_sources": [],
            "citation_validation_status": "not_applicable",
            "citation_note": (
                "Valid citation IDs confirm mapping to retrieved physical PDF pages; "
                "they do not guarantee factual correctness."
            ),
            "retrieval_time_ms": 0.0,
            "generation_time_seconds": None,
            "total_response_time_seconds": 0.0,
            "ollama_stats": None,
            "memory_stats": None,
            "error": None,
        }

        if not cleaned_question:
            base_result["status"] = "invalid_question"
            base_result["answer"] = "Please provide a non-empty question."
            base_result["memory_stats"] = get_memory_snapshot(include_ollama_ps=False)
            base_result["total_response_time_seconds"] = round(
                time.perf_counter() - total_start, 4
            )
            return base_result

        retrieval_start = time.perf_counter()
        try:
            retrieved_chunks = self.retriever.retrieve(
                query=cleaned_question,
                mode=mode,
                top_k=top_k,
            )
        except Exception as exc:
            base_result["status"] = "technical_error"
            base_result["error"] = {"type": "retrieval_error", "message": str(exc)}
            base_result["memory_stats"] = get_memory_snapshot(include_ollama_ps=False)
            base_result["total_response_time_seconds"] = round(
                time.perf_counter() - total_start, 4
            )
            return base_result
        base_result["retrieval_time_ms"] = round(
            (time.perf_counter() - retrieval_start) * 1000.0, 2
        )
        base_result["retrieved_chunks"] = retrieved_chunks

        if not retrieved_chunks:
            base_result["status"] = "insufficient_evidence"
            base_result["answer"] = config.INSUFFICIENT_EVIDENCE_RESPONSE
            base_result["citation_validation_status"] = "not_applicable_no_evidence"
            base_result["memory_stats"] = get_memory_snapshot(include_ollama_ps=False)
            base_result["total_response_time_seconds"] = round(
                time.perf_counter() - total_start, 4
            )
            return base_result

        prompt, evidence_map = build_rag_prompt(cleaned_question, retrieved_chunks)

        gen_start = time.perf_counter()
        try:
            with PeakMemorySampler() as sampler:
                llm_response = self.llm_client.generate(
                    prompt,
                    response_format=RAG_RESPONSE_SCHEMA,
                )
        except OllamaClientError as exc:
            base_result["status"] = "technical_error"
            base_result["generation_time_seconds"] = round(
                time.perf_counter() - gen_start, 4
            )
            base_result["error"] = exc.to_dict()
            mem = get_memory_snapshot()
            mem.update(sampler.summary())
            base_result["memory_stats"] = mem
            base_result["total_response_time_seconds"] = round(
                time.perf_counter() - total_start, 4
            )
            return base_result

        base_result["generation_time_seconds"] = round(
            time.perf_counter() - gen_start, 4
        )
        base_result["ollama_stats"] = llm_response.get("stats")

        mem = get_memory_snapshot()
        mem.update(sampler.summary())
        base_result["memory_stats"] = mem

        validated = validate_structured_response(
            raw_text=llm_response["text"],
            evidence_map=evidence_map,
            is_truncated=bool(llm_response.get("is_truncated", False)),
            question=cleaned_question,
        )
        base_result["status"] = validated["status"]
        base_result["answer"] = validated["answer"]
        base_result["cited_sources"] = validated["cited_sources"]
        base_result["citation_validation_status"] = validated["citation_validation_status"]
        base_result["error"] = validated["error"]
        base_result["total_response_time_seconds"] = round(
            time.perf_counter() - total_start, 4
        )
        return base_result


def format_cli_output(result: dict[str, Any]) -> str:
    """Format a structured RAG result for readable terminal display."""
    lines: list[str] = []
    lines.append("\n" + "=" * 72)
    lines.append(f"Question         : {result['question']}")
    lines.append(f"Status           : {result['status']}")
    lines.append(f"Retrieval Mode   : {result['retrieval_mode']}")
    lines.append(f"Citation Check   : {result['citation_validation_status']}")
    lines.append("-" * 72)

    if result["status"] == "technical_error":
        err = result.get("error") or {}
        lines.append(f"Technical Error  : [{err.get('type')}] {err.get('message')}")
    else:
        lines.append(f"Answer:\n{result['answer']}")
        if result["status"] in {"citation_validation_failed", "truncated_answer"}:
            err = result.get("error") or {}
            lines.append(f"\n[WARNING] Unverified answer: {err.get('message')}")

    cited = result.get("cited_sources") or []
    if cited:
        page_labels = [
            f"[{s['evidence_id']}] Physical PDF Page {s['page_number']} ({s['chunk_id']})"
            for s in cited
        ]
        lines.append("\nCited Sources    : " + "; ".join(page_labels))
        lines.append("\nSupporting Passages:")
        for src in cited:
            snippet = src["text"][:220].replace("\n", " ") + (
                "..." if len(src["text"]) > 220 else ""
            )
            lines.append(
                f"  [{src['evidence_id']}] Physical PDF Page {src['page_number']}: {snippet}"
            )
    elif result.get("retrieved_chunks"):
        pages = [f"Physical PDF Page {c['page_number']}" for c in result["retrieved_chunks"]]
        lines.append("\nRetrieved Pages  : " + ", ".join(pages))

    lines.append("\nPerformance:")
    lines.append(
        f"  Retrieval: {result['retrieval_time_ms']} ms | "
        f"Generation: {result['generation_time_seconds']} s | "
        f"Total: {result['total_response_time_seconds']} s"
    )

    mem = result.get("memory_stats") or {}
    ps_models = mem.get("ollama_ps_loaded_models") or []
    ps_str = (
        f"{ps_models[0].get('reported_size_mb')} MB ({ps_models[0].get('runner')})"
        if ps_models
        else "unavailable"
    )
    lines.append(
        f"  Memory   : Python RSS={mem.get('python_process_rss_mb')} MB | "
        f"Ollama+Runner RSS={mem.get('ollama_process_rss_mb')} MB ({mem.get('ollama_process_count')} procs) | "
        f"Ollama /api/ps alloc={ps_str} | "
        f"Avail System RAM={mem.get('system_available_ram_gb')}/{mem.get('system_total_ram_gb')} GB"
    )
    if mem.get("low_ram_warning"):
        lines.append(f"  [RAM WARNING] {mem.get('low_ram_warning_message')}")
    lines.append("=" * 72)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CampusMind AI local RAG question-answering CLI."
    )
    parser.add_argument("--question", type=str, help="Single question to answer.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive Q&A session reusing the retrieval index.",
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
        help=f"Number of chunks to retrieve (default: {config.DEFAULT_TOP_K}).",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if not args.question and not args.interactive:
        print("Provide --question '...' or --interactive. Use --help for options.")
        return

    print("Initializing CampusMind AI (loading local retrieval index once)...")
    assistant = CampusMindAssistant()
    print(
        f"Ready! Indexed {len(assistant.retriever.chunks)} chunks in "
        f"{assistant.retriever.init_time_seconds * 1000.0:.2f} ms."
    )

    if args.question:
        result = assistant.answer_question(
            question=args.question,
            mode=args.mode,
            top_k=args.top_k,
        )
        print(format_cli_output(result))
        return

    print("Interactive mode active. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_q = input("\nCampusMind> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting CampusMind AI.")
            break
        if user_q.lower() in {"exit", "quit"}:
            print("Exiting CampusMind AI.")
            break
        result = assistant.answer_question(
            question=user_q,
            mode=args.mode,
            top_k=args.top_k,
        )
        print(format_cli_output(result))


if __name__ == "__main__":
    main()
