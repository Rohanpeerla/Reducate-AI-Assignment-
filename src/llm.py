"""Local Ollama HTTP client for CampusMind AI.

Communicates exclusively with the local Ollama server (http://127.0.0.1:11434)
using ``requests``. Supports structured JSON schema output via Ollama's
``format`` parameter (verified on Ollama 0.40.26) and truncation detection
via ``done_reason``.
"""

from __future__ import annotations

import time
from typing import Any

import requests

import config

_NS_PER_SECOND = 1_000_000_000.0

# Compact JSON schema for grounded RAG answers with explicit evidence IDs
RAG_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "insufficient_evidence": {"type": "boolean"},
    },
    "required": ["answer", "evidence_ids", "insufficient_evidence"],
}


class OllamaClientError(RuntimeError):
    """Structured error raised when a local Ollama request fails."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"type": self.error_type, "message": self.message}


def _ns_to_seconds(value: Any) -> float | None:
    """Convert an Ollama nanosecond duration to seconds, or None if unavailable."""
    if isinstance(value, (int, float)) and value >= 0:
        return round(float(value) / _NS_PER_SECOND, 4)
    return None


class OllamaClient:
    """Client for deterministic, CPU-first local text generation via Ollama."""

    def __init__(
        self,
        base_url: str = config.OLLAMA_BASE_URL,
        model: str = config.OLLAMA_MODEL,
        timeout_seconds: int = config.OLLAMA_TIMEOUT_SECONDS,
        keep_alive: str = config.OLLAMA_KEEP_ALIVE,
        temperature: float = config.DEFAULT_TEMPERATURE,
        seed: int = config.DEFAULT_SEED,
        num_ctx: int = config.DEFAULT_NUM_CTX,
        num_predict: int = config.DEFAULT_NUM_PREDICT,
        num_thread: int = config.DEFAULT_NUM_THREAD,
        num_gpu: int = config.DEFAULT_NUM_GPU,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive
        self.options: dict[str, Any] = {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "num_thread": num_thread,
            "num_gpu": num_gpu,
        }

    def _build_payload(
        self,
        prompt: str,
        response_format: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": config.DEFAULT_STREAM,
            "keep_alive": self.keep_alive,
            "options": dict(self.options),
        }
        if response_format is not None:
            payload["format"] = response_format
        return payload

    def generate(
        self,
        prompt: str,
        response_format: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Generate a response from the local Ollama model and return text + stats."""
        if not prompt or not prompt.strip():
            raise OllamaClientError("invalid_prompt", "Prompt must not be empty.")

        url = f"{self.base_url}/api/generate"
        payload = self._build_payload(prompt, response_format=response_format)

        start = time.perf_counter()
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise OllamaClientError(
                "timeout",
                f"Ollama request timed out after {self.timeout_seconds} seconds.",
            ) from exc
        except requests.ConnectionError as exc:
            raise OllamaClientError(
                "connection_error",
                f"Could not connect to local Ollama server at {self.base_url}. "
                "Ensure Ollama is running.",
            ) from exc
        except requests.RequestException as exc:
            raise OllamaClientError(
                "request_error",
                f"Unexpected HTTP error communicating with Ollama: {exc}",
            ) from exc
        wall_seconds = round(time.perf_counter() - start, 4)

        if response.status_code == 404:
            raise OllamaClientError(
                "model_not_found",
                f"Ollama model '{self.model}' was not found on {self.base_url}.",
            )
        if response.status_code >= 400:
            detail = response.text.strip()[:200]
            raise OllamaClientError(
                "http_error",
                f"Ollama returned HTTP {response.status_code}: {detail}",
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaClientError(
                "invalid_response",
                "Ollama returned a non-JSON response.",
            ) from exc

        if not isinstance(data, dict):
            raise OllamaClientError(
                "invalid_response",
                "Ollama response JSON was not an object.",
            )

        if "error" in data and data["error"]:
            err_msg = str(data["error"])
            err_type = "model_not_found" if "not found" in err_msg.lower() else "ollama_error"
            raise OllamaClientError(err_type, err_msg)

        text = str(data.get("response", "")).strip()
        if not text:
            raise OllamaClientError(
                "empty_response",
                "Ollama returned an empty generation response.",
            )

        total_duration_s = _ns_to_seconds(data.get("total_duration"))
        load_duration_s = _ns_to_seconds(data.get("load_duration"))
        prompt_eval_duration_s = _ns_to_seconds(data.get("prompt_eval_duration"))
        eval_duration_s = _ns_to_seconds(data.get("eval_duration"))

        prompt_eval_count = (
            int(data["prompt_eval_count"])
            if isinstance(data.get("prompt_eval_count"), int)
            else None
        )
        eval_count = (
            int(data["eval_count"])
            if isinstance(data.get("eval_count"), int)
            else None
        )

        tokens_per_second: float | None = None
        if (
            eval_count is not None
            and eval_duration_s is not None
            and eval_duration_s > 0
        ):
            tokens_per_second = round(eval_count / eval_duration_s, 2)

        done_reason = data.get("done_reason")
        is_truncated = done_reason == "length"

        return {
            "text": text,
            "model": data.get("model", self.model),
            "wall_time_seconds": wall_seconds,
            "done_reason": done_reason,
            "is_truncated": is_truncated,
            "stats": {
                "total_duration_seconds": total_duration_s,
                "load_duration_seconds": load_duration_s,
                "prompt_eval_count": prompt_eval_count,
                "prompt_eval_duration_seconds": prompt_eval_duration_s,
                "eval_count": eval_count,
                "eval_duration_seconds": eval_duration_s,
                "generated_tokens_per_second": tokens_per_second,
                "done_reason": done_reason,
                "is_truncated": is_truncated,
            },
        }
