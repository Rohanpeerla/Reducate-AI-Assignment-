"""Unit tests for the local OllamaClient (src/llm.py) using mocked HTTP calls."""

from unittest.mock import MagicMock, patch
import pytest
import requests

import config
from src.llm import OllamaClient, OllamaClientError


def test_ollama_generate_valid_response_and_stats() -> None:
    """Verify valid local API response, payload options, and nanosecond->second stats."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen2.5:1.5b",
        "response": "Discrete Mathematics covers graph theory [S1].",
        "total_duration": 2_500_000_000,       # 2.5 s
        "load_duration": 500_000_000,          # 0.5 s
        "prompt_eval_count": 120,
        "prompt_eval_duration": 1_000_000_000, # 1.0 s
        "eval_count": 20,
        "eval_duration": 1_000_000_000,        # 1.0 s -> 20.0 tok/s
    }

    client = OllamaClient()
    with patch("src.llm.requests.post", return_value=mock_resp) as mock_post:
        result = client.generate("Test grounded prompt")

    assert result["text"] == "Discrete Mathematics covers graph theory [S1]."
    stats = result["stats"]
    assert stats["total_duration_seconds"] == 2.5
    assert stats["load_duration_seconds"] == 0.5
    assert stats["prompt_eval_count"] == 120
    assert stats["prompt_eval_duration_seconds"] == 1.0
    assert stats["eval_count"] == 20
    assert stats["eval_duration_seconds"] == 1.0
    assert stats["generated_tokens_per_second"] == 20.0

    # Verify centralized config options were sent
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == config.OLLAMA_MODEL
    assert sent_payload["stream"] is False
    assert sent_payload["keep_alive"] == "5m"
    assert sent_payload["options"]["temperature"] == 0.0
    assert sent_payload["options"]["seed"] == 42
    assert sent_payload["options"]["num_ctx"] == 2048
    assert sent_payload["options"]["num_predict"] == 192
    assert sent_payload["options"]["num_thread"] == 4
    assert sent_payload["options"]["num_gpu"] == 0


def test_ollama_timeout_raises_structured_error() -> None:
    """Verify request timeout is caught and raised as OllamaClientError(timeout)."""
    client = OllamaClient(timeout_seconds=5)
    with patch("src.llm.requests.post", side_effect=requests.Timeout("timed out")):
        with pytest.raises(OllamaClientError) as exc_info:
            client.generate("Hello")
    assert exc_info.value.error_type == "timeout"


def test_ollama_connection_error_raises_structured_error() -> None:
    """Verify connection failure is caught cleanly."""
    client = OllamaClient()
    with patch("src.llm.requests.post", side_effect=requests.ConnectionError("refused")):
        with pytest.raises(OllamaClientError) as exc_info:
            client.generate("Hello")
    assert exc_info.value.error_type == "connection_error"


def test_ollama_missing_model_and_empty_response_errors() -> None:
    """Verify 404 missing model and empty response strings raise structured errors."""
    client = OllamaClient()

    resp_404 = MagicMock(status_code=404, text="model not found")
    with patch("src.llm.requests.post", return_value=resp_404):
        with pytest.raises(OllamaClientError) as exc_info:
            client.generate("Hello")
    assert exc_info.value.error_type == "model_not_found"

    resp_empty = MagicMock(status_code=200)
    resp_empty.json.return_value = {"response": "   "}
    with patch("src.llm.requests.post", return_value=resp_empty):
        with pytest.raises(OllamaClientError) as exc_info:
            client.generate("Hello")
    assert exc_info.value.error_type == "empty_response"
