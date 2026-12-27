"""Local Ollama connectivity and model availability tests for CampusMind AI.

This module verifies that:
1. The local Ollama server is reachable at http://127.0.0.1:11434.
2. The configured lightweight model (qwen2.5:1.5b) is installed locally.
3. The model can generate a non-empty text response via the local HTTP API.

Can be run with pytest:
    pytest tests/test_ollama_connection.py -v
Or directly as a Python script:
    python tests/test_ollama_connection.py
"""

import time
import requests

import config


def check_ollama_server(base_url: str = config.OLLAMA_BASE_URL) -> dict:
    """Fetch installed models from the local Ollama /api/tags endpoint."""
    response = requests.get(
        f"{base_url}/api/tags",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def generate_test_response(
    prompt: str = "Reply in one short sentence: What is CampusMind AI?",
    base_url: str = config.OLLAMA_BASE_URL,
    model: str = config.OLLAMA_MODEL,
) -> tuple[str, float]:
    """Send a minimal generation request to Ollama and return (text, elapsed_seconds)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": config.DEFAULT_TEMPERATURE,
            "num_predict": 64,
        },
    }

    start_time = time.perf_counter()
    response = requests.post(
        f"{base_url}/api/generate",
        json=payload,
        timeout=config.OLLAMA_TIMEOUT_SECONDS,
    )
    elapsed_seconds = time.perf_counter() - start_time

    response.raise_for_status()
    data = response.json()
    return data.get("response", "").strip(), elapsed_seconds


def test_ollama_server_is_reachable() -> None:
    """Verify the local Ollama service responds on 127.0.0.1:11434."""
    data = check_ollama_server()
    assert "models" in data, f"Unexpected /api/tags response: {data}"


def test_qwen_model_is_available() -> None:
    """Verify qwen2.5:1.5b is present in the local Ollama model list."""
    data = check_ollama_server()
    installed_models = [m.get("name", "") for m in data.get("models", [])]
    assert any(
        name == config.OLLAMA_MODEL or name.startswith(f"{config.OLLAMA_MODEL}:")
        for name in installed_models
    ), (
        f"Expected model '{config.OLLAMA_MODEL}' not found. "
        f"Installed models: {installed_models}"
    )


def test_qwen_model_generates_response() -> None:
    """Verify qwen2.5:1.5b generates a non-empty response locally."""
    text, elapsed = generate_test_response(
        prompt="Respond with exactly: CampusMind local test OK."
    )
    assert len(text) > 0, "Ollama returned an empty response."
    print(f"\n[Ollama] Model: {config.OLLAMA_MODEL} | Elapsed: {elapsed:.2f}s")
    print(f"[Ollama] Response: {text}")


if __name__ == "__main__":
    print(f"Checking Ollama server at {config.OLLAMA_BASE_URL} ...")
    tags = check_ollama_server()
    models = [m.get("name", "") for m in tags.get("models", [])]
    print(f"Installed models: {models}")

    if config.OLLAMA_MODEL not in models:
        raise SystemExit(f"ERROR: {config.OLLAMA_MODEL} is not installed.")

    print(f"Testing generation with {config.OLLAMA_MODEL} ...")
    reply, duration = generate_test_response(
        prompt="Respond with exactly: CampusMind local test OK."
    )
    print(f"Elapsed: {duration:.2f}s")
    print(f"Response: {reply}")
