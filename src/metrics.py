"""Lightweight local memory and timing instrumentation for CampusMind AI.

Uses ``psutil`` and Ollama's local ``/api/ps`` endpoint to clearly distinguish:
1. Current Python process RSS (Resident Set Size).
2. Ollama + child model runner (e.g., ``llama-server.exe``) OS process RSS,
   deduplicated by PID (note: summing RSS across multiple processes may count
   shared memory pages more than once).
3. Ollama ``/api/ps`` model-reported memory allocation (distinct from OS RSS
   and model file size on disk).
4. System-wide total/available RAM and memory percentage.
5. Approximate peak RSS sampled in a lightweight background thread during LLM
   generation.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import psutil
import requests

import config

_BYTES_PER_MB = 1024.0 * 1024.0
_BYTES_PER_GB = 1024.0 * 1024.0 * 1024.0
_IGNORED_CHILD_NAMES = {"conhost.exe"}


def get_python_rss_mb() -> float | None:
    """Return the current Python process RSS in MB, or None if unavailable."""
    try:
        rss_bytes = psutil.Process(os.getpid()).memory_info().rss
        return round(rss_bytes / _BYTES_PER_MB, 2)
    except Exception:
        return None


def get_ollama_rss_mb() -> tuple[float | None, int]:
    """Return (summed_ollama_and_runner_rss_mb, process_count) without double-counting PIDs.

    Inspects Ollama processes and their recursive child processes (such as
    ``llama-server.exe`` on Windows) so model runner memory is not missed.
    Note: Summing RSS across multiple processes may count shared memory pages
    more than once. Returns (None, 0) if no Ollama processes are accessible.
    """
    seen_pids: set[int] = set()
    total_rss_bytes = 0
    found_count = 0

    def _add_proc(proc: psutil.Process) -> None:
        nonlocal total_rss_bytes, found_count
        pid = proc.pid
        if pid in seen_pids:
            return
        try:
            name = (proc.name() or "").lower()
            if name in _IGNORED_CHILD_NAMES:
                return
            rss = proc.memory_info().rss
            seen_pids.add(pid)
            total_rss_bytes += rss
            found_count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return

    try:
        for proc in psutil.process_iter(attrs=["pid", "name"]):
            name = (proc.info.get("name") or "").lower()
            if "ollama" not in name:
                continue
            _add_proc(proc)
            try:
                for child in proc.children(recursive=True):
                    _add_proc(child)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception:
        return None, 0

    if found_count == 0:
        return None, 0
    return round(total_rss_bytes / _BYTES_PER_MB, 2), found_count


def get_ollama_ps_info(
    base_url: str = config.OLLAMA_BASE_URL,
    timeout_seconds: float = 2.0,
) -> list[dict[str, Any]] | None:
    """Query local Ollama /api/ps for loaded-model allocation metadata.

    Returns a list of loaded model dicts (with ``reported_size_mb``,
    ``reported_vram_mb``, ``context_length``, ``runner``) or None if
    unavailable. This is model-reported allocation, distinct from OS RSS.
    """
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/ps", timeout=timeout_seconds)
        if resp.status_code != 200:
            return None
        data = resp.json()
        models = data.get("models")
        if not isinstance(models, list):
            return None
        parsed: list[dict[str, Any]] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            size_b = m.get("size")
            vram_b = m.get("size_vram")
            parsed.append(
                {
                    "name": m.get("name"),
                    "reported_size_mb": round(size_b / _BYTES_PER_MB, 2)
                    if isinstance(size_b, (int, float))
                    else None,
                    "reported_vram_mb": round(vram_b / _BYTES_PER_MB, 2)
                    if isinstance(vram_b, (int, float))
                    else None,
                    "context_length": m.get("context_length"),
                    "runner": m.get("runner"),
                }
            )
        return parsed
    except Exception:
        return None


def get_memory_snapshot(include_ollama_ps: bool = True) -> dict[str, Any]:
    """Capture a point-in-time snapshot of Python, Ollama, and system memory."""
    python_rss_mb = get_python_rss_mb()
    ollama_rss_mb, ollama_count = get_ollama_rss_mb()
    ollama_ps = get_ollama_ps_info() if include_ollama_ps else None

    try:
        vm = psutil.virtual_memory()
        total_gb: float | None = round(vm.total / _BYTES_PER_GB, 2)
        available_gb: float | None = round(vm.available / _BYTES_PER_GB, 2)
        available_mb: float | None = round(vm.available / _BYTES_PER_MB, 2)
        memory_percent: float | None = round(float(vm.percent), 1)
    except Exception:
        total_gb = None
        available_gb = None
        available_mb = None
        memory_percent = None

    low_ram_warning = bool(
        available_mb is not None and available_mb < config.LOW_AVAILABLE_RAM_MB
    )
    low_ram_message = (
        f"Low available system RAM ({available_mb:.0f} MB < "
        f"{config.LOW_AVAILABLE_RAM_MB:.0f} MB threshold). "
        "Local CPU inference may be slower."
        if low_ram_warning and available_mb is not None
        else None
    )

    return {
        "python_process_rss_mb": python_rss_mb,
        "ollama_process_rss_mb": ollama_rss_mb,
        "ollama_process_count": ollama_count,
        "ollama_ps_loaded_models": ollama_ps,
        "system_total_ram_gb": total_gb,
        "system_available_ram_gb": available_gb,
        "system_memory_percent": memory_percent,
        "low_ram_warning": low_ram_warning,
        "low_ram_warning_message": low_ram_message,
        "notes": (
            "Ollama RSS includes Ollama and child runner processes (e.g., llama-server.exe) "
            "deduplicated by PID; summed RSS across processes may count shared memory more "
            "than once. /api/ps values are model-reported allocations, distinct from OS RSS. "
            "Peak memory values are sampled approximations."
        ),
    }


class PeakMemorySampler:
    """Context manager that samples approximate peak RSS in a background thread."""

    def __init__(
        self,
        interval_seconds: float = config.MEMORY_SAMPLE_INTERVAL_SECONDS,
    ) -> None:
        self.interval_seconds = max(0.05, interval_seconds)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_python_rss_mb: float | None = None
        self.peak_ollama_rss_mb: float | None = None
        self.sample_count: int = 0

    def _record_sample(self) -> None:
        py_rss = get_python_rss_mb()
        if py_rss is not None:
            if self.peak_python_rss_mb is None or py_rss > self.peak_python_rss_mb:
                self.peak_python_rss_mb = py_rss

        ol_rss, _ = get_ollama_rss_mb()
        if ol_rss is not None:
            if self.peak_ollama_rss_mb is None or ol_rss > self.peak_ollama_rss_mb:
                self.peak_ollama_rss_mb = ol_rss

        self.sample_count += 1

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._record_sample()
            self._stop_event.wait(self.interval_seconds)

    def __enter__(self) -> PeakMemorySampler:
        self._stop_event.clear()
        self._record_sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._record_sample()

    def summary(self) -> dict[str, Any]:
        """Return approximate peak memory metrics collected during the block."""
        return {
            "peak_python_rss_mb_approx": self.peak_python_rss_mb,
            "peak_ollama_rss_mb_approx": self.peak_ollama_rss_mb,
            "memory_samples_collected": self.sample_count,
        }
