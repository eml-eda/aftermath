"""Small host-memory diagnostics for long-running model builds."""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path


def _proc_kib(path: str, field: str) -> int | None:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def log_host_memory(stage: str, *, layer: int | None = None) -> None:
    """Flush RSS, process peak RSS and system available memory into the task log."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    rss = _proc_kib("/proc/self/status", "VmRSS")
    available = _proc_kib("/proc/meminfo", "MemAvailable")
    payload = {
        "stage": stage,
        "layer": layer,
        "pid": os.getpid(),
        "rss_gib": None if rss is None else round(rss / 1024**2, 3),
        "peak_rss_gib": round(peak_bytes / 1024**3, 3),
        "host_available_gib": None if available is None else round(available / 1024**2, 3),
    }
    print("[host_memory] " + json.dumps(payload, sort_keys=True), flush=True)
