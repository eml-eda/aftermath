"""Small file-based controls that also protect already-running campaign launchers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

MATH_EVALUATION_TASKS = frozenset({"aime25", "hendrycks_math500"})
MATH_PAUSE_FILENAME = "PAUSE_MATH.json"
PAUSED_EVALUATION_EXIT_CODE = 75


def pause_math(root: Path, reason: str) -> Path:
    """Disable future math evaluations beneath this campaign, preserving outputs."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / MATH_PAUSE_FILENAME
    marker.write_text(json.dumps({
        "created_at": datetime.now(UTC).isoformat(), "reason": reason,
        "tasks": sorted(MATH_EVALUATION_TASKS),
    }, indent=2) + "\n")
    return marker


def math_pause_for_output(output_path: str | Path | None, tasks: Iterable[str]) -> Path | None:
    """Find a scoped pause before model loading; leave non-math tasks alone."""
    if output_path is None or not MATH_EVALUATION_TASKS.intersection(tasks):
        return None
    output = Path(output_path).expanduser().resolve()
    for directory in (output, *output.parents):
        marker = directory / MATH_PAUSE_FILENAME
        if marker.is_file():
            return marker
    return None
