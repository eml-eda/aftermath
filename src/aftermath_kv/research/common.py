"""Shared helpers extracted from retired machine-specific Phi runners."""

import json
import math
from pathlib import Path

TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "mmlu")
GROUPS = ("wiki_validation", "instruction_continuations")


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _metric(path: Path, task: str) -> tuple[float | None, float | None]:
    if not path.is_file():
        return None, None
    try:
        payload = json.loads(path.read_text())
        value = (payload.get("ppl", {}).get(task) if task in {"wikitext2", "c4"}
                 else payload.get("lm_eval", {}).get(task, {}).get("acc,none"))
        if value is None or not math.isfinite(float(value)):
            return None, None
        return float(value), payload.get("compression", {}).get("ratio")
    except (ValueError, TypeError):
        return None, None


def development_gate(candidate: dict, control: dict) -> tuple[bool, float]:
    """Preservation-only gate; no test-set labels or scores participate."""
    ratios = [candidate[group]["kl"] / max(control[group]["kl"], 1e-8) for group in GROUPS]
    score = sum(ratios) / len(ratios)
    eligible = (max(ratios) <= 1.05 and score <= 0.98
                and candidate["wiki_validation"]["nll"] <= control["wiki_validation"]["nll"] + 0.01)
    return eligible, score
