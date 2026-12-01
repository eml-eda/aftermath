"""Metric identities from the paper; never substitute a different accuracy."""

SHORT_METRICS = {
    "hellaswag": "acc,none",
    "mmlu": "acc,none",
    "piqa": "acc_norm,none",
    "wikitext2": "ppl",
    "c4": "ppl",
}


def short_metric(payload: dict, task: str) -> float | None:
    """Return the prescribed scalar, or None when that metric is missing."""
    metric = SHORT_METRICS[task]
    value = (payload.get("ppl", {}).get(task) if metric == "ppl" else
             payload.get("lm_eval", {}).get(task, {}).get(metric))
    return None if value is None else float(value)
