"""Versioned, deterministic campaign decision rules."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Any

RULE_VERSION = "learned_qr-campaign-v2"
SIMPLICITY_ORDER = (
    "direct_qr",
    "pseudoinverse_ridge",
    "pseudoinverse_soft_orthogonality",
    "untied",
    "naive_tied",
    "direct_square_qr",
    "mlp_qr",
    "pseudoinverse_logdet_scale",
)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        return []
    result = []
    for line in source.read_text().splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def completed_training_metrics(task_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in task_rows:
        if row["status"] != "succeeded":
            continue
        spec = json.loads(row["spec_json"])
        metadata = spec.get("metadata", {})
        if metadata.get("kind") != "local_training":
            continue
        events = read_jsonl(metadata.get("metrics_path", ""))
        completed = [event for event in events if event.get("event") == "training_complete"]
        if not completed:
            continue
        losses = [float(event["best_loss"]) for event in completed]
        conditions = [float(event.get("condition_number", math.inf)) for event in completed]
        result.append(
            {
                **metadata,
                "stage": row["stage"],
                "task_id": row["task_id"],
                "best_loss": mean(losses),
                "condition_number": max(conditions),
                "elapsed_seconds": float(row.get("elapsed_seconds") or 0),
            }
        )
    return result


def screening_training_metrics(task_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(task_rows)
    score_status = {}
    for row in rows:
        spec = json.loads(row["spec_json"])
        if spec.get("metadata", {}).get("kind") != "local_score":
            continue
        for dependency in spec.get("dependencies", []):
            score_status[str(dependency)] = row["status"]

    completed_by_id = {metric["task_id"]: metric for metric in completed_training_metrics(rows)}
    result = []
    for row in rows:
        spec = json.loads(row["spec_json"])
        metadata = spec.get("metadata", {})
        if metadata.get("kind") != "local_training":
            continue
        metric = completed_by_id.get(row["task_id"])
        if metric is not None and score_status.get(row["task_id"]) == "succeeded":
            result.append(metric)
        else:
            result.append(
                {
                    **metadata,
                    "stage": row["stage"],
                    "task_id": row["task_id"],
                    "best_loss": math.inf,
                    "condition_number": math.inf,
                    "elapsed_seconds": float(row.get("elapsed_seconds") or 0),
                }
            )
    return result


def select_parameterizations(
    metrics: Iterable[dict[str, Any]],
    *,
    relative_tolerance: float = 0.02,
    maximum: int = 2,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for metric in metrics:
        grouped[str(metric["parameterization"])].append(metric)
    if not grouped:
        raise ValueError("No completed screening metrics are available")

    summaries = {}
    for variant, rows in grouped.items():
        finite = [row for row in rows if math.isfinite(row["best_loss"])]
        failure_rate = 1 - len(finite) / len(rows)
        summaries[variant] = {
            "mean_loss": mean(row["best_loss"] for row in finite) if finite else math.inf,
            "mean_seconds": mean(row["elapsed_seconds"] for row in finite) if finite else math.inf,
            "failure_rate": failure_rate,
            "maximum_condition": max((row["condition_number"] for row in finite), default=math.inf),
            "cells": len(rows),
        }

    eligible = {
        variant: summary
        for variant, summary in summaries.items()
        if summary["failure_rate"] <= 0.10 and math.isfinite(summary["mean_loss"])
    }
    if not eligible:
        raise ValueError("Every parameterization exceeded the numerical-failure gate")
    quality_winner = min(
        eligible,
        key=lambda variant: (
            eligible[variant]["mean_loss"],
            SIMPLICITY_ORDER.index(variant) if variant in SIMPLICITY_ORDER else 999,
        ),
    )
    threshold = eligible[quality_winner]["mean_loss"] * (1 + relative_tolerance)
    simplicity_winner = min(
        (variant for variant, summary in eligible.items() if summary["mean_loss"] <= threshold),
        key=lambda variant: (
            SIMPLICITY_ORDER.index(variant) if variant in SIMPLICITY_ORDER else 999,
            eligible[variant]["mean_loss"],
        ),
    )
    winners = []
    for variant in (quality_winner, simplicity_winner):
        if variant not in winners:
            winners.append(variant)
    return {
        "rule_version": RULE_VERSION,
        "summaries": summaries,
        "quality_winner": quality_winner,
        "simplicity_winner": simplicity_winner,
        "winners": winners[:maximum],
        "relative_tolerance": relative_tolerance,
    }


def select_best_setting(
    metrics: Iterable[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    rows = [row for row in metrics if math.isfinite(float(row["best_loss"]))]
    if not rows:
        raise ValueError(f"No finite metrics available to select {field}")
    winner = min(
        rows,
        key=lambda row: (
            float(row["best_loss"]),
            float(row.get("elapsed_seconds", 0)),
            str(row.get(field, "")),
        ),
    )
    return {
        "rule_version": RULE_VERSION,
        "field": field,
        "winner": winner.get(field),
        "task_id": winner.get("task_id"),
        "best_loss": winner["best_loss"],
    }


def select_grouped_setting(metrics: Iterable[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in metrics:
        if math.isfinite(float(row["best_loss"])):
            grouped[str(row.get(field))].append(row)
    if not grouped:
        raise ValueError(f"No finite grouped metrics available to select {field}")
    maximum_coverage = max(len(rows) for rows in grouped.values())
    summaries = {
        value: {
            "mean_loss": mean(float(row["best_loss"]) for row in rows),
            "coverage": len(rows),
        }
        for value, rows in grouped.items()
    }
    eligible = {
        value: summary
        for value, summary in summaries.items()
        if summary["coverage"] == maximum_coverage
    }
    winner = min(eligible, key=lambda value: (eligible[value]["mean_loss"], value))
    return {
        "rule_version": RULE_VERSION,
        "field": field,
        "winner": winner,
        "summaries": summaries,
        "required_coverage": maximum_coverage,
    }


def end_to_end_match(
    direct: dict[str, float],
    reference: dict[str, float],
) -> bool:
    return (
        direct["wikitext2"] <= reference["wikitext2"] + 0.2
        and direct["c4"] <= reference["c4"] + 0.3
        and direct.get("cosine", 1.0) >= reference.get("cosine", 1.0) - 0.001
    )


def select_end_to_end_parameterization(
    metrics: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Select the finalist with best fully evaluated perplexity coverage.

    The geometric mean makes WikiText-2 and C4 comparable without allowing the
    larger numerical scale of either dataset to dominate. Candidates must have
    the maximum observed coverage, so a partially failed run cannot win merely
    because its easiest cell completed.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for metric in metrics:
        perplexity = float(metric["perplexity"])
        if perplexity > 0 and math.isfinite(perplexity):
            grouped[str(metric["parameterization"])].append(metric)
    if not grouped:
        raise ValueError("No finite end-to-end perplexities are available")

    maximum_coverage = max(len(rows) for rows in grouped.values())
    summaries = {}
    for parameterization, rows in grouped.items():
        log_mean = mean(math.log(float(row["perplexity"])) for row in rows)
        summaries[parameterization] = {
            "geometric_mean_perplexity": math.exp(log_mean),
            "coverage": len(rows),
            "datasets": sorted({str(row["dataset"]) for row in rows}),
            "ratios": sorted({float(row["ratio"]) for row in rows}),
        }

    eligible = {
        name: summary
        for name, summary in summaries.items()
        if summary["coverage"] == maximum_coverage
    }
    winner = min(
        eligible,
        key=lambda name: (
            eligible[name]["geometric_mean_perplexity"],
            SIMPLICITY_ORDER.index(name) if name in SIMPLICITY_ORDER else 999,
        ),
    )
    return {
        "rule_version": RULE_VERSION,
        "winner": winner,
        "summaries": summaries,
        "required_coverage": maximum_coverage,
        "metric": "geometric_mean_perplexity",
    }
