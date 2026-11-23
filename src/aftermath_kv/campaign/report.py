"""Human- and machine-readable campaign reporting."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from aftermath_kv.campaign.decisions import completed_training_metrics


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _artifact_training_metrics(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("training_metrics.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "training_complete":
                rows.append({**event, "source": str(path.relative_to(root))})
    return rows


def _task_rows(tasks: list[dict[str, Any]], stage: str) -> list[dict[str, Any]]:
    rows = []
    for task in tasks:
        if task["stage"] != stage:
            continue
        spec = json.loads(task["spec_json"])
        rows.append(
            {
                "task_id": task["task_id"],
                "name": task["name"],
                "status": task["status"],
                "elapsed_seconds": task.get("elapsed_seconds"),
                "attempts": task["attempts"],
                **spec.get("metadata", {}),
            }
        )
    return rows


def _json_result_rows(root: Path, filename: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob(filename)):
        payload = json.loads(path.read_text())
        values = payload if isinstance(payload, list) else [payload]
        for value in values:
            rows.append(
                {
                    **value,
                    "source": str(path.relative_to(root)),
                }
            )
    return rows


def write_report(root: Path, state: Any, *, status: str) -> Path:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    tasks = state.tasks()
    metrics = completed_training_metrics(tasks)
    metrics.extend(_artifact_training_metrics(root))
    decisions = state.decisions()
    end_to_end_rows = []
    grouping_rows = []
    for decision in decisions:
        payload = json.loads(decision["payload_json"])
        if decision["stage"] == "qwen3_8b_end_to_end":
            end_to_end_rows.extend(payload.get("measurements", []))
        elif decision["stage"] == "head_grouping":
            grouping_rows.extend(payload.get("measurements", []))

    failures = [
        {
            "task_id": row["task_id"],
            "stage": row["stage"],
            "name": row["name"],
            "status": row["status"],
            "attempts": row["attempts"],
            "message": row.get("message"),
        }
        for row in tasks
        if str(row["status"]).startswith("failed")
    ]
    _write_csv(
        reports / "parameterization_ablation.csv",
        [row for row in metrics if row.get("stage") == "screening"],
    )
    _write_csv(reports / "end_to_end_parameterization.csv", end_to_end_rows)
    _write_csv(
        reports / "initialization_ablation.csv",
        [row for row in metrics if row.get("stage") == "initialization"],
    )
    _write_csv(
        reports / "qwen3_32b_stability.csv",
        [row for row in metrics if row.get("stage") == "qwen3_32b_optional"],
    )
    _write_csv(reports / "training_cost_and_complexity.csv", metrics)
    _write_csv(
        reports / "head_grouping_ablation.csv",
        grouping_rows or _task_rows(tasks, "grouping"),
    )
    allocation_root = root / "tasks" / "rank_allocation"
    _write_csv(
        reports / "rank_allocation_ablation.csv",
        _json_result_rows(allocation_root, "target_kv_ratio_*.json")
        if allocation_root.exists()
        else [],
    )
    _write_csv(
        reports / "quantization_outliers.csv",
        _json_result_rows(root, "quantization_results.json"),
    )
    _write_csv(reports / "failures.csv", failures)
    decision_rows = [
        {
            "decision_id": row["decision_id"],
            "created_at": row["created_at"],
            "stage": row["stage"],
            "rule_version": row["rule_version"],
            "payload": row["payload_json"],
        }
        for row in decisions
    ]
    _write_csv(reports / "decision_log.csv", decision_rows)

    latest_decision = json.loads(decisions[-1]["payload_json"]) if decisions else {}
    summary = state.summary()
    lines = [
        "# AfterMath research campaign",
        "",
        f"Status: `{status}`",
        "",
        "## Task summary",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in sorted(summary.items()))
    lines.extend(("", "## Latest decision", "", "```json"))
    lines.append(json.dumps(latest_decision, indent=2, sort_keys=True))
    lines.extend(("```", "", "## Outputs", ""))
    lines.extend(
        (
            "- `parameterization_ablation.csv`",
            "- `end_to_end_parameterization.csv`",
            "- `initialization_ablation.csv`",
            "- `head_grouping_ablation.csv`",
            "- `rank_allocation_ablation.csv`",
            "- `qwen3_32b_stability.csv`",
            "- `training_cost_and_complexity.csv`",
            "- `quantization_outliers.csv`",
            "- `decision_log.csv`",
            "- `failures.csv`",
            "- Raw task logs under `../tasks/`",
        )
    )
    readme = reports / "README.md"
    readme.write_text("\n".join(lines) + "\n")

    body = html.escape(readme.read_text())
    (reports / "campaign_summary.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>LearnedQR campaign</title><pre>{body}</pre>\n"
    )
    marker = {
        "complete": "CAMPAIGN_COMPLETE",
        "budget_exhausted": "CAMPAIGN_BUDGET_EXHAUSTED",
        "failed": "CAMPAIGN_FAILED",
        "interrupted": "CAMPAIGN_INTERRUPTED",
    }.get(status, "CAMPAIGN_PARTIAL")
    for stale_marker in reports.glob("CAMPAIGN_*"):
        stale_marker.unlink()
    (reports / marker).write_text(status + "\n")
    return readme
