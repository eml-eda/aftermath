"""Focused direct-QR, MLP-QR, and Palu comparison campaign."""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from aftermath_kv.campaign.decisions import RULE_VERSION, completed_training_metrics
from aftermath_kv.campaign.engine import (
    CampaignInterrupted,
    CampaignRunner,
    FatalCampaignError,
    _json_hash,
)
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import local_training_task


def _select_direct_configuration(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Select a fully covered initialization/LR pair by mean local loss."""
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in metrics:
        if math.isfinite(float(row["best_loss"])):
            grouped[(str(row["initialization"]), float(row["learning_rate"]))].append(row)
    if not grouped:
        raise FatalCampaignError("Direct-QR tuning produced no finite measurements")
    coverage = max(len(rows) for rows in grouped.values())
    summaries = {
        key: {
            "coverage": len(rows),
            "mean_loss": mean(float(row["best_loss"]) for row in rows),
            "mean_seconds": mean(float(row["elapsed_seconds"]) for row in rows),
            "maximum_condition": max(float(row["condition_number"]) for row in rows),
        }
        for key, rows in grouped.items()
    }
    eligible = {key: value for key, value in summaries.items() if value["coverage"] == coverage}
    winner = min(eligible, key=lambda key: (eligible[key]["mean_loss"], key[1], key[0]))
    return {
        "rule_version": RULE_VERSION,
        "initialization": winner[0],
        "learning_rate": winner[1],
        "required_coverage": coverage,
        "summaries": {
            f"{initialization}|{learning_rate:g}": summary
            for (initialization, learning_rate), summary in summaries.items()
        },
    }


def _metric(path: Path, dataset: str) -> tuple[float | None, float | None]:
    if not path.is_file():
        return None, None
    payload = json.loads(path.read_text())
    if dataset in {"wikitext2", "c4"}:
        value = payload.get("ppl", {}).get(dataset)
    else:
        value = payload.get("lm_eval", {}).get(dataset, {}).get("acc,none")
    ratio = payload.get("compression", {}).get("ratio")
    return (None if value is None else float(value), None if ratio is None else float(ratio))


def _result_rows(
    root: Path,
    name: str,
    method: str,
    seed: int,
    *,
    label: str | None = None,
) -> list[dict[str, Any]]:
    results = root / "experiments" / name / method / "results"
    variants = [results] if method == "baseline" else sorted(results.glob("target_kv_ratio_*"))
    rows = []
    for variant in variants:
        requested = 1.0 if method == "baseline" else float(variant.name.rsplit("_", 1)[-1])
        values: dict[str, float | None] = {}
        achieved = None
        for dataset in ("wikitext2", "c4", "hellaswag", "mmlu"):
            value, ratio = _metric(variant / f"results_{dataset}.json", dataset)
            values[dataset] = value
            if ratio is not None:
                achieved = ratio
        if all(value is not None for value in values.values()) and achieved is not None:
            row_label = label or (method if method != "learned_qr" else name.split("-seed_", 1)[0])
            rows.append(
                {
                    "method": row_label,
                    "seed": seed,
                    "requested_ratio": requested,
                    "achieved_ratio": achieved,
                    **values,
                }
            )
    return rows


def _write_reports(
    root: Path,
    tuning: list[dict[str, Any]],
    decision: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    tuning_fields = sorted({key for row in tuning for key in row})
    with (reports / "direct_qr_tuning.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuning_fields)
        writer.writeheader()
        writer.writerows(tuning)
    result_fields = [
        "method",
        "seed",
        "requested_ratio",
        "achieved_ratio",
        "wikitext2",
        "c4",
        "hellaswag",
        "mmlu",
        "pipeline_seconds",
    ]
    with (reports / "method_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result_fields)
        writer.writeheader()
        writer.writerows(rows)
    (reports / "direct_qr_selection.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n"
    )


def run_focused_comparison(
    runner: CampaignRunner,
    *,
    dry_run: bool = False,
    resume_after_code_change: bool = False,
) -> None:
    """Tune direct QR, then compare baseline, MLP QR, direct QR, and Palu."""
    screen = runner.config.screening
    rates = runner.config.optimization.learning_rates
    initializations = screen.initializations
    if dry_run:
        print(
            json.dumps(
                {
                    "campaign": runner.config.name,
                    "direct_qr_tuning_tasks": (
                        len(screen.layers) * len(screen.ranks) * len(rates) * len(initializations)
                    ),
                    "initializations": initializations,
                    "learning_rates": rates,
                    "comparison_methods": ["baseline", "mlp_qr", "direct_qr", "palu"],
                    "final_seeds": runner.config.validation.final_seeds,
                    "target_ratios": runner.config.validation.target_ratios,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    runner.root.mkdir(parents=True, exist_ok=True)
    runner._install_signal_handlers()
    state = CampaignState(runner.root / "campaign.sqlite3")
    try:
        preflight = runner._preflight()
        config_hash = _json_hash(runner.config.to_dict())
        previous_hash = state.get_metadata("config_hash")
        if previous_hash not in {None, config_hash}:
            raise FatalCampaignError("Focused campaign configuration changed since its first run")
        previous_commit = state.source_identity()
        current_commit = preflight["source_sha256"]
        if previous_commit not in {None, current_commit} and not resume_after_code_change:
            raise FatalCampaignError(
                "Package source changed; pass --resume-after-code-change only after reviewing the update"
            )
        if previous_commit not in {None, current_commit}:
            history = state.get_metadata("source_sha256_history", [previous_commit])
            if history[-1] != current_commit:
                history.append(current_commit)
            state.set_metadata("source_sha256_history", history)
        state.set_metadata("config_hash", config_hash)
        state.set_metadata("source_sha256", current_commit)
        state.set_metadata("preflight", preflight)
        state.recover_running()
        runner._snapshot(state, "running")

        primary = runner._experiment("primary")
        tuning_tasks = [
            local_training_task(
                runner.repo_root,
                primary,
                runner.root,
                stage="direct_qr_tuning",
                label="direct_qr",
                layer=layer,
                rank=rank,
                seed=2,
                samples=screen.calibration_samples,
                sequence_length=screen.sequence_length,
                max_steps=runner.config.optimization.short_steps,
                initialization=initialization,
                learning_rate=learning_rate,
                loss="layer_normalized",
                priority=10,
            )
            for initialization in initializations
            for learning_rate in rates
            for layer in screen.layers
            for rank in screen.ranks
        ]
        runner._run_tasks(state, tuning_tasks)
        tuning = completed_training_metrics(state.tasks(stage="direct_qr_tuning"))
        decision = _select_direct_configuration(tuning)
        expected_coverage = len(screen.layers) * len(screen.ranks)
        if decision["required_coverage"] != expected_coverage:
            raise FatalCampaignError(
                "Direct-QR tuning has incomplete LR/initialization coverage: "
                f"{decision['required_coverage']} of {expected_coverage} cells"
            )
        state.record_decision("direct_qr_tuning", RULE_VERSION, decision)

        ratios = runner.config.validation.target_ratios
        seeds = runner.config.validation.final_seeds
        specifications = []
        for seed in seeds:
            specifications.extend(
                (
                    (
                        f"mlp_qr-seed_{seed}",
                        "learned_qr",
                        "mlp_qr",
                        "random_orthogonal",
                        0.005,
                        1,
                        seed,
                    ),
                    (
                        f"direct_qr-seed_{seed}",
                        "learned_qr",
                        "direct_qr",
                        str(decision["initialization"]),
                        float(decision["learning_rate"]),
                        1,
                        seed,
                    ),
                    (
                        f"palu-seed_{seed}",
                        "palu",
                        "palu",
                        "random_orthogonal",
                        0.0,
                        4,
                        seed,
                    ),
                )
            )
        specifications.append(
            ("baseline-seed_2", "baseline", "baseline", "random_orthogonal", 0.0, 1, 2)
        )

        comparison_rows = []
        for (
            name,
            method,
            parameterization,
            initialization,
            learning_rate,
            group_size,
            seed,
        ) in specifications:
            config_path = runner._generated_config(
                primary,
                name=name,
                method=method,
                parameterization=parameterization,
                initialization=initialization,
                learning_rate=learning_rate,
                loss="layer_normalized",
                ratios=ratios,
                ranks=runner.config.validation.candidate_ranks,
                seed=seed,
                samples=128,
                sequence_length=1024,
                group_size=group_size,
                evaluation_tasks=("hellaswag", "mmlu", "wikitext2", "c4"),
            )
            task = runner._pipeline_task(
                config_path,
                stage="method_comparison",
                name=name,
                expected_hours=18 if method == "learned_qr" else (8 if method == "palu" else 2),
                priority=40,
            )
            runner._run_tasks(state, (task,))
            if state.status(task.task_id) == "succeeded":
                new_rows = _result_rows(runner.root, name, method, seed)
                elapsed = float(state.task(task.task_id).get("elapsed_seconds") or 0)
                for row in new_rows:
                    row["pipeline_seconds"] = elapsed
                comparison_rows.extend(new_rows)
                experiment = runner.root / "experiments" / name
                for method_dir in ("learned_qr", "palu"):
                    for child in ("models", "state"):
                        path = experiment / method_dir / child
                        if path.is_dir():
                            shutil.rmtree(path)
            runner._snapshot(state, "running")

        _write_reports(runner.root, tuning, decision, comparison_rows)
        expected_rows = len(seeds) * 3 * len(ratios) + 1
        if len(comparison_rows) != expected_rows:
            raise FatalCampaignError(
                f"Method comparison has {len(comparison_rows)} complete rows; expected {expected_rows}"
            )
        runner._snapshot(state, "complete")
        (runner.root / "reports" / "CAMPAIGN_COMPLETE").touch()
    except CampaignInterrupted:
        runner._snapshot(state, "interrupted")
    except Exception:
        runner._snapshot(state, "failed")
        raise
    finally:
        state.close()
