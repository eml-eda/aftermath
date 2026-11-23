"""Resumable Phi-4 compression diagnosis with controlled local and end-to-end tests."""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from aftermath_kv.campaign.decisions import completed_training_metrics
from aftermath_kv.campaign.engine import CampaignInterrupted, CampaignRunner, _json_hash
from aftermath_kv.campaign.focused import _result_rows
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import local_training_task

PARAMETERIZATIONS = ("mlp_qr", "direct_qr")
PALU_VARIANTS = (
    ("palu_fisher", "fisher_uniform", False, (1.0, 0.9, 0.7)),
    ("palu_uniform", "uniform", False, (1.0, 0.9, 0.7)),
    ("aftermath_fisher", "fisher_uniform", True, (0.9, 0.7)),
    ("aftermath_uniform", "uniform", True, (0.9, 0.7)),
)
EVALUATION_TASKS = ("hellaswag", "mmlu", "wikitext2", "c4")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ("status",)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _screen_summary(
    rows: list[dict[str, Any]],
    *,
    learning_rates: tuple[float, ...],
    expected_cells: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["parameterization"]), float(row["learning_rate"]))].append(row)
    summary = []
    for parameterization in PARAMETERIZATIONS:
        for learning_rate in learning_rates:
            values = grouped.get((parameterization, learning_rate), [])
            finite = [row for row in values if math.isfinite(float(row["best_loss"]))]
            summary.append(
                {
                    "parameterization": parameterization,
                    "learning_rate": learning_rate,
                    "completed_cells": len(finite),
                    "expected_cells": expected_cells,
                    "mean_loss": mean(float(row["best_loss"]) for row in finite)
                    if finite
                    else math.inf,
                    "maximum_condition": max(
                        (float(row["condition_number"]) for row in finite), default=math.inf
                    ),
                    "mean_seconds": mean(float(row["elapsed_seconds"]) for row in finite)
                    if finite
                    else math.inf,
                }
            )
    winners = {}
    for parameterization in PARAMETERIZATIONS:
        candidates = [row for row in summary if row["parameterization"] == parameterization]
        eligible = [
            row for row in candidates if int(row["completed_cells"]) == expected_cells
        ]
        if eligible:
            winners[parameterization] = min(
                eligible, key=lambda row: (row["mean_loss"], row["learning_rate"])
            )
    return summary, winners


def _end_to_end_decision(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = next((row for row in rows if row["method"] == "baseline"), None)
    decision: dict[str, Any] = {"baseline_available": baseline is not None, "full_rank": {}}
    if baseline is None:
        return decision
    for method in ("palu_fisher", "palu_uniform"):
        row = next(
            (item for item in rows if item["method"] == method and item["requested_ratio"] == 1.0),
            None,
        )
        if row is None:
            decision["full_rank"][method] = {"passed": False, "reason": "missing"}
            continue
        passed = (
            float(row["wikitext2"]) <= float(baseline["wikitext2"]) + 0.05
            and float(row["c4"]) <= float(baseline["c4"]) + 0.10
            and float(row["hellaswag"]) >= float(baseline["hellaswag"]) - 0.001
            and float(row["mmlu"]) >= float(baseline["mmlu"]) - 0.001
        )
        decision["full_rank"][method] = {"passed": passed, "row": row}
    decisions = {}
    for ratio in (0.9, 0.7):
        candidates = [row for row in rows if row["method"] != "baseline" and row["requested_ratio"] == ratio]
        scored = []
        for row in candidates:
            score = (
                math.log(float(row["wikitext2"]) / float(baseline["wikitext2"]))
                + math.log(float(row["c4"]) / float(baseline["c4"]))
                + (float(baseline["hellaswag"]) - float(row["hellaswag"]))
                / max(float(baseline["hellaswag"]), 1e-12)
                + (float(baseline["mmlu"]) - float(row["mmlu"]))
                / max(float(baseline["mmlu"]), 1e-12)
            )
            scored.append({"method": row["method"], "quality_loss": score})
        decisions[str(ratio)] = sorted(scored, key=lambda item: item["quality_loss"])
    decision["quality_ranking"] = decisions
    return decision


def _copy_palu_diagnostics(root: Path, name: str) -> None:
    experiment = root / "experiments" / name / "palu"
    destination = root / "reports" / "palu_diagnostics" / name
    destination.mkdir(parents=True, exist_ok=True)
    for model_config in sorted(experiment.glob("models/target_kv_ratio_*/palu_config.json")):
        shutil.copy2(model_config, destination / f"{model_config.parent.name}.json")
    state = experiment / "state"
    for metrics in sorted(state.glob("finetune_*.jsonl")):
        shutil.copy2(metrics, destination / metrics.name)


def run_phi_diagnostic_campaign(
    runner: CampaignRunner, *, dry_run: bool = False, resume_after_code_change: bool = False
) -> None:
    primary_experiment = runner._experiment("primary")
    if primary_experiment.model.family != "phi3":
        raise ValueError("Phi diagnostic campaign requires a phi3-family model")
    screen = runner.config.screening
    rates = runner.config.optimization.learning_rates
    seeds = runner.config.validation.final_seeds
    local_count = (
        len(PARAMETERIZATIONS) * len(rates) * len(screen.layers) * len(screen.ranks) * len(seeds)
    )
    if dry_run:
        print(
            json.dumps(
                {
                    "campaign": runner.config.name,
                    "model": primary_experiment.model.model_id,
                    "local_tasks": local_count,
                    "parameterizations": PARAMETERIZATIONS,
                    "learning_rates": rates,
                    "layers": screen.layers,
                    "ranks": screen.ranks,
                    "seeds": seeds,
                    "full_pipeline_tasks": 1 + len(PALU_VARIANTS) + len(PARAMETERIZATIONS),
                    "palu_variants": [item[0] for item in PALU_VARIANTS],
                    "expected_end_to_end_rows": (
                        1 + sum(len(item[3]) for item in PALU_VARIANTS)
                        + 2 * len(PARAMETERIZATIONS)
                    ),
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
            raise ValueError("Phi diagnostic configuration changed since its first run")
        previous_commit = state.source_identity()
        current_commit = preflight["source_sha256"]
        if previous_commit not in {None, current_commit} and not resume_after_code_change:
            raise ValueError("Package source changed; pass --resume-after-code-change after review")
        state.set_metadata("config_hash", config_hash)
        state.set_metadata("source_sha256", current_commit)
        state.set_metadata("preflight", preflight)
        state.recover_running()
        runner._snapshot(state, "running")
        primary = primary_experiment

        local_tasks = tuple(
            local_training_task(
                runner.repo_root,
                primary,
                runner.root,
                stage="phi_local_screen",
                label=parameterization,
                layer=layer,
                rank=rank,
                seed=seed,
                samples=screen.calibration_samples,
                sequence_length=screen.sequence_length,
                max_steps=screen.max_steps,
                initialization=("activation_svd" if parameterization == "direct_qr" else "random_orthogonal"),
                learning_rate=learning_rate,
                loss="layer_normalized",
                priority=10,
            )
            for parameterization in PARAMETERIZATIONS
            for learning_rate in rates
            for layer in screen.layers
            for rank in screen.ranks
            for seed in seeds
        )
        runner._run_tasks(state, local_tasks)
        local_rows = completed_training_metrics(state.tasks(stage="phi_local_screen"))
        local_summary, local_winners = _screen_summary(
            local_rows,
            learning_rates=rates,
            expected_cells=len(screen.layers) * len(screen.ranks) * len(seeds),
        )
        _write_csv(runner.root / "reports" / "local_screen.csv", local_rows)
        _write_csv(runner.root / "reports" / "local_screen_summary.csv", local_summary)
        (runner.root / "reports" / "local_winners.json").write_text(
            json.dumps(local_winners, indent=2, sort_keys=True) + "\n"
        )
        runner._snapshot(state, "running")

        specs = [
            (
                "baseline-seed_2", "baseline", "baseline", "uniform", False,
                (1.0,), "unused", "random_orthogonal", 0.0, 1,
            )
        ]
        specs.extend(
            (
                f"{label}-seed_2", "palu", label, search, refined, ratios,
                "unused", "activation_svd", 0.0, 5,
            )
            for label, search, refined, ratios in PALU_VARIANTS
        )
        for parameterization in PARAMETERIZATIONS:
            winner = local_winners.get(parameterization)
            if winner is not None:
                specs.append(
                    (
                        f"{parameterization}_best-seed_2", "learned_qr", parameterization,
                        "uniform", False, (0.9, 0.7), parameterization,
                        "activation_svd" if parameterization == "direct_qr" else "random_orthogonal",
                        float(winner["learning_rate"]), 1,
                    )
                )
        end_rows = []
        for (
            name, method, label, search, refined, ratios, parameterization,
            initialization, learning_rate, group_size,
        ) in specs:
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
                seed=2,
                samples=primary.calibration.num_samples,
                sequence_length=primary.calibration.sequence_length,
                group_size=group_size,
                evaluation_tasks=EVALUATION_TASKS,
                palu_search=search,
                palu_decoder_finetune=refined,
                palu_finetune_steps=runner.config.refinement.steps,
                palu_finetune_learning_rate=runner.config.refinement.learning_rate,
                palu_finetune_batch_size=runner.config.refinement.batch_size,
                palu_finetune_weight_decay=runner.config.refinement.weight_decay,
                palu_gradient_clip=runner.config.refinement.gradient_clip,
            )
            task = runner._pipeline_task(
                config_path,
                stage="phi_end_to_end",
                name=name,
                expected_hours=(
                    2 if method == "baseline" else 24 if method == "learned_qr"
                    else 18 if refined else 10
                ),
                priority=40,
            )
            runner._run_tasks(state, (task,))
            if state.status(task.task_id) == "succeeded":
                rows = _result_rows(runner.root, name, method, 2, label=label)
                elapsed = float(state.task(task.task_id).get("elapsed_seconds") or 0)
                for row in rows:
                    row["pipeline_seconds"] = elapsed
                end_rows.extend(rows)
                if method == "palu":
                    _copy_palu_diagnostics(runner.root, name)
                if runner.config.retention == "results_only":
                    experiment = runner.root / "experiments" / name
                    for method_dir in ("palu", "learned_qr"):
                        for child in ("models", "state"):
                            path = experiment / method_dir / child
                            if path.is_dir():
                                shutil.rmtree(path)
            runner._snapshot(state, "running")

        _write_csv(runner.root / "reports" / "end_to_end.csv", end_rows)
        decision = {
            "local_winners": local_winners,
            "end_to_end": _end_to_end_decision(end_rows),
            "completed_local_tasks": len(local_rows),
            "expected_local_tasks": local_count,
            "completed_end_to_end_rows": len(end_rows),
            "expected_end_to_end_rows": (
                1 + sum(len(item[3]) for item in PALU_VARIANTS)
                + 2 * len(local_winners)
            ),
        }
        (runner.root / "reports" / "decision.json").write_text(
            json.dumps(decision, indent=2, sort_keys=True) + "\n"
        )
        summary = state.summary()
        failures = summary.get("failed_recoverable", 0) + summary.get("failed_fatal", 0)
        status = "complete" if failures == 0 else "complete_with_failures"
        runner._snapshot(state, status)
        (runner.root / "reports" / "CAMPAIGN_FINISHED").touch()
        if failures == 0:
            (runner.root / "reports" / "CAMPAIGN_COMPLETE").touch()
    except CampaignInterrupted:
        runner._snapshot(state, "interrupted")
    except Exception:
        runner._snapshot(state, "failed")
        raise
    finally:
        state.close()
