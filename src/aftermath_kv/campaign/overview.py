"""Four-method, single-model KV-cache compression comparison campaign."""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from aftermath_kv.campaign.engine import (
    CampaignInterrupted,
    CampaignRunner,
    FatalCampaignError,
    _json_hash,
)
from aftermath_kv.campaign.focused import _result_rows
from aftermath_kv.campaign.state import CampaignState

EIGEN_METHOD = ("eigen", "eigen", "unused", "activation_svd", 0.0, False)

OVERVIEW_METHODS = (
    ("mlp_qr", "learned_qr", "mlp_qr", "random_orthogonal", 0.005, False),
    ("direct_qr", "learned_qr", "direct_qr", "activation_svd", 0.005, False),
    ("palu", "palu", "unused", "activation_svd", 0.0, False),
    ("aftermath", "palu", "unused", "activation_svd", 0.0, True),
)


def _write_reports(root: Path, model: str, rows: list[dict[str, Any]]) -> None:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fields = (
        "model",
        "method",
        "seed",
        "requested_ratio",
        "achieved_ratio",
        "wikitext2",
        "c4",
        "hellaswag",
        "mmlu",
        "pipeline_seconds",
    )
    normalized = [{"model": model, **row} for row in rows]
    with (reports / "method_overview.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(normalized)

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in normalized:
        grouped[(str(row["method"]), float(row["requested_ratio"]))].append(row)
    summary_fields = (
        "model",
        "method",
        "requested_ratio",
        "num_seeds",
        "achieved_ratio_mean",
        "wikitext2_mean",
        "wikitext2_std",
        "c4_mean",
        "c4_std",
        "hellaswag_mean",
        "hellaswag_std",
        "mmlu_mean",
        "mmlu_std",
        "pipeline_seconds_mean",
    )
    summaries = []
    for (method, ratio), measurements in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "model": model,
            "method": method,
            "requested_ratio": ratio,
            "num_seeds": len(measurements),
            "achieved_ratio_mean": mean(float(row["achieved_ratio"]) for row in measurements),
            "pipeline_seconds_mean": mean(float(row["pipeline_seconds"]) for row in measurements),
        }
        for metric in ("wikitext2", "c4", "hellaswag", "mmlu"):
            values = [float(row[metric]) for row in measurements]
            summary[f"{metric}_mean"] = mean(values)
            summary[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    with (reports / "method_overview_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)


def run_method_overview(
    runner: CampaignRunner,
    *,
    dry_run: bool = False,
    resume_after_code_change: bool = False,
    methods=OVERVIEW_METHODS,
    include_baseline: bool = True,
) -> None:
    """Run the four requested methods on one model with durable task state."""
    ratios = runner.config.validation.target_ratios
    seeds = runner.config.validation.final_seeds
    primary_model = runner.config.model("primary")
    if primary_model is None:
        raise FatalCampaignError("Overview campaign requires a primary model")
    model_name = primary_model.name
    expected_rows = len(seeds) * len(methods) * len(ratios) + int(include_baseline)
    if dry_run:
        print(
            json.dumps(
                {
                    "campaign": runner.config.name,
                    "model": model_name,
                    "methods": [variant[0] for variant in methods],
                    "seeds": seeds,
                    "target_ratios": ratios,
                    "pipeline_tasks": len(seeds) * len(methods) + int(include_baseline),
                    "expected_result_rows": expected_rows,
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
            raise FatalCampaignError("Overview campaign configuration changed since its first run")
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

        experiment = runner._experiment("primary")
        specifications = []
        for seed in seeds:
            for label, method, parameterization, initialization, rate, refined in methods:
                specifications.append(
                    (
                        f"{label}-seed_{seed}",
                        label,
                        method,
                        parameterization,
                        initialization,
                        rate,
                        refined,
                        seed,
                    )
                )
        if include_baseline:
            specifications.append(
                (
                    "baseline-seed_2",
                    "baseline",
                    "baseline",
                    "unused",
                    "random_orthogonal",
                    0.0,
                    False,
                    2,
                )
            )

        comparison_rows = []
        for (
            name,
            label,
            method,
            parameterization,
            initialization,
            rate,
            refined,
            seed,
        ) in specifications:
            config_path = runner._generated_config(
                experiment,
                name=name,
                method=method,
                parameterization=parameterization,
                initialization=initialization,
                learning_rate=rate,
                loss="layer_normalized",
                ratios=ratios,
                ranks=runner.config.validation.candidate_ranks,
                seed=seed,
                samples=experiment.calibration.num_samples,
                sequence_length=experiment.calibration.sequence_length,
                group_size=(5 if "phi" in model_name.lower() else 4) if method in {"palu", "recalkv"} else 1,
                evaluation_tasks=("hellaswag", "mmlu", "wikitext2", "c4"),
                palu_search="fisher_uniform",
                palu_decoder_finetune=refined,
                palu_finetune_steps=runner.config.refinement.steps,
                palu_finetune_learning_rate=runner.config.refinement.learning_rate,
                palu_finetune_batch_size=runner.config.refinement.batch_size,
                palu_finetune_weight_decay=runner.config.refinement.weight_decay,
                palu_gradient_clip=runner.config.refinement.gradient_clip,
            )
            if method == "baseline":
                expected_hours = 2
            elif method == "eigen":
                expected_hours = 12
            elif method == "learned_qr":
                expected_hours = 24 if "32b" in model_name else 8
            elif method == "matryoshka_kv":
                expected_hours = 36 if "32b" in model_name else 12
            elif method == "recalkv":
                expected_hours = 12 if "32b" in model_name else 5
            elif refined:
                expected_hours = 16 if "32b" in model_name else 6
            else:
                expected_hours = 10 if "32b" in model_name else 4
            task = runner._pipeline_task(
                config_path,
                stage="method_overview",
                name=name,
                expected_hours=expected_hours,
                priority=40,
            )
            runner._run_tasks(state, (task,))
            if state.status(task.task_id) == "succeeded":
                new_rows = _result_rows(runner.root, name, method, seed, label=label)
                elapsed = float(state.task(task.task_id).get("elapsed_seconds") or 0)
                for row in new_rows:
                    row["pipeline_seconds"] = elapsed
                comparison_rows.extend(new_rows)
                method_state = runner.root / "experiments" / name / method / "state"
                if refined and method_state.is_dir():
                    destination = runner.root / "reports" / "finetune" / name
                    destination.mkdir(parents=True, exist_ok=True)
                    for metrics in method_state.glob("finetune_*.jsonl"):
                        shutil.copy2(metrics, destination / metrics.name)
                for method_dir in ("learned_qr", "palu", "matryoshka_kv", "recalkv"):
                    for child in ("models", "state"):
                        path = runner.root / "experiments" / name / method_dir / child
                        if path.is_dir():
                            shutil.rmtree(path)
            runner._snapshot(state, "running")

        _write_reports(runner.root, model_name, comparison_rows)
        if len(comparison_rows) != expected_rows:
            raise FatalCampaignError(
                f"Method overview has {len(comparison_rows)} complete rows; expected {expected_rows}"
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
