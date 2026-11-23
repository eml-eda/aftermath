"""Controlled Direct-QR and PALU objective/allocation experiment."""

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

PALU_VARIANTS = (
    ("palu_fisher", "fisher_uniform", False),
    ("palu_fisher_finetuned", "fisher_uniform", True),
    ("palu_uniform", "uniform", False),
    ("palu_uniform_finetuned", "uniform", True),
)


def _write_reports(root: Path, rows: list[dict[str, Any]]) -> None:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fields = (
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
    with (reports / "hybrid_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), float(row["requested_ratio"]))].append(row)
    summary_fields = (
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
    with (reports / "hybrid_comparison_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)


def run_hybrid_comparison(
    runner: CampaignRunner,
    *,
    dry_run: bool = False,
    resume_after_code_change: bool = False,
) -> None:
    """Run the bounded PALU factorization/allocation/objective comparison."""
    ratios = runner.config.validation.target_ratios
    seeds = runner.config.validation.final_seeds
    if dry_run:
        print(
            json.dumps(
                {
                    "campaign": runner.config.name,
                    "methods": [
                        "baseline",
                        "direct_qr",
                        *(variant[0] for variant in PALU_VARIANTS),
                    ],
                    "seeds": seeds,
                    "target_ratios": ratios,
                    "pipeline_tasks": len(seeds) * (1 + len(PALU_VARIANTS)) + 1,
                    "expected_result_rows": len(seeds) * (1 + len(PALU_VARIANTS)) * len(ratios) + 1,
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
            raise FatalCampaignError("Hybrid campaign configuration changed since its first run")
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
        specifications = []
        for seed in seeds:
            specifications.append(
                (
                    f"direct_qr-seed_{seed}",
                    "learned_qr",
                    "direct_qr",
                    "direct_qr",
                    "fisher_uniform",
                    False,
                    seed,
                )
            )
            for label, search, finetuned in PALU_VARIANTS:
                specifications.append(
                    (
                        f"{label}-seed_{seed}",
                        "palu",
                        label,
                        "unused",
                        search,
                        finetuned,
                        seed,
                    )
                )
        specifications.append(
            ("baseline-seed_2", "baseline", "baseline", "unused", "uniform", False, 2)
        )

        comparison_rows = []
        for name, method, label, parameterization, search, finetuned, seed in specifications:
            config_path = runner._generated_config(
                primary,
                name=name,
                method=method,
                parameterization=parameterization,
                initialization="activation_svd",
                learning_rate=0.005,
                loss="layer_normalized",
                ratios=ratios,
                ranks=runner.config.validation.candidate_ranks,
                seed=seed,
                samples=128,
                sequence_length=1024,
                group_size=4 if method == "palu" else 1,
                evaluation_tasks=("hellaswag", "mmlu", "wikitext2", "c4"),
                palu_search=search,
                palu_decoder_finetune=finetuned,
                palu_finetune_steps=50,
                palu_finetune_learning_rate=3e-4,
            )
            expected_hours = (
                2 if method == "baseline" else (6 if finetuned else (3 if method == "palu" else 5))
            )
            task = runner._pipeline_task(
                config_path,
                stage="hybrid_comparison",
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
                experiment = runner.root / "experiments" / name
                method_state = experiment / method / "state"
                if finetuned and method_state.is_dir():
                    destination = runner.root / "reports" / "finetune" / name
                    destination.mkdir(parents=True, exist_ok=True)
                    for metrics in method_state.glob("finetune_*.jsonl"):
                        shutil.copy2(metrics, destination / metrics.name)
                for method_dir in ("learned_qr", "palu"):
                    for child in ("models", "state"):
                        path = experiment / method_dir / child
                        if path.is_dir():
                            shutil.rmtree(path)
            runner._snapshot(state, "running")

        _write_reports(runner.root, comparison_rows)
        expected_rows = len(seeds) * (1 + len(PALU_VARIANTS)) * len(ratios) + 1
        if len(comparison_rows) != expected_rows:
            raise FatalCampaignError(
                f"Hybrid comparison has {len(comparison_rows)} complete rows; expected {expected_rows}"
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
