"""Focused AfterMath refinement-context-length ablation."""

from __future__ import annotations

import csv
import json
import shutil
import tomllib
from pathlib import Path
from typing import Any

from aftermath_kv.campaign.engine import (
    CampaignInterrupted,
    CampaignRunner,
    FatalCampaignError,
    _json_hash,
)
from aftermath_kv.campaign.focused import _metric
from aftermath_kv.campaign.longbench import _eval_task
from aftermath_kv.campaign.state import CampaignState


def _settings(runner: CampaignRunner) -> tuple[tuple[int, ...], int, tuple[str, ...], float]:
    with runner.config.source_path.open("rb") as handle:
        values = tomllib.load(handle).get("refinement_length", {})
    lengths = tuple(int(value) for value in values.get("lengths", (2048, 4096, 8192)))
    token_budget = int(values.get("update_token_budget", 524288))
    tasks = tuple(
        str(value)
        for value in values.get(
            "longbench_tasks", ("longbench_hotpotqa", "longbench_narrativeqa")
        )
    )
    ratio = float(values.get("target_ratio", 0.7))
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("Refinement lengths must be positive")
    if token_budget < max(lengths):
        raise ValueError("update_token_budget must cover at least one longest sequence")
    if len(tasks) != 2 or any(not task.startswith("longbench_") for task in tasks):
        raise ValueError("Exactly two longbench_tasks are required")
    return lengths, token_budget, tasks, ratio


def _longbench_score(path: Path, task: str) -> float | None:
    if not path.is_file():
        return None
    metric = json.loads(path.read_text()).get("lm_eval", {}).get(task, {})
    value = metric.get("score,none")
    return None if value is None else float(value)


def _write_report(
    runner: CampaignRunner,
    variants: tuple[tuple[str, int | None, int | None, bool], ...],
    tasks: tuple[str, ...],
    ratio: float,
    state: CampaignState,
) -> None:
    rows: list[dict[str, Any]] = []
    for label, length, samples, _refined in variants:
        name = f"{label}-seed_2"
        result_root = (
            runner.root
            / "experiments"
            / name
            / "palu"
            / "results"
            / f"target_kv_ratio_{ratio}"
        )
        wikitext, achieved = _metric(result_root / "results_wikitext2.json", "wikitext2")
        mmlu, _ = _metric(result_root / "results_mmlu.json", "mmlu")
        task_id = runner._pipeline_task(
            runner.root / "generated_configs" / f"{name}.toml",
            stage="refinement_length_build",
            name=name,
            expected_hours=1,
            priority=20,
        ).task_id
        row: dict[str, Any] = {
            "model": runner._experiment("primary").model.model_id,
            "method": label,
            "refinement_length": length,
            "update_samples": samples,
            "update_token_budget": None if length is None else length * int(samples or 0),
            "requested_ratio": ratio,
            "achieved_ratio": achieved,
            "wikitext2": wikitext,
            "mmlu": mmlu,
            "pipeline_status": state.status(task_id),
            "pipeline_seconds": (
                float(state.task(task_id).get("elapsed_seconds") or 0.0)
                if state.task(task_id) is not None
                else None
            ),
        }
        for task in tasks:
            path = runner.root / "reports" / label / task / f"results_{task}.json"
            row[task] = _longbench_score(path, task)
        rows.append(row)
    reports = runner.root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fields = tuple(rows[0])
    with (reports / "refinement_length_ablation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_refinement_length_campaign(
    runner: CampaignRunner, *, dry_run: bool = False, resume_after_code_change: bool = False
) -> None:
    lengths, token_budget, longbench_tasks, ratio = _settings(runner)
    experiment = runner._experiment("primary")
    if experiment.update is None:
        raise FatalCampaignError("Refinement-length campaign requires an [update] dataset")
    if tuple(runner.config.validation.target_ratios) != (ratio,):
        raise FatalCampaignError("validation.target_ratios must contain only target_ratio")
    variants = (("palu", None, None, False),) + tuple(
        (f"palu_plus_plus_{length // 1024}k", length, token_budget // length, True)
        for length in lengths
    )
    if dry_run:
        print(json.dumps({
            "campaign": runner.config.name,
            "model": experiment.model.model_id,
            "target_ratio": ratio,
            "variants": [
                {"method": label, "refinement_length": length, "update_samples": samples}
                for label, length, samples, _ in variants
            ],
            "standard_tasks": ["mmlu", "wikitext2"],
            "longbench_tasks": list(longbench_tasks),
            "pipeline_tasks": len(variants),
            "longbench_evaluation_tasks": len(variants) * len(longbench_tasks),
        }, indent=2, sort_keys=True))
        return

    runner.root.mkdir(parents=True, exist_ok=True)
    runner._install_signal_handlers()
    state = CampaignState(runner.root / "campaign.sqlite3")
    try:
        preflight = runner._preflight()
        settings = [lengths, token_budget, longbench_tasks, ratio]
        config_hash = _json_hash({"campaign": runner.config.to_dict(), "study": settings})
        if state.get_metadata("config_hash") not in {None, config_hash}:
            raise FatalCampaignError("Refinement-length campaign configuration changed")
        old_commit, commit = state.source_identity(), preflight["source_sha256"]
        if old_commit not in {None, commit} and not resume_after_code_change:
            raise FatalCampaignError(
                "Package source changed; pass --resume-after-code-change after review"
            )
        state.set_metadata("config_hash", config_hash)
        state.set_metadata("source_sha256", commit)
        state.set_metadata("preflight", preflight)
        state.recover_running()
        runner._snapshot(state, "running")

        for label, length, samples, refined in variants:
            name = f"{label}-seed_2"
            config_path = runner._generated_config(
                experiment,
                name=name,
                method="palu",
                parameterization="unused",
                initialization="activation_svd",
                learning_rate=0.0,
                loss="layer_normalized",
                ratios=(ratio,),
                ranks=runner.config.validation.candidate_ranks,
                seed=2,
                samples=experiment.calibration.num_samples,
                sequence_length=experiment.calibration.sequence_length,
                group_size=4,
                evaluation_tasks=("mmlu", "wikitext2"),
                evaluation_max_length=2048,
                palu_search="fisher_uniform",
                palu_decoder_finetune=refined,
                palu_finetune_steps=runner.config.refinement.steps,
                palu_finetune_learning_rate=runner.config.refinement.learning_rate,
                palu_finetune_batch_size=runner.config.refinement.batch_size,
                palu_finetune_weight_decay=runner.config.refinement.weight_decay,
                palu_gradient_clip=runner.config.refinement.gradient_clip,
                update_samples=samples,
                update_sequence_length=length,
            )
            pipeline = runner._pipeline_task(
                config_path,
                stage="refinement_length_build",
                name=name,
                expected_hours=120 if "32b" in experiment.model.model_id.lower() else 48,
                priority=20,
            )
            runner._run_tasks(state, (pipeline,))
            if state.status(pipeline.task_id) == "succeeded" and refined:
                method_state = runner.root / "experiments" / name / "palu" / "state"
                destination = runner.root / "reports" / "finetune" / label
                destination.mkdir(parents=True, exist_ok=True)
                for metrics in method_state.glob("finetune_*.jsonl"):
                    shutil.copy2(metrics, destination / metrics.name)
            evals = tuple(
                _eval_task(
                    runner,
                    label=label,
                    name=name,
                    method="palu",
                    ratio=ratio,
                    task_name=task,
                    max_length=32768,
                    dependency=pipeline.task_id,
                )
                for task in longbench_tasks
            )
            runner._run_tasks(state, evals)
            if all(state.status(task.task_id) == "succeeded" for task in evals):
                method_root = runner.root / "experiments" / name / "palu"
                for child in ("models", "state"):
                    path = method_root / child
                    if path.is_dir():
                        shutil.rmtree(path)
            _write_report(runner, variants, longbench_tasks, ratio, state)
            runner._snapshot(state, "running")

        summary = state.summary()
        failures = sum(summary.get(key, 0) for key in ("failed_recoverable", "failed_fatal"))
        skipped = sum(summary.get(key, 0) for key in ("skipped_gate", "skipped_budget"))
        (runner.root / "reports" / "CAMPAIGN_FINISHED").touch()
        runner._snapshot(state, "complete" if failures + skipped == 0 else "complete_with_failures")
    except CampaignInterrupted:
        runner._snapshot(state, "interrupted")
    except Exception:
        runner._snapshot(state, "failed")
        raise
    finally:
        state.close()
