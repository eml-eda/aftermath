"""Focused, task-resumable LongBench evaluation campaign."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tomllib
from pathlib import Path

from aftermath_kv.campaign.engine import (
    CampaignInterrupted,
    CampaignRunner,
    FatalCampaignError,
    _json_hash,
)
from aftermath_kv.campaign.matched_budget import PARTITIONS
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import TaskSpec, command_task

LONGBENCH_TASKS = (
    "longbench_narrativeqa",
    "longbench_qasper",
    "longbench_multifieldqa_en",
    "longbench_multifieldqa_zh",
    "longbench_hotpotqa",
    "longbench_2wikimqa",
    "longbench_musique",
    "longbench_dureader",
    "longbench_gov_report",
    "longbench_qmsum",
    "longbench_multi_news",
    "longbench_vcsum",
    "longbench_trec",
    "longbench_triviaqa",
    "longbench_samsum",
    "longbench_lsht",
    "longbench_passage_count",
    "longbench_passage_retrieval_en",
    "longbench_passage_retrieval_zh",
    "longbench_lcc",
    "longbench_repobench-p",
)


def _settings(runner: CampaignRunner) -> tuple[int, int, tuple[str, ...], bool, int, bool]:
    with runner.config.source_path.open("rb") as handle:
        values = tomllib.load(handle).get("longbench", {})
    seed = int(values.get("calibration_seed", 2))
    max_length = int(values.get("max_length", 32768))
    methods = tuple(str(item) for item in values.get("methods", ()))
    include_baseline = bool(values.get("include_baseline", not methods))
    default_group_size = 5 if runner._base_experiment("primary").model.family == "phi3" else 4
    head_group_size = int(values.get("head_group_size", default_group_size))
    explicit_group_size = "head_group_size" in values
    if max_length <= 0:
        raise ValueError("[longbench].max_length must be positive")
    if head_group_size <= 0:
        raise ValueError("[longbench].head_group_size must be positive")
    return seed, max_length, methods, include_baseline, head_group_size, explicit_group_size


def _model_dir(runner: CampaignRunner, name: str, method: str, ratio: float) -> str:
    if method == "baseline":
        return runner._experiment("primary").model.model_id
    return str(runner.root / "experiments" / name / method / "models" / f"target_kv_ratio_{ratio}")


def _eval_task(
    runner: CampaignRunner,
    *,
    label: str,
    name: str,
    method: str,
    ratio: float,
    task_name: str,
    max_length: int,
    dependency: str | None,
) -> TaskSpec:
    experiment = runner._experiment("primary")
    output = runner.root / "reports" / label / task_name
    command = [
        sys.executable,
        "-m", "aftermath_kv.evaluation.evaluate",
        "--model_path",
        _model_dir(runner, name, method, ratio),
        "--model_type",
        method,
        "--tasks",
        task_name,
        "--cache_dir",
        str(experiment.model.cache_dir),
        "--max_length",
        str(max_length),
        "--batch_size",
        "1",
        "--num_fewshot",
        "0",
        "--longbench_protocol",
        "palu",
        "--device",
        runner.config.device,
        "--output_path",
        str(output),
    ]
    if experiment.model.revision:
        command.extend(("--revision", experiment.model.revision))
    return command_task(
        name=f"{label}-{task_name}",
        stage="longbench_eval",
        command=command,
        repo_root=runner.repo_root,
        output_dir=runner.root / "tasks" / "longbench_eval" / label / task_name,
        dependencies=(dependency,) if dependency else (),
        expected_hours=12,
        priority=30,
        fatal=False,
        metadata={"kind": "longbench", "method": label, "task": task_name},
    )


def _write_summary(reports: Path) -> None:
    rows = []
    for path in sorted(reports.glob("*/*/results_longbench_*.json")):
        payload = json.loads(path.read_text())
        for task, metrics in payload.get("lm_eval", {}).items():
            score = metrics.get("score,none")
            if score is not None:
                rows.append({"method": path.parents[1].name, "task": task, "score": score})
    with (reports / "longbench_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "task", "score"))
        writer.writeheader()
        writer.writerows(rows)


def _tasks_succeeded(state: CampaignState, tasks: tuple[TaskSpec, ...]) -> bool:
    return all(state.status(task.task_id) == "succeeded" for task in tasks)


def _retain_models(runner: CampaignRunner, label: str, method_root: Path) -> None:
    models = method_root / "models"
    if runner.config.retention != "external_models" or not models.is_dir():
        return
    assert runner.config.checkpoint_root is not None
    destination = runner.config.checkpoint_root / runner.config.name / label
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(models, destination, dirs_exist_ok=True)
    (destination / "EXTERNAL_CHECKPOINT_COMPLETE").touch()


def run_longbench_campaign(
    runner: CampaignRunner, *, dry_run: bool = False, resume_after_code_change: bool = False
) -> None:
    methods, _ = PARTITIONS["all"]
    ratio = runner.config.validation.target_ratios[0]
    seed, max_length, selected, include_baseline, head_group_size, explicit_group_size = (
        _settings(runner)
    )
    by_id = {item[0]: item for item in methods}
    unknown = set(selected) - set(by_id) - {"baseline"}
    if unknown:
        raise FatalCampaignError(f"Unknown LongBench methods: {sorted(unknown)}")
    selected_methods = tuple(by_id[item] for item in selected if item != "baseline") if selected else methods
    baseline = (("baseline", "baseline", "unused", "random_orthogonal", 0.0, False),)
    variants = (*baseline, *selected_methods) if include_baseline or "baseline" in selected else selected_methods
    if len(runner.config.validation.target_ratios) != 1:
        raise FatalCampaignError("LongBench campaign requires exactly one target ratio")
    if dry_run:
        print(
            json.dumps(
                {
                    "campaign": runner.config.name,
                    "model": runner._experiment("primary").model.model_id,
                    "methods": [item[0] for item in variants],
                    "target_ratio": ratio,
                    "tasks": list(LONGBENCH_TASKS),
                    "max_length": max_length,
                    "calibration_seed": seed,
                    "head_group_size": head_group_size,
                    "build_tasks": sum(item[1] != "baseline" for item in variants),
                    "evaluation_tasks": len(variants) * len(LONGBENCH_TASKS),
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
        config_hash = _json_hash(
            {
                "campaign": runner.config.to_dict(),
                "longbench": [
                    seed, max_length, selected, include_baseline,
                    *([head_group_size] if explicit_group_size else []),
                ],
            }
        )
        if state.get_metadata("config_hash") not in {None, config_hash}:
            raise FatalCampaignError("LongBench campaign configuration changed")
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
        experiment = runner._experiment("primary")
        (runner.root / "reports").mkdir(parents=True, exist_ok=True)
        for marker in ("CAMPAIGN_COMPLETE", "CAMPAIGN_FINISHED"):
            (runner.root / "reports" / marker).unlink(missing_ok=True)
        for label, method, parameterization, initialization, rate, refined in variants:
            name = f"{label}-seed_{seed}"
            dependency = None
            if method != "baseline":
                config_path = runner._generated_config(
                    experiment,
                    name=name,
                    method=method,
                    parameterization=parameterization,
                    initialization=initialization,
                    learning_rate=rate,
                    loss="layer_normalized",
                    ratios=(ratio,),
                    ranks=runner.config.validation.candidate_ranks,
                    seed=seed,
                    samples=experiment.calibration.num_samples,
                    sequence_length=experiment.calibration.sequence_length,
                    group_size=head_group_size if method in {"palu", "recalkv"} else 1,
                    evaluation_tasks=(),
                    palu_search="fisher_uniform",
                    palu_decoder_finetune=refined,
                    palu_finetune_steps=runner.config.refinement.steps,
                    palu_finetune_learning_rate=runner.config.refinement.learning_rate,
                    palu_finetune_batch_size=runner.config.refinement.batch_size,
                    palu_finetune_weight_decay=runner.config.refinement.weight_decay,
                    palu_gradient_clip=runner.config.refinement.gradient_clip,
                    pipeline_stages=("fit", "select", "build"),
                )
                build = runner._pipeline_task(
                    config_path,
                    stage="longbench_build",
                    name=name,
                    expected_hours=72,
                    priority=20,
                )
                runner._run_tasks(state, (build,))
                dependency = build.task_id
                if state.status(build.task_id) == "succeeded":
                    method_root = runner.root / "experiments" / name / method
                    _retain_models(runner, label, method_root)
            evals = tuple(
                _eval_task(
                    runner,
                    label=label,
                    name=name,
                    method=method,
                    ratio=ratio,
                    task_name=task_name,
                    max_length=max_length,
                    dependency=dependency,
                )
                for task_name in LONGBENCH_TASKS
            )
            runner._run_tasks(state, evals)
            if method != "baseline" and _tasks_succeeded(state, evals):
                method_root = runner.root / "experiments" / name / method
                for child in ("models", "state"):
                    path = method_root / child
                    if path.is_dir():
                        shutil.rmtree(path)
            runner._snapshot(state, "running")
        _write_summary(runner.root / "reports")
        summary = state.summary()
        failed = summary.get("failed_recoverable", 0) + summary.get("failed_fatal", 0)
        skipped = summary.get("skipped_gate", 0) + summary.get("skipped_budget", 0)
        (runner.root / "reports" / "CAMPAIGN_FINISHED").touch()
        if failed == 0 and skipped == 0:
            (runner.root / "reports" / "CAMPAIGN_COMPLETE").touch()
            runner._snapshot(state, "complete")
        else:
            runner._snapshot(state, "complete_with_failures")
    except CampaignInterrupted:
        runner._snapshot(state, "interrupted")
    except Exception:
        runner._snapshot(state, "failed")
        raise
    finally:
        state.close()
