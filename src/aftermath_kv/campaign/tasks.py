"""Deterministic task specifications for the autonomous campaign."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aftermath_kv.config import ExperimentConfig


@dataclass(frozen=True)
class TaskSpec:
    name: str
    stage: str
    command: tuple[str, ...]
    work_dir: Path
    output_dir: Path
    dependencies: tuple[str, ...] = ()
    expected_hours: float = 0.5
    priority: int = 100
    fatal: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def task_id(self) -> str:
        canonical = json.dumps(
            {
                "name": self.name,
                "stage": self.stage,
                "command": self.command,
                "dependencies": self.dependencies,
                "metadata": self.metadata,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
        return f"{self.stage}-{digest}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "stage": self.stage,
            "command": list(self.command),
            "work_dir": str(self.work_dir),
            "output_dir": str(self.output_dir),
            "dependencies": list(self.dependencies),
            "expected_hours": self.expected_hours,
            "priority": self.priority,
            "fatal": self.fatal,
            "metadata": self.metadata,
        }


def variant_options(label: str) -> tuple[str, str, float]:
    if label == "pseudoinverse_ridge":
        return "pseudoinverse", "ridge", 0.0
    if label == "pseudoinverse_soft_orthogonality":
        return "pseudoinverse", "soft_orthogonality", 1e-3
    if label == "pseudoinverse_logdet_scale":
        return "pseudoinverse", "logdet_scale", 1e-4
    if label == "untied_balanced":
        return "untied", "balanced", 1e-4
    return label, "ridge", 0.0


def _common_training_command(
    repo_root: Path,
    experiment: ExperimentConfig,
    task_dir: Path,
    *,
    samples: int,
    sequence_length: int,
    seed: int,
    layer: int,
    rank: int,
) -> list[str]:
    command = [
        sys.executable,
        "-m", "aftermath_kv.commands.main_training",
        "--model",
        experiment.model.model_id,
        "--net",
        experiment.model.model_id.rsplit("/", 1)[-1],
        "--cache_dir",
        str(experiment.model.cache_dir),
        "--dtype",
        experiment.model.dtype,
        "--device",
        experiment.runtime.device,
        "--calib_dataset",
        experiment.calibration.dataset,
        "--nsamples",
        str(samples),
        "--seqlen",
        str(sequence_length),
        "--seed",
        str(seed),
        "--start_layer",
        str(layer),
        "--end_layer",
        str(layer + 1),
        "--rank_k_list",
        str(rank),
        "--rank_v_list",
        str(rank),
        "--bases_dir",
        str(task_dir / "bases"),
        "--output_dir",
        str(task_dir / "logs"),
    ]
    if experiment.model.revision:
        command.extend(("--revision", experiment.model.revision))
    return command


def local_training_task(
    repo_root: Path,
    experiment: ExperimentConfig,
    campaign_root: Path,
    *,
    stage: str,
    label: str,
    layer: int,
    rank: int,
    seed: int,
    samples: int,
    sequence_length: int,
    max_steps: int,
    initialization: str = "random_orthogonal",
    learning_rate: float | None = None,
    loss: str = "relative",
    priority: int = 100,
    fatal: bool = False,
    defer_cleanup_until_score: bool = False,
) -> TaskSpec:
    parameterization, regularization, regularization_weight = variant_options(label)
    identity = f"{label}-init_{initialization}-layer_{layer}-rank_{rank}-seed_{seed}-loss_{loss}"
    if learning_rate is not None:
        identity += f"-lr_{learning_rate:g}"
    task_dir = campaign_root / "tasks" / stage / identity
    command = _common_training_command(
        repo_root,
        experiment,
        task_dir,
        samples=samples,
        sequence_length=sequence_length,
        seed=seed,
        layer=layer,
        rank=rank,
    )
    lr = 1e-3 if learning_rate is None else learning_rate
    command.extend(
        (
            "--method",
            "learned_qr",
            "--batch_size_k",
            "1",
            "--batch_size_v",
            "8",
            "--num_epochs",
            "50",
            "--lr_k",
            str(lr),
            "--lr_v",
            str(lr),
            "--factor_parameterization",
            parameterization,
            "--factor_initialization",
            initialization,
            "--factor_regularization",
            regularization,
            "--factor_regularization_weight",
            str(regularization_weight),
            "--reconstruction_loss",
            loss,
            "--max_steps",
            str(max_steps),
            "--metrics_path",
            str(task_dir / "metrics.jsonl"),
            "--deterministic",
        )
    )
    return TaskSpec(
        name=identity,
        stage=stage,
        command=tuple(command),
        work_dir=repo_root,
        output_dir=task_dir,
        expected_hours=0.6 if label == "mlp_qr" else 0.25,
        priority=priority,
        fatal=fatal,
        metadata={
            "kind": "local_training",
            "model": experiment.model.model_id,
            "parameterization": label,
            "initialization": initialization,
            "layer": layer,
            "rank": rank,
            "seed": seed,
            "loss": loss,
            "learning_rate": lr,
            "metrics_path": str(task_dir / "metrics.jsonl"),
            "defer_cleanup_until_score": defer_cleanup_until_score,
        },
    )


def score_task(
    repo_root: Path,
    experiment: ExperimentConfig,
    fit_task: TaskSpec,
    *,
    samples: int,
    sequence_length: int,
    layer: int,
    rank: int,
    seed: int,
) -> TaskSpec:
    task_dir = fit_task.output_dir
    command = _common_training_command(
        repo_root,
        experiment,
        task_dir,
        samples=samples,
        sequence_length=sequence_length,
        seed=seed,
        layer=layer,
        rank=rank,
    )
    command.extend(
        (
            "--method",
            "grid_search",
            "--grid_search_mode",
            "teacher_forced",
            "--batch_size_grid_search",
            "8",
        )
    )
    return TaskSpec(
        name=f"score-{fit_task.name}",
        stage=fit_task.stage,
        command=tuple(command),
        work_dir=repo_root,
        output_dir=task_dir,
        dependencies=(fit_task.task_id,),
        expected_hours=0.1,
        priority=fit_task.priority + 1,
        metadata={**fit_task.metadata, "kind": "local_score"},
    )


def screening_tasks(
    repo_root: Path,
    experiment: ExperimentConfig,
    campaign_root: Path,
    *,
    layers: Iterable[int],
    ranks: Iterable[int],
    variants: Iterable[str],
    representative_layer: int,
    representative_rank: int,
    seeds: tuple[int, ...],
    samples: int,
    sequence_length: int,
    max_steps: int,
) -> list[TaskSpec]:
    result: list[TaskSpec] = []
    broad_seed = 2 if 2 in seeds else seeds[0]
    for variant in variants:
        for layer in layers:
            for rank in ranks:
                cell_seeds = seeds if (layer, rank) == (representative_layer, representative_rank) else (broad_seed,)
                for seed in cell_seeds:
                    fit = local_training_task(
                        repo_root,
                        experiment,
                        campaign_root,
                        stage="screening",
                        label=variant,
                        layer=layer,
                        rank=rank,
                        seed=seed,
                        samples=samples,
                        sequence_length=sequence_length,
                        max_steps=max_steps,
                        defer_cleanup_until_score=True,
                    )
                    result.extend(
                        (
                            fit,
                            score_task(
                                repo_root,
                                experiment,
                                fit,
                                samples=samples,
                                sequence_length=sequence_length,
                                layer=layer,
                                rank=rank,
                                seed=seed,
                            ),
                        )
                    )
    return result


def command_task(
    *,
    name: str,
    stage: str,
    command: Iterable[str],
    repo_root: Path,
    output_dir: Path,
    dependencies: Iterable[str] = (),
    expected_hours: float = 1.0,
    priority: int = 100,
    fatal: bool = False,
    metadata: dict[str, Any] | None = None,
) -> TaskSpec:
    return TaskSpec(
        name=name,
        stage=stage,
        command=tuple(command),
        work_dir=repo_root,
        output_dir=output_dir,
        dependencies=tuple(dependencies),
        expected_hours=expected_hours,
        priority=priority,
        fatal=fatal,
        metadata={} if metadata is None else metadata,
    )
