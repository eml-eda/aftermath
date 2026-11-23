"""Autonomous, resumable execution engine for the B200 campaign."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aftermath_kv.artifacts import source_digest
from aftermath_kv.campaign.config import CampaignConfig, CampaignModel
from aftermath_kv.campaign.decisions import (
    RULE_VERSION,
    completed_training_metrics,
    screening_training_metrics,
    select_best_setting,
    select_end_to_end_parameterization,
    select_grouped_setting,
    select_parameterizations,
)
from aftermath_kv.campaign.report import write_report
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import (
    TaskSpec,
    command_task,
    local_training_task,
    screening_tasks,
    variant_options,
)
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.paths import work_root


class FatalCampaignError(RuntimeError):
    """A correctness or provenance failure that invalidates later tasks."""


class CampaignInterrupted(RuntimeError):
    """The campaign received a termination request and can be resumed."""


class CampaignBudgetExhausted(RuntimeError):
    """Required work no longer fits inside the campaign budget."""


def _json_hash(value: Any) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _replace_argument(command: list[str], name: str, value: str) -> None:
    if name in command:
        command[command.index(name) + 1] = value


class CampaignRunner:
    def __init__(self, config: CampaignConfig, repo_root: Path | None = None) -> None:
        self.config = config
        self.repo_root = (
            work_root() if repo_root is None else repo_root.resolve()
        )
        self.root = config.root.resolve()
        self._stop_requested = False
        self._resolved_experiments: dict[str, ExperimentConfig] = {}

    def describe(self) -> dict[str, Any]:
        primary = self._base_experiment("primary")
        tasks = screening_tasks(
            self.repo_root,
            primary,
            self.root,
            layers=self.config.screening.layers,
            ranks=self.config.screening.ranks,
            variants=self.config.screening.parameterizations,
            representative_layer=self.config.screening.representative_layer,
            representative_rank=self.config.screening.representative_rank,
            seeds=self.config.screening.seeds,
            samples=self.config.screening.calibration_samples,
            sequence_length=self.config.screening.sequence_length,
            max_steps=self.config.screening.max_steps,
        )
        return {
            "campaign": self.config.name,
            "branch": "any (installed source is hash-pinned)",
            "budget_hours": self.config.wall_clock_hours,
            "screening_tasks": len(tasks),
            "screening_variants": list(self.config.screening.parameterizations),
            "later_stages": [
                "optimizer",
                "qwen3_8b_validation",
                "llama3_8b_validation",
                "initialization",
                "grouping",
                "final_confirmation",
                "qwen3_32b_optional",
            ],
        }

    def _base_experiment(self, role: str) -> ExperimentConfig:
        campaign_model = self.config.model(role)
        if campaign_model is None:
            raise FatalCampaignError(f"No campaign model with role {role!r}")
        return ExperimentConfig.from_toml(campaign_model.config_path)

    def _resolve_revision(self, model: CampaignModel, experiment: ExperimentConfig) -> str:
        revision = experiment.model.revision
        moving_revision = revision in {None, "main", "master"}
        if not moving_revision and revision is not None and len(revision) >= 40:
            return revision
        try:
            from huggingface_hub import HfApi

            return str(HfApi().model_info(experiment.model.model_id, revision=revision).sha)
        except Exception:
            cache_name = "models--" + experiment.model.model_id.replace("/", "--")
            snapshots = experiment.model.cache_dir / cache_name / "snapshots"
            candidates = (
                sorted(
                    (path for path in snapshots.iterdir() if path.is_dir()),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
                if snapshots.is_dir()
                else []
            )
            if not moving_revision and revision is not None:
                matches = [path for path in candidates if path.name.startswith(revision)]
                if matches:
                    return matches[0].name
                candidates = []
            if candidates:
                return candidates[0].name
        raise FatalCampaignError(
            f"Could not resolve revision {revision!r} to a full commit for {model.name}; "
            "pin the model or make its Hugging Face metadata/cache available"
        )

    def _experiment(self, role: str) -> ExperimentConfig:
        if role in self._resolved_experiments:
            return self._resolved_experiments[role]
        campaign_model = self.config.model(role)
        if campaign_model is None:
            raise FatalCampaignError(f"No campaign model with role {role!r}")
        experiment = ExperimentConfig.from_toml(campaign_model.config_path)
        revision = self._resolve_revision(campaign_model, experiment)
        model = replace(experiment.model, revision=revision)
        resolved = replace(experiment, model=model)
        self._resolved_experiments[role] = resolved
        return resolved

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=self.repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def _preflight(self) -> dict[str, Any]:
        try:
            branch = self._git("branch", "--show-current")
            git_commit = self._git("rev-parse", "HEAD")
            dirty = self._git("status", "--short")
        except (OSError, subprocess.CalledProcessError):
            branch, git_commit, dirty = None, None, None
            if self.config.require_clean_git:
                raise FatalCampaignError("No Git checkout found; set require_clean_git=false for installed-package runs") from None
        if self.config.require_clean_git and dirty:
            raise FatalCampaignError("Campaign requires a clean Git worktree")
        free_gib = (
            shutil.disk_usage(
                self.root.parent if self.root.parent.exists() else self.repo_root
            ).free
            / 2**30
        )
        if free_gib < self.config.min_free_gib:
            raise FatalCampaignError(
                f"Only {free_gib:.1f} GiB free; campaign requires {self.config.min_free_gib:.1f} GiB"
            )
        try:
            import torch

            if not torch.cuda.is_available():
                raise FatalCampaignError("CUDA is not available")
            device = int(self.config.device)
            name = torch.cuda.get_device_name(device)
            capability = torch.cuda.get_device_capability(device)
            probe = torch.randn(32, 32, device=f"cuda:{device}", dtype=torch.float16)
            torch.matmul(probe, probe)
            torch.cuda.synchronize(device)
        except ImportError as error:
            raise FatalCampaignError("PyTorch is unavailable") from error
        for role in ("primary", "secondary"):
            self._experiment(role)
        scaling = self.config.model("scaling")
        if scaling is not None:
            self._experiment("scaling")
        return {
            "branch": branch,
            "git_commit": git_commit,
            "source_sha256": source_digest(),
            "git_dirty": bool(dirty),
            "free_gib": free_gib,
            "gpu": name,
            "cuda_capability": capability,
            "resolved_revisions": {
                role: experiment.model.revision
                for role, experiment in self._resolved_experiments.items()
            },
        }

    def _install_signal_handlers(self) -> None:
        def request_stop(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)

    def _used_hours(self, state: CampaignState) -> float:
        return sum(float(row.get("elapsed_seconds") or 0) for row in state.tasks()) / 3600

    def _remaining_hours(self, state: CampaignState) -> float:
        return self.config.wall_clock_hours - self._used_hours(state)

    def _snapshot(self, state: CampaignState, status: str) -> None:
        payload = {
            "campaign": self.config.name,
            "status": status,
            "updated_at": datetime.now(UTC).isoformat(),
            "task_summary": state.summary(),
            "used_hours": self._used_hours(state),
            "remaining_hours": self._remaining_hours(state),
        }
        target = self.root / "campaign_status.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, target)

    def _dependencies_succeeded(self, state: CampaignState, task: TaskSpec) -> bool:
        return all(state.status(dependency) == "succeeded" for dependency in task.dependencies)

    def _fallback_command(self, task: TaskSpec, log_text: str) -> list[str] | None:
        command = list(task.command)
        lowered = log_text.lower()
        if "out of memory" in lowered or "cuda oom" in lowered:
            for argument in ("--batch_size_v", "--batch_size_grid_search", "--batch_size"):
                if argument in command:
                    index = command.index(argument) + 1
                    command[index] = str(max(1, int(command[index]) // 2))
            return command
        numerical_markers = (
            "nan",
            "infinite",
            "non-finite",
            "not finite",
            "cholesky",
        )
        if any(token in lowered for token in numerical_markers):
            for argument in ("--lr_k", "--lr_v"):
                if argument in command:
                    index = command.index(argument) + 1
                    command[index] = str(float(command[index]) * 0.3)
            _replace_argument(command, "--gradient_clip", "1.0")
            return command
        return None

    def _run_subprocess(
        self, task: TaskSpec, command: list[str], attempt: int
    ) -> tuple[int, float, str]:
        task.output_dir.mkdir(parents=True, exist_ok=True)
        log_path = task.output_dir / f"attempt_{attempt}.log"
        environment = os.environ.copy()
        environment["TOKENIZERS_PARALLELISM"] = "false"
        started = time.monotonic()
        with log_path.open("a") as log:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=task.work_dir,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            while process.poll() is None:
                if self._stop_requested:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    break
                time.sleep(5)
        elapsed = time.monotonic() - started
        return_code = process.returncode if process.returncode is not None else 143
        tail = log_path.read_text(errors="replace")[-20000:]
        return return_code, elapsed, tail

    @staticmethod
    def _prune_local_artifacts(task: TaskSpec, status: str) -> None:
        kind = task.metadata.get("kind")
        if kind == "local_training":
            if task.metadata.get("defer_cleanup_until_score") and status == "succeeded":
                return
        elif kind == "local_score":
            if status not in {"succeeded", "skipped_gate"}:
                return
        else:
            return
        for name in ("bases", "checkpoints"):
            path = task.output_dir / name
            if path.is_dir():
                shutil.rmtree(path)

    def _prune_experiment_artifacts(self, experiment_name: str) -> None:
        root = self.root / "experiments" / experiment_name / "learned_qr"
        for name in ("models", "state"):
            path = root / name
            if path.is_dir():
                shutil.rmtree(path)

    def _run_tasks(self, state: CampaignState, tasks: Iterable[TaskSpec]) -> bool:
        values = list(tasks)
        for task in values:
            state.register_task(task)
        for task in values:
            if self._stop_requested:
                raise CampaignInterrupted
            current = state.status(task.task_id)
            if current == "succeeded":
                self._prune_local_artifacts(task, "succeeded")
                continue
            if not self._dependencies_succeeded(state, task):
                state.finish(task.task_id, "skipped_gate", message="dependency did not succeed")
                self._prune_local_artifacts(task, "skipped_gate")
                continue
            remaining = self._remaining_hours(state) - self.config.finalization_reserve_hours
            if remaining <= 0 or task.expected_hours > remaining:
                state.finish(
                    task.task_id, "skipped_budget", message="does not fit remaining budget"
                )
                continue
            attempt = state.claim(task.task_id)
            command = list(task.command)
            return_code, elapsed, tail = self._run_subprocess(task, command, attempt)
            if return_code != 0 and attempt < 2 and not self._stop_requested:
                retry = self._fallback_command(task, tail)
                if retry is not None:
                    attempt = state.claim(task.task_id)
                    second_code, second_elapsed, second_tail = self._run_subprocess(
                        task, retry, attempt
                    )
                    return_code = second_code
                    elapsed += second_elapsed
                    tail = second_tail
            if return_code == 0:
                state.finish(task.task_id, "succeeded", elapsed_seconds=elapsed, return_code=0)
            else:
                status = "failed_fatal" if task.fatal else "failed_recoverable"
                state.finish(
                    task.task_id,
                    status,
                    elapsed_seconds=elapsed,
                    return_code=return_code,
                    message=tail[-2000:],
                )
                self._prune_local_artifacts(task, status)
                if task.fatal:
                    raise FatalCampaignError(f"Fatal task failed: {task.name}")
            if return_code == 0:
                self._prune_local_artifacts(task, "succeeded")
            self._snapshot(state, "running")
            if self._stop_requested:
                raise CampaignInterrupted
        return True

    @staticmethod
    def _require_succeeded(state: CampaignState, tasks: Iterable[TaskSpec], stage: str) -> None:
        values = list(tasks)
        statuses = {task.name: state.status(task.task_id) for task in values}
        if any(status == "skipped_budget" for status in statuses.values()):
            raise CampaignBudgetExhausted(f"{stage} does not fit the remaining budget")
        incomplete = {name: status for name, status in statuses.items() if status != "succeeded"}
        if incomplete:
            raise FatalCampaignError(f"{stage} did not complete successfully: {incomplete}")

    def _run_required(self, state: CampaignState, tasks: Iterable[TaskSpec], stage: str) -> None:
        values = tuple(tasks)
        self._run_tasks(state, values)
        self._require_succeeded(state, values, stage)

    def _prune_experiment_after(
        self,
        state: CampaignState,
        tasks: Iterable[TaskSpec],
        stage: str,
        experiment_name: str,
    ) -> None:
        self._require_succeeded(state, tasks, stage)
        self._prune_experiment_artifacts(experiment_name)

    def _correctness_tasks(self) -> list[TaskSpec]:
        output = self.root / "tasks" / "correctness"
        test_command = [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_factors.py",
            "tests/test_allocation.py",
            "tests/test_campaign.py",
            "tests/test_campaign_retention.py",
            "tests/test_training_diagnostics.py",
            "tests/test_evaluation.py",
            "tests/test_aftermath_kv.py",
            "tests/test_build_compressed_model.py",
            "tests/test_qwen_eigen.py",
            "-q",
        ]
        source_root = Path(__file__).resolve().parents[3]
        if (source_root / "pyproject.toml").is_file() and (source_root / "tests/test_factors.py").is_file():
            test_command = [str(source_root / item) if item.startswith("tests/") else item
                            for item in test_command]
        else:
            # Wheels intentionally do not ship the entire research test tree.
            test_command = [sys.executable, "-m", "aftermath_kv.smoke"]
        return [
            command_task(
                name="correctness-tests",
                stage="correctness",
                command=test_command,
                repo_root=self.repo_root,
                output_dir=output,
                expected_hours=0.25,
                priority=0,
                fatal=True,
                metadata={"kind": "correctness"},
            )
        ]

    def _gpu_smoke_tasks(self, experiment: ExperimentConfig) -> list[TaskSpec]:
        return [
            local_training_task(
                self.repo_root,
                experiment,
                self.root,
                stage="gpu_smoke",
                label="direct_qr",
                layer=self.config.screening.representative_layer,
                rank=self.config.screening.representative_rank,
                seed=2,
                samples=4,
                sequence_length=256,
                max_steps=2,
                priority=1,
                fatal=True,
            )
        ]

    def _optimization_tasks(
        self,
        experiment: ExperimentConfig,
        winner: str,
        *,
        learning_rate: float | None = None,
        losses: Iterable[str] = ("relative",),
        long: bool = False,
    ) -> list[TaskSpec]:
        result = []
        rates = (
            (learning_rate,)
            if learning_rate is not None
            else self.config.optimization.learning_rates
        )
        for rate in rates:
            for loss in losses:
                result.append(
                    local_training_task(
                        self.repo_root,
                        experiment,
                        self.root,
                        stage="optimization_long" if long else "optimization_short",
                        label=winner,
                        layer=self.config.screening.representative_layer,
                        rank=self.config.screening.representative_rank,
                        seed=2,
                        samples=self.config.screening.calibration_samples,
                        sequence_length=self.config.screening.sequence_length,
                        max_steps=(
                            self.config.optimization.long_steps
                            if long
                            else self.config.optimization.short_steps
                        ),
                        learning_rate=rate,
                        loss=loss,
                        priority=20,
                    )
                )
        return result

    def _generated_config(
        self,
        experiment: ExperimentConfig,
        *,
        name: str,
        method: str,
        parameterization: str,
        initialization: str,
        learning_rate: float,
        loss: str,
        ratios: tuple[float, ...],
        ranks: tuple[int, ...],
        seed: int,
        samples: int,
        sequence_length: int,
        group_size: int = 1,
        evaluation_tasks: tuple[str, ...] = ("wikitext2", "c4"),
        evaluation_max_length: int = 2048,
        palu_search: str = "fisher_uniform",
        palu_decoder_finetune: bool = False,
        palu_finetune_steps: int = 50,
        palu_finetune_learning_rate: float = 3e-4,
        palu_finetune_batch_size: int = 1,
        palu_finetune_weight_decay: float = 0.0,
        palu_gradient_clip: float = 1.0,
        update_samples: int | None = None,
        update_sequence_length: int | None = None,
        pipeline_stages: tuple[str, ...] = ("fit", "select", "build", "evaluate"),
    ) -> Path:
        generated = self.root / "generated_configs"
        generated.mkdir(parents=True, exist_ok=True)
        path = generated / f"{name}.toml"
        output_root = self.root / "experiments"
        lines = [
            "[experiment]",
            f"name = {json.dumps(name)}",
            f"seed = {seed}",
            f"output_root = {json.dumps(str(output_root))}",
            "",
            "[model]",
            f"id = {json.dumps(experiment.model.model_id)}",
            f"revision = {json.dumps(experiment.model.revision)}",
            f"family = {json.dumps(experiment.model.family)}",
            f"cache_dir = {json.dumps(str(experiment.model.cache_dir))}",
            f"offline = {str(experiment.model.offline).lower()}",
            f"dtype = {json.dumps(experiment.model.dtype)}",
            "",
            "[calibration]",
            f"dataset = {json.dumps(experiment.calibration.dataset)}",
            f"num_samples = {samples}",
            f"sequence_length = {sequence_length}",
            "",
            *(
                [
                    "[update]",
                    f"dataset = {json.dumps(experiment.update.dataset)}",
                    f"num_samples = {update_samples if update_samples is not None else experiment.update.num_samples}",
                    f"sequence_length = {update_sequence_length if update_sequence_length is not None else experiment.update.sequence_length}",
                    f"seed_offset = {experiment.update.seed_offset}",
                    "",
                ]
                if experiment.update is not None
                else []
            ),
            "[runtime]",
            f"device = {json.dumps(experiment.runtime.device)}",
            "multi_gpu = false",
            "devices = []",
            "",
            "[pipeline]",
            f"methods = [{json.dumps(method)}]",
            f"stages = {json.dumps(list(pipeline_stages))}",
            "",
            "[evaluation]",
            f"tasks = {json.dumps(list(evaluation_tasks))}",
            "batch_size = 1",
            "num_fewshot = 0",
            f"max_length = {evaluation_max_length}",
            "",
        ]
        if method == "eigen":
            lines.extend((
                "[method.eigen]",
                'selection = "decoder_output"',
                f"target_kv_ratios = {json.dumps(list(ratios))}",
            ))
        elif method == "learned_qr":
            factor, regularization, regularization_weight = variant_options(parameterization)
            lines.extend(
                (
                    "[method.learned_qr]",
                    'selection = "progressive_target"',
                    f"rank_k = {json.dumps(list(ranks))}",
                    f"rank_v = {json.dumps(list(ranks))}",
                    f"target_kv_ratios = {json.dumps(list(ratios))}",
                    f"parameterization = {json.dumps(factor)}",
                    f"initialization = {json.dumps(initialization)}",
                    f"regularization = {json.dumps(regularization)}",
                    f"regularization_weight = {regularization_weight}",
                    f"value_head_group_size = {group_size}",
                    f"reconstruction_loss = {json.dumps(loss)}",
                    "save_checkpoints = false",
                    "batch_size_k = 1",
                    "batch_size_v = 8",
                    "selection_batch_size = 8",
                    "epochs = 50",
                    f"max_steps = {self.config.optimization.long_steps}",
                    f"learning_rate_k = {learning_rate}",
                    f"learning_rate_v = {learning_rate}",
                    "patience_k = 5",
                    "patience_v = 10",
                    "start_layer = 0",
                    "end_layer = 10000",
                )
            )
        elif method == "palu":
            lines.extend(
                (
                    "[method.palu]",
                    f"search = {json.dumps(palu_search)}",
                    'decomposition = "whiten"',
                    f"head_group_size = {group_size}",
                    "rank_block_size = 8",
                    f"target_kv_ratios = {json.dumps(list(ratios))}",
                    f"decoder_finetune = {str(palu_decoder_finetune).lower()}",
                    f"finetune_steps = {palu_finetune_steps}",
                    f"finetune_learning_rate = {palu_finetune_learning_rate}",
                    f"finetune_batch_size = {palu_finetune_batch_size}",
                    f"finetune_weight_decay = {palu_finetune_weight_decay}",
                    f"gradient_clip = {palu_gradient_clip}",
                )
            )
        elif method == "recalkv":
            lines.extend(
                (
                    "[method.recalkv]",
                    f"search = {json.dumps(palu_search)}",
                    f"head_group_size = {group_size}",
                    "rank_block_size = 8",
                    f"target_kv_ratios = {json.dumps(list(ratios))}",
                    "ovc_iterations = 1",
                    "ovc_ridge = 1e-5",
                )
            )
        elif method == "matryoshka_kv":
            lines.extend(
                (
                    "[method.matryoshka_kv]",
                    f"target_kv_ratios = {json.dumps(list(ratios))}",
                    f"steps = {self.config.optimization.long_steps}",
                    f"learning_rate = {learning_rate}",
                    "weight_decay = 0.0",
                    "gradient_clip = 1.0",
                    "rank_levels = 8",
                    "temperature = 1.0",
                    "kl_weight = 0.25",
                    "ce_weight = 0.75",
                    f"gradient_checkpointing = {str('32b' in experiment.model.model_id.lower()).lower()}",
                )
            )
        if method == "eigen" and path.exists():
            previous = tomllib.loads(path.read_text())
            if previous.get("method", {}).get("eigen", {}).get("selection") == "uniform":
                raise FatalCampaignError(
                    "This campaign contains uniform-rank EigenAttention configs. "
                    "Use a new campaign name/output root for decoder-output selection; "
                    "existing results must not be mixed or overwritten."
                )
        path.write_text("\n".join(lines) + "\n")
        return path

    def _pipeline_task(
        self,
        config_path: Path,
        *,
        stage: str,
        name: str,
        expected_hours: float,
        priority: int,
    ) -> TaskSpec:
        return command_task(
            name=name,
            stage=stage,
            command=(
                sys.executable,
                "-m",
                "aftermath_kv.cli",
                "run",
                "--config",
                str(config_path),
            ),
            repo_root=self.repo_root,
            output_dir=self.root / "tasks" / stage / name,
            expected_hours=expected_hours,
            priority=priority,
            metadata={"kind": "pipeline", "config": str(config_path)},
        )

    def _quantization_tasks(
        self,
        experiment_name: str,
        experiment: ExperimentConfig,
        ratios: tuple[float, ...],
        *,
        stage: str,
        dependency: str,
    ) -> list[TaskSpec]:
        tasks = []
        root = self.root / "experiments" / experiment_name / "learned_qr"
        for ratio in ratios:
            model = root / "models" / f"target_kv_ratio_{ratio}"
            for dataset in ("wikitext2", "c4"):
                output = root / "results" / f"target_kv_ratio_{ratio}" / "quantization"
                tasks.append(
                    command_task(
                        name=f"quant-{experiment_name}-{ratio}-{dataset}",
                        stage=stage,
                        command=(
                            sys.executable,
                            "-m", "aftermath_kv.cache.fake_quant_ppl",
                            "--learned_qr_model",
                            str(model),
                            "--cache_dir",
                            str(experiment.model.cache_dir),
                            "--revision",
                            str(experiment.model.revision),
                            "--dataset",
                            dataset,
                            "--seqlen",
                            "2048",
                            "--bits",
                            ",".join(str(bit) for bit in self.config.validation.quantization_bits),
                            "--device",
                            experiment.runtime.device,
                            "--output_dir",
                            str(output),
                        ),
                        repo_root=self.repo_root,
                        output_dir=output,
                        dependencies=(dependency,),
                        expected_hours=1.0,
                        priority=90,
                        metadata={"kind": "quantization", "ratio": ratio, "dataset": dataset},
                    )
                )
        return tasks

    def _allocation_tasks(
        self,
        experiment_name: str,
        experiment: ExperimentConfig,
        ratios: tuple[float, ...],
        *,
        dependency: str,
    ) -> list[TaskSpec]:
        tasks = []
        bases = self.root / "experiments" / experiment_name / "learned_qr" / "state" / "bases"
        model_name = experiment.model.model_id.rsplit("/", 1)[-1]
        for ratio in ratios:
            summary = bases / (f"grid_search_summary_progressive_target_{ratio}_{model_name}.json")
            output = self.root / "tasks" / "rank_allocation" / experiment_name
            result = output / f"target_kv_ratio_{ratio}.json"
            tasks.append(
                command_task(
                    name=f"allocate-{experiment_name}-{ratio}",
                    stage="rank_allocation",
                    command=(
                        sys.executable,
                        "-m",
                        "aftermath_kv.campaign.allocation_experiment",
                        "--summary",
                        str(summary),
                        "--target-ratio",
                        str(ratio),
                        "--output",
                        str(result),
                    ),
                    repo_root=self.repo_root,
                    output_dir=output,
                    dependencies=(dependency,),
                    expected_hours=0.1,
                    priority=45,
                    metadata={"kind": "rank_allocation", "ratio": ratio},
                )
            )
        return tasks

    def _parameterization_decision(self, metrics: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            return select_parameterizations(metrics)
        except ValueError as error:
            raise FatalCampaignError(
                "Parameterization screening produced no valid measurements"
            ) from error

    @staticmethod
    def _setting_decision(
        metrics: list[dict[str, Any]], field: str, _fallback: Any
    ) -> dict[str, Any]:
        try:
            return select_best_setting(metrics, field)
        except ValueError as error:
            raise FatalCampaignError(
                f"Optimization for {field} produced no valid measurements"
            ) from error

    def _end_to_end_decision(self, finalists: tuple[str, ...], _fallback: str) -> dict[str, Any]:
        rows = []
        ratios = self.config.validation.target_ratios[:2]
        for parameterization in finalists:
            experiment_name = f"qwen3_8b-{parameterization}-seed_2"
            results = self.root / "experiments" / experiment_name / "learned_qr" / "results"
            for ratio in ratios:
                result_dir = results / f"target_kv_ratio_{ratio}"
                for dataset in ("wikitext2", "c4"):
                    path = result_dir / f"results_{dataset}.json"
                    if not path.is_file():
                        continue
                    payload = json.loads(path.read_text())
                    perplexity = payload.get("ppl", {}).get(dataset)
                    if perplexity is None:
                        continue
                    rows.append(
                        {
                            "parameterization": parameterization,
                            "dataset": dataset,
                            "ratio": ratio,
                            "perplexity": float(perplexity),
                            "source": str(path.relative_to(self.root)),
                        }
                    )
        try:
            decision = select_end_to_end_parameterization(rows)
        except ValueError as error:
            raise FatalCampaignError(
                "End-to-end validation produced no complete perplexity measurements"
            ) from error
        expected_coverage = len(ratios) * 2
        summaries = decision["summaries"]
        if len(summaries) != len(finalists) or any(
            summary["coverage"] != expected_coverage for summary in summaries.values()
        ):
            raise FatalCampaignError(
                "End-to-end finalist comparison has incomplete result coverage"
            )
        decision["measurements"] = rows
        return decision

    def _head_grouping_decision(self, group_sizes: Iterable[int]) -> dict[str, Any]:
        group_sizes = tuple(group_sizes)
        rows = []
        for group_size in group_sizes:
            experiment_name = f"qwen3_8b-learned_qr-value_group_{group_size}"
            result_dir = (
                self.root
                / "experiments"
                / experiment_name
                / "learned_qr"
                / "results"
                / "target_kv_ratio_0.8"
            )
            for dataset in ("wikitext2", "c4"):
                path = result_dir / f"results_{dataset}.json"
                if not path.is_file():
                    continue
                payload = json.loads(path.read_text())
                perplexity = payload.get("ppl", {}).get(dataset)
                if perplexity is not None:
                    rows.append(
                        {
                            "parameterization": str(group_size),
                            "group_size": group_size,
                            "dataset": dataset,
                            "ratio": 0.8,
                            "perplexity": float(perplexity),
                            "source": str(path.relative_to(self.root)),
                        }
                    )
        decision = select_end_to_end_parameterization(rows)
        expected_coverage = 2
        summaries = decision["summaries"]
        if len(summaries) != len(tuple(group_sizes)) or any(
            summary["coverage"] != expected_coverage for summary in summaries.values()
        ):
            raise FatalCampaignError("Head-grouping comparison has incomplete result coverage")
        decision["group_size"] = int(decision["winner"])
        decision["measurements"] = rows
        return decision

    def run(self, *, dry_run: bool = False, resume_after_code_change: bool = False) -> None:
        if dry_run:
            print(json.dumps(self.describe(), indent=2, sort_keys=True))
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._install_signal_handlers()
        state = CampaignState(self.root / "campaign.sqlite3")
        status = "failed"
        try:
            preflight = self._preflight()
            config_hash = _json_hash(self.config.to_dict())
            previous_hash = state.get_metadata("config_hash")
            if previous_hash not in {None, config_hash}:
                raise FatalCampaignError("Campaign configuration changed since the first run")
            state.set_metadata("config_hash", config_hash)
            previous_commit = state.source_identity()
            current_commit = preflight["source_sha256"]
            if previous_commit not in {None, current_commit}:
                if not resume_after_code_change:
                    raise FatalCampaignError(
                        "Package source changed since the campaign first started; "
                        "pass --resume-after-code-change only for an intentional, "
                        "reviewed bug-fix resume"
                    )
                history = state.get_metadata("source_sha256_history", [])
                if not history:
                    history.append(previous_commit)
                if history[-1] != current_commit:
                    history.append(current_commit)
                state.set_metadata("source_sha256_history", history)
            state.set_metadata("source_sha256", current_commit)
            state.set_metadata("preflight", preflight)
            state.set_metadata("config", self.config.to_dict())
            state.recover_running()
            (self.root / "campaign_manifest.json").write_text(
                json.dumps(
                    {"schema_version": 1, "config": self.config.to_dict(), "preflight": preflight},
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
                + "\n"
            )
            self._snapshot(state, "running")

            self._run_required(state, self._correctness_tasks(), "correctness tests")

            primary = self._experiment("primary")
            self._run_required(state, self._gpu_smoke_tasks(primary), "GPU smoke test")
            screen = self.config.screening
            tasks = screening_tasks(
                self.repo_root,
                primary,
                self.root,
                layers=screen.layers,
                ranks=screen.ranks,
                variants=screen.parameterizations,
                representative_layer=screen.representative_layer,
                representative_rank=screen.representative_rank,
                seeds=screen.seeds,
                samples=screen.calibration_samples,
                sequence_length=screen.sequence_length,
                max_steps=screen.max_steps,
            )
            self._run_tasks(state, tasks)
            screening_decision = self._parameterization_decision(
                screening_training_metrics(state.tasks(stage="screening"))
            )
            state.record_decision("screening", RULE_VERSION, screening_decision)
            winner = screening_decision["simplicity_winner"]

            lr_tasks = self._optimization_tasks(primary, winner)
            self._run_tasks(state, lr_tasks)
            lr_metrics = completed_training_metrics(state.tasks(stage="optimization_short"))
            lr_decision = self._setting_decision(
                lr_metrics, "learning_rate", self.config.optimization.learning_rates[0]
            )
            best_lr = float(lr_decision["winner"])
            state.record_decision("optimization_lr", RULE_VERSION, lr_decision)

            loss_tasks = self._optimization_tasks(
                primary,
                winner,
                learning_rate=best_lr,
                losses=self.config.optimization.losses,
            )
            self._run_tasks(state, loss_tasks)
            loss_metrics = completed_training_metrics(state.tasks(stage="optimization_short"))
            loss_metrics = [row for row in loss_metrics if row["learning_rate"] == best_lr]
            loss_decision = self._setting_decision(loss_metrics, "loss", "relative")
            best_loss = str(loss_decision["winner"])
            state.record_decision("optimization_loss", RULE_VERSION, loss_decision)

            long_tasks = self._optimization_tasks(
                primary,
                winner,
                learning_rate=best_lr,
                losses=(best_loss,),
                long=True,
            )
            self._run_required(state, long_tasks, "long optimization confirmation")

            finalists = tuple(screening_decision["winners"])
            for finalist in finalists:
                name = f"qwen3_8b-{finalist}-seed_2"
                config_path = self._generated_config(
                    primary,
                    name=name,
                    method="learned_qr",
                    parameterization=finalist,
                    initialization="random_orthogonal",
                    learning_rate=best_lr,
                    loss=best_loss,
                    ratios=self.config.validation.target_ratios[:2],
                    ranks=self.config.validation.candidate_ranks,
                    seed=2,
                    samples=128,
                    sequence_length=1024,
                )
                pipeline = self._pipeline_task(
                    config_path,
                    stage="qwen3_8b_validation",
                    name=name,
                    expected_hours=18,
                    priority=40,
                )
                self._run_required(state, (pipeline,), f"Qwen3-8B validation {finalist}")
                quantization_tasks = self._quantization_tasks(
                    name,
                    primary,
                    self.config.validation.target_ratios[:2],
                    stage="qwen3_8b_quantization",
                    dependency=pipeline.task_id,
                )
                self._run_required(state, quantization_tasks, f"quantization {finalist}")
                allocation_tasks = self._allocation_tasks(
                    name,
                    primary,
                    self.config.validation.target_ratios[:2],
                    dependency=pipeline.task_id,
                )
                self._run_required(state, allocation_tasks, f"rank allocation {finalist}")
                consumer_tasks = (pipeline,) + tuple(quantization_tasks) + tuple(allocation_tasks)
                self._prune_experiment_after(
                    state, consumer_tasks, f"all consumers for {finalist}", name
                )

            end_to_end_decision = self._end_to_end_decision(finalists, winner)
            state.record_decision("qwen3_8b_end_to_end", RULE_VERSION, end_to_end_decision)
            winner = str(end_to_end_decision["winner"])

            secondary = self._experiment("secondary")
            llama_name = f"llama3_8b-{winner}-seed_2"
            llama_config = self._generated_config(
                secondary,
                name=llama_name,
                method="learned_qr",
                parameterization=winner,
                initialization="random_orthogonal",
                learning_rate=best_lr,
                loss=best_loss,
                ratios=(0.8, 0.9),
                ranks=self.config.validation.candidate_ranks,
                seed=2,
                samples=128,
                sequence_length=1024,
                evaluation_tasks=("hellaswag", "mmlu", "wikitext2", "c4"),
            )
            llama_task = self._pipeline_task(
                llama_config,
                stage="llama3_8b_validation",
                name=llama_name,
                expected_hours=16,
                priority=50,
            )
            self._run_required(state, (llama_task,), "Llama3-8B validation")
            self._prune_experiment_after(state, (llama_task,), "Llama3-8B validation", llama_name)

            initializations = (
                "random_gaussian",
                "random_orthogonal",
                "activation_svd",
                "eigen",
                "weight_svd",
                "covariance_weighted",
            )
            init_tasks = [
                local_training_task(
                    self.repo_root,
                    primary,
                    self.root,
                    stage="initialization",
                    label=winner,
                    layer=layer,
                    rank=rank,
                    seed=2,
                    samples=screen.calibration_samples,
                    sequence_length=screen.sequence_length,
                    max_steps=self.config.optimization.short_steps,
                    initialization=initialization,
                    learning_rate=best_lr,
                    loss=best_loss,
                    priority=60,
                )
                for initialization in initializations
                for layer in (screen.layers[0], screen.representative_layer, screen.layers[-1])
                for rank in screen.ranks
            ]
            self._run_tasks(state, init_tasks)
            init_metrics = completed_training_metrics(state.tasks(stage="initialization"))
            init_decision = select_grouped_setting(init_metrics, "initialization")
            best_initialization = str(init_decision["winner"])
            state.record_decision("initialization", RULE_VERSION, init_decision)

            group_sizes = (1, 2, 4, 8)
            for group_size in group_sizes:
                group_name = f"qwen3_8b-learned_qr-value_group_{group_size}"
                group_config = self._generated_config(
                    primary,
                    name=group_name,
                    method="learned_qr",
                    parameterization=winner,
                    initialization=best_initialization,
                    learning_rate=best_lr,
                    loss=best_loss,
                    ratios=(0.8,),
                    ranks=self.config.validation.candidate_ranks,
                    seed=2,
                    samples=64,
                    sequence_length=1024,
                    group_size=group_size,
                )
                group_task = self._pipeline_task(
                    group_config,
                    stage="grouping",
                    name=group_name,
                    expected_hours=12,
                    priority=70,
                )
                self._run_required(state, (group_task,), f"head grouping {group_size}")
                self._prune_experiment_after(
                    state, (group_task,), f"head grouping {group_size}", group_name
                )

            grouping_decision = self._head_grouping_decision(group_sizes)
            best_group_size = int(grouping_decision["group_size"])
            state.record_decision("head_grouping", RULE_VERSION, grouping_decision)
            final_selection = {
                "rule_version": RULE_VERSION,
                "parameterization": winner,
                "learning_rate": best_lr,
                "reconstruction_loss": best_loss,
                "initialization": best_initialization,
                "value_head_group_size": best_group_size,
                "candidate_ranks": list(self.config.validation.candidate_ranks),
                "target_ratios": list(self.config.validation.target_ratios),
            }
            state.record_decision("final_configuration", RULE_VERSION, final_selection)

            for seed in self.config.validation.final_seeds:
                final_name = f"qwen3_8b-final-{winner}-seed_{seed}"
                final_config = self._generated_config(
                    primary,
                    name=final_name,
                    method="learned_qr",
                    parameterization=winner,
                    initialization=best_initialization,
                    learning_rate=best_lr,
                    loss=best_loss,
                    ratios=self.config.validation.target_ratios,
                    ranks=self.config.validation.candidate_ranks,
                    seed=seed,
                    samples=128,
                    sequence_length=1024,
                    evaluation_tasks=("hellaswag", "mmlu", "wikitext2", "c4"),
                    group_size=best_group_size,
                )
                final_task = self._pipeline_task(
                    final_config,
                    stage="final_confirmation",
                    name=final_name,
                    expected_hours=16,
                    priority=80,
                )
                self._run_required(state, (final_task,), f"final confirmation seed {seed}")
                self._prune_experiment_after(
                    state, (final_task,), f"final confirmation seed {seed}", final_name
                )

            scaling = self.config.model("scaling")
            if scaling is not None and self._remaining_hours(state) > 14:
                scaling_experiment = self._experiment("scaling")
                scaling_tasks = [
                    local_training_task(
                        self.repo_root,
                        scaling_experiment,
                        self.root,
                        stage="qwen3_32b_optional",
                        label=winner,
                        layer=layer,
                        rank=rank,
                        seed=2,
                        samples=64,
                        sequence_length=1024,
                        max_steps=self.config.optimization.short_steps,
                        initialization=best_initialization,
                        learning_rate=best_lr,
                        loss=best_loss,
                        priority=100,
                    )
                    for layer in (0, 16, 32, 43, 48, 63)
                    for rank in screen.ranks
                ]
                self._run_tasks(state, scaling_tasks)

            summary = state.summary()
            if summary.get("failed_fatal", 0):
                status = "failed"
            elif summary.get("failed_recoverable", 0) or summary.get("skipped_gate", 0):
                status = "partial"
            elif summary.get("skipped_budget", 0):
                status = "budget_exhausted"
            else:
                status = "complete"
        except CampaignInterrupted:
            status = "interrupted"
        except CampaignBudgetExhausted:
            status = "budget_exhausted"
        except Exception:
            status = "failed"
            self._snapshot(state, status)
            write_report(self.root, state, status=status)
            raise
        finally:
            self._snapshot(state, status)
            write_report(self.root, state, status=status)
            state.close()

    def status(self) -> dict[str, Any]:
        state_path = self.root / "campaign.sqlite3"
        if not state_path.exists():
            return {"campaign": self.config.name, "status": "not_started"}
        try:
            state = CampaignState(state_path, read_only=True)
        except sqlite3.OperationalError as error:
            snapshot_path = self.root / "campaign_status.json"
            if not snapshot_path.is_file():
                raise
            snapshot = json.loads(snapshot_path.read_text())
            snapshot["status_source"] = "json_snapshot"
            snapshot["sqlite_warning"] = str(error)
            return snapshot
        try:
            return {
                "campaign": self.config.name,
                "task_summary": state.summary(),
                "used_hours": self._used_hours(state),
                "remaining_hours": self._remaining_hours(state),
                "decisions": state.decisions(),
            }
        finally:
            state.close()

    def report(self) -> Path:
        state_path = self.root / "campaign.sqlite3"
        if not state_path.exists():
            raise FileNotFoundError(f"Campaign has not started: {state_path}")
        state = CampaignState(state_path, read_only=True)
        try:
            summary = state.summary()
            status_path = self.root / "campaign_status.json"
            status = "partial"
            if status_path.is_file():
                status = str(json.loads(status_path.read_text()).get("status", status))
            elif summary and summary.get("pending", 0) == 0:
                status = "complete"
            return write_report(self.root, state, status=status)
        finally:
            state.close()
