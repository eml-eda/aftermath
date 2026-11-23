"""Configuration-driven experiment orchestration."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aftermath_kv.artifacts import ArtifactPaths, write_run_manifest
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.environment import get_env
from aftermath_kv.paths import python_command, work_root
from aftermath_kv.registry import MethodSpec, get_method


@dataclass
class RunContext:
    config: ExperimentConfig
    method: MethodSpec
    paths: ArtifactPaths
    repo_root: Path
    dry_run: bool = False

    @property
    def options(self) -> dict[str, Any]:
        return self.config.options_for(self.method.method_id)

    @property
    def model_name(self) -> str:
        return str(self.options.get("model_name", self.config.model.model_id.rsplit("/", 1)[-1]))

    def environment(self) -> dict[str, str]:
        env = os.environ.copy()
        cache_dir = self.config.model.cache_dir
        env["HF_HOME"] = str(cache_dir.parent if cache_dir.name == "hub" else cache_dir)
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONHASHSEED"] = str(self.config.seed)
        env.setdefault("AFTERMATH_LOGGER", get_env("LOGGER", "none"))
        offline = "1" if self.config.model.offline else "0"
        env["HF_HUB_OFFLINE"] = offline
        env["HF_DATASETS_OFFLINE"] = offline
        env["TRANSFORMERS_OFFLINE"] = offline
        return env

    def run_python(self, script: str, *args: object) -> None:
        command = python_command(script, *args)
        print("$", " ".join(command))
        if self.dry_run:
            return
        subprocess.run(command, cwd=self.repo_root, env=self.environment(), check=True)

    def hardware_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "requested_device": self.config.runtime.device,
            "multi_gpu": self.config.runtime.multi_gpu,
            "requested_devices": list(self.config.runtime.devices),
        }
        try:
            import torch

            info.update(
                {
                    "torch_cuda_available": torch.cuda.is_available(),
                    "cuda_version": torch.version.cuda,
                    "gpu_count": torch.cuda.device_count(),
                    "gpus": [
                        torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
                    ],
                }
            )
        except ImportError:
            info["torch_cuda_available"] = False
        return info


def create_context(
    config: ExperimentConfig, method_id: str, *, dry_run: bool = False
) -> RunContext:
    repo_root = work_root()
    method = get_method(method_id)
    paths = ArtifactPaths.for_method(config.output_root, config.name, method.method_id)
    return RunContext(config, method, paths, repo_root, dry_run)


def describe_run(config: ExperimentConfig, selected_stage: str | None = None) -> dict[str, Any]:
    plan = {}
    stages = (selected_stage,) if selected_stage else config.stages
    for method_id in config.methods:
        spec = get_method(method_id)
        plan[method_id] = [stage for stage in stages if stage in spec.handlers]
    if selected_stage == "plot" or (selected_stage is None and "plot" in config.stages):
        plan["project"] = ["plot"]
    return plan


def run_pipeline(
    config: ExperimentConfig,
    *,
    selected_stage: str | None = None,
    selected_method: str | None = None,
    dry_run: bool = False,
) -> None:
    methods = (selected_method,) if selected_method else config.methods
    stages = (selected_stage,) if selected_stage else config.stages

    print(json.dumps({"experiment": config.name, "plan": describe_run(config, selected_stage)}, indent=2))
    if dry_run:
        return

    for method_id in methods:
        context = create_context(config, method_id)
        context.paths.create()
        write_run_manifest(context, "running")
        try:
            for stage in stages:
                if stage == "plot":
                    continue
                handler = context.method.handlers.get(stage)
                if handler is None:
                    if selected_stage:
                        raise ValueError(
                            f"{context.method.display_name} does not support the '{stage}' stage"
                        )
                    print(f"[{method_id}] {stage}: not applicable")
                    continue
                print(f"[{method_id}] {stage}")
                handler(context)
        except Exception:
            write_run_manifest(context, "failed")
            raise
        write_run_manifest(context, "complete")

    if "plot" in stages:
        run_plots(config, dry_run=False)


def run_plots(config: ExperimentConfig, *, dry_run: bool = False) -> None:
    repo_root = work_root()
    baseline = ArtifactPaths.for_method(config.output_root, config.name, "baseline").results
    eigen = ArtifactPaths.for_method(config.output_root, config.name, "eigen").results
    learned_qr = ArtifactPaths.for_method(config.output_root, config.name, "learned_qr").results
    palu = ArtifactPaths.for_method(config.output_root, config.name, "palu").results
    output = config.output_root / config.name / "plots"
    command = [
        *python_command("aftermath_kv.reporting.plot_results"),
        "--baseline_dir",
        str(baseline),
        "--eigen_dir",
        str(eigen),
        "--palu_dir",
        str(palu),
        "--learned_qr_dir",
        str(learned_qr),
        "--output_dir",
        str(output),
    ]
    print("$", " ".join(command))
    if not dry_run:
        subprocess.run(command, cwd=repo_root, check=True)

