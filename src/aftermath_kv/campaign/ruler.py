"""Autonomous Qwen3-8B RULER campaign orchestration."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tomllib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from aftermath_kv.campaign.engine import (
    CampaignInterrupted,
    CampaignRunner,
    FatalCampaignError,
    _json_hash,
)
from aftermath_kv.campaign.overview import OVERVIEW_METHODS
from aftermath_kv.campaign.sota import SOTA_METHODS
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import TaskSpec, command_task
from aftermath_kv.evaluation.ruler import RULER_PROMPT_PROTOCOL, TASKS, _jsonl

RULER_RESULTS_DIRECTORY = f"results_{RULER_PROMPT_PROTOCOL}"

DEFAULT_RULER_METHODS = (
    OVERVIEW_METHODS[0],
    SOTA_METHODS[1],
    SOTA_METHODS[2],
    OVERVIEW_METHODS[2],
    SOTA_METHODS[0],
)
RULER_METHOD_BY_LABEL = {item[0]: item for item in (*OVERVIEW_METHODS, *SOTA_METHODS)}


class _RulerConfig:
    def __init__(self, values):
        self.samples = int(values.get("samples", 50))
        self.data_seed = int(values.get("data_seed", 42))
        self.calibration_seed = int(values.get("calibration_seed", 2))
        if "refinement_sequence_length" in values:
            self.refinement_sequence_length = int(values["refinement_sequence_length"])
        self.lengths = tuple(int(x) for x in values.get("lengths", [4096, 8192, 16384, 32768]))
        self.chunk_size = int(values.get("chunk_size", 512))
        self.eval_hours = float(values.get("eval_hours", 24))
        default_methods = [item[0] for item in DEFAULT_RULER_METHODS]
        self.method_ids = tuple(str(x) for x in values.get("methods", default_methods))
        self.include_baseline = bool(values.get("include_baseline", True))
        if self.samples <= 0 or self.chunk_size <= 0 or not self.lengths:
            raise ValueError("RULER samples, chunk size, and lengths must be positive")
        if getattr(self, "refinement_sequence_length", 1) <= 0:
            raise ValueError("RULER refinement sequence length must be positive")
        unknown = set(self.method_ids) - set(RULER_METHOD_BY_LABEL)
        if unknown:
            raise ValueError(f"Unknown RULER methods: {sorted(unknown)}")
        if not self.include_baseline and not self.method_ids:
            raise ValueError("RULER campaign must enable at least one model variant")

    @property
    def methods(self):
        return tuple(RULER_METHOD_BY_LABEL[name] for name in self.method_ids)


def _config(runner):
    with runner.config.source_path.open("rb") as handle:
        return _RulerConfig(tomllib.load(handle).get("ruler", {}))


def _previous_pilot_config_hash(runner: CampaignRunner, cfg: _RulerConfig) -> str | None:
    """Recognize only the previous pilot's DirectQR-containing method list."""
    if (
        runner.config.name != "ruler-qwen3-8b-pilot-v1"
        or cfg.method_ids != ("palu", "recalkv", "aftermath")
        or not cfg.include_baseline
    ):
        return None
    previous = {**vars(cfg), "method_ids": ("direct_qr", "palu", "aftermath", "recalkv")}
    return _json_hash({"campaign": runner.config.to_dict(), "ruler": previous})


def _task(
    runner: CampaignRunner,
    name: str,
    stage: str,
    command: list[str],
    hours: float,
    dependencies: tuple[str, ...] = (),
) -> TaskSpec:
    return command_task(
        name=name,
        stage=stage,
        command=command,
        repo_root=runner.repo_root,
        output_dir=runner.root / "tasks" / stage / name,
        expected_hours=hours,
        priority=50,
        fatal=True,
        dependencies=dependencies,
        metadata={"kind": "ruler"},
    )


def _eval_command(
    runner: CampaignRunner, model_path: str, model_type: str, output: Path, revision: str
) -> list[str]:
    cfg = _config(runner)
    experiment = runner._experiment("primary")
    return [
        sys.executable,
        "-m",
        "aftermath_kv.evaluation.ruler",
        "evaluate",
        "--model-path",
        model_path,
        "--model-type",
        model_type,
        "--revision",
        revision,
        "--cache-dir",
        str(experiment.model.cache_dir),
        "--device",
        runner.config.device,
        "--data-dir",
        str(runner.root / "data"),
        "--output-dir",
        str(output),
        "--samples",
        str(cfg.samples),
        "--chunk-size",
        str(cfg.chunk_size),
        "--lengths",
        *map(str, cfg.lengths),
    ]


def _aggregate(root: Path) -> None:
    records = []
    results_root = root / RULER_RESULTS_DIRECTORY
    pairs = {}
    for path in sorted(results_root.glob("**/predictions.jsonl")):
        label = path.relative_to(results_root).parts[0]
        observed = set()
        for row in _jsonl(path):
            key = row["length"], row["task"], row["index"]
            if key in observed:
                raise ValueError(f"Repeated RULER row: {label}/{key}")
            observed.add(key)
            identity = row["example_sha256"], row["references"]
            if key in pairs and pairs[key] != identity:
                raise ValueError("RULER methods did not receive identical examples")
            pairs[key] = identity
    for path in sorted(results_root.glob("**/task_scores.csv")):
        label, ratio = path.relative_to(results_root).parts[:2]
        with path.open() as handle:
            records.extend(
                {"method": label, "ratio": ratio, **row} for row in csv.DictReader(handle)
            )
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fields = (
        "method",
        "ratio",
        "length",
        "task",
        "category",
        "samples",
        "score",
        "mean_prompt_tokens",
        "total_seconds",
        "peak_gpu_memory_gib",
    )
    with (reports / "ruler_task_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["method"], row["ratio"], row["length"])].append(float(row["score"]))
    if any(len(values) != len(TASKS) for values in grouped.values()):
        raise ValueError("Cannot average incomplete RULER task coverage")
    with (reports / "ruler_summary.csv").open("w", newline="") as handle:
        fields2 = ("method", "ratio", "length", "tasks", "macro_score")
        writer = csv.DictWriter(handle, fieldnames=fields2)
        writer.writeheader()
        for (method, ratio, length), values in sorted(grouped.items()):
            writer.writerow(
                {
                    "method": method,
                    "ratio": ratio,
                    "length": length,
                    "tasks": len(values),
                    "macro_score": mean(values),
                }
            )


def _retain_models(runner: CampaignRunner, label: str, method_root: Path) -> None:
    models = method_root / "models"
    if runner.config.retention != "external_models":
        return
    if not models.is_dir():
        raise FatalCampaignError(f"Cannot retain missing RULER models: {models}")
    assert runner.config.checkpoint_root is not None
    destination = runner.config.checkpoint_root / runner.config.name / label
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(models, destination, dirs_exist_ok=True)
    (destination / "EXTERNAL_CHECKPOINT_COMPLETE").touch()


def _method_complete(runner: CampaignRunner, label: str, ratios: tuple[float, ...]) -> bool:
    if not all(
        (runner.root / RULER_RESULTS_DIRECTORY / label / str(ratio) / "COMPLETE").is_file()
        for ratio in ratios
    ):
        return False
    if runner.config.retention != "external_models":
        return True
    assert runner.config.checkpoint_root is not None
    return (
        runner.config.checkpoint_root
        / runner.config.name
        / label
        / "EXTERNAL_CHECKPOINT_COMPLETE"
    ).is_file()


def run_ruler_campaign(
    runner: CampaignRunner, *, dry_run: bool = False, resume_after_code_change: bool = False
) -> None:
    cfg, ratios = _config(runner), runner.config.validation.target_ratios
    experiment = runner._experiment("primary")
    if dry_run:
        variants = int(cfg.include_baseline) + len(cfg.methods) * len(ratios)
        print(
            json.dumps(
                {
                    "campaign": runner.config.name,
                    "model": experiment.model.model_id,
                    "methods": [
                        *(["baseline"] if cfg.include_baseline else []),
                        *cfg.method_ids,
                    ],
                    "ratios": ratios,
                    "lengths": cfg.lengths,
                    "tasks": list(TASKS),
                    "samples_per_task": cfg.samples,
                    "model_variants": variants,
                    "generations": variants * len(cfg.lengths) * len(TASKS) * cfg.samples,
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
        config_hash = _json_hash({"campaign": runner.config.to_dict(), "ruler": vars(cfg)})
        previous_hash = state.get_metadata("config_hash")
        if previous_hash not in {None, config_hash}:
            permitted_hash = _previous_pilot_config_hash(runner, cfg)
            if not (resume_after_code_change and previous_hash == permitted_hash):
                raise FatalCampaignError("RULER campaign configuration changed")
            state.record_decision(
                "ruler",
                "remove_direct_qr_v1",
                {"removed_method": "direct_qr", "previous_hash": previous_hash},
            )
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
        revision = experiment.model.revision or "main"
        prepare = _task(
            runner,
            "official-ruler-v1",
            "ruler_prepare",
            [
                sys.executable,
                "-m",
                "aftermath_kv.evaluation.ruler",
                "prepare",
                "--source-dir",
                str(runner.root / "ruler_source"),
                "--output-dir",
                str(runner.root / "data"),
                "--tokenizer",
                experiment.model.model_id,
                "--tokenizer-revision",
                revision,
                "--cache-dir",
                str(experiment.model.cache_dir),
                "--python",
                sys.executable,
                "--samples",
                str(cfg.samples),
                "--seed",
                str(cfg.data_seed),
                "--lengths",
                *map(str, cfg.lengths),
            ],
            2,
        )
        runner._run_required(state, (prepare,), "RULER data preparation")
        baseline_output = runner.root / RULER_RESULTS_DIRECTORY / "baseline" / "1.0"
        baseline = _task(
            runner,
            "baseline",
            "ruler_eval",
            _eval_command(runner, experiment.model.model_id, "baseline", baseline_output, revision),
            cfg.eval_hours,
            (prepare.task_id,),
        )
        if cfg.include_baseline:
            runner._run_required(state, (baseline,), "RULER baseline")
        for label, method, parameterization, initialization, rate, refined in cfg.methods:
            if _method_complete(runner, label, ratios):
                continue
            name = f"{label}-seed_{cfg.calibration_seed}"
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
                seed=cfg.calibration_seed,
                samples=experiment.calibration.num_samples,
                sequence_length=experiment.calibration.sequence_length,
                group_size=4 if method in {"palu", "recalkv"} else 1,
                evaluation_tasks=(),
                palu_search="fisher_uniform",
                palu_decoder_finetune=refined,
                palu_finetune_steps=runner.config.refinement.steps,
                palu_finetune_learning_rate=runner.config.refinement.learning_rate,
                palu_finetune_batch_size=runner.config.refinement.batch_size,
                palu_finetune_weight_decay=runner.config.refinement.weight_decay,
                palu_gradient_clip=runner.config.refinement.gradient_clip,
                update_sequence_length=(
                    getattr(cfg, "refinement_sequence_length", None) if refined else None
                ),
                pipeline_stages=("fit", "select", "build"),
            )
            build = runner._pipeline_task(
                config_path, stage="ruler_build", name=name, expected_hours=24, priority=20
            )
            model_paths = tuple(
                runner.root / "experiments" / name / method / "models" / f"target_kv_ratio_{ratio}"
                for ratio in ratios
            )
            if state.status(build.task_id) == "succeeded" and any(
                not path.is_dir() for path in model_paths
            ):
                build = replace(
                    build,
                    name=f"{name}-restore-{RULER_PROMPT_PROTOCOL}",
                    metadata={**build.metadata, "restore_for": RULER_PROMPT_PROTOCOL},
                )
            runner._run_required(state, (build,), f"build {label}")
            _retain_models(runner, label, runner.root / "experiments" / name / method)
            evals = []
            for ratio in ratios:
                model_path = (
                    runner.root
                    / "experiments"
                    / name
                    / method
                    / "models"
                    / f"target_kv_ratio_{ratio}"
                )
                output = runner.root / RULER_RESULTS_DIRECTORY / label / str(ratio)
                evals.append(
                    _task(
                        runner,
                        f"{label}-{ratio}",
                        "ruler_eval",
                        _eval_command(runner, str(model_path), method, output, revision),
                        cfg.eval_hours,
                        (prepare.task_id, build.task_id),
                    )
                )
            runner._run_required(state, evals, f"RULER {label}")
            method_root = runner.root / "experiments" / name / method
            for child in ("models", "state"):
                if (method_root / child).is_dir():
                    shutil.rmtree(method_root / child)
        _aggregate(runner.root)
        (runner.root / "reports" / "CAMPAIGN_COMPLETE").touch()
        runner._snapshot(state, "complete")
    except CampaignInterrupted:
        runner._snapshot(state, "interrupted")
    except Exception:
        runner._snapshot(state, "failed")
        raise
    finally:
        state.close()
