"""Typed experiment configuration loaded from TOML."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_STAGES = ("fit", "select", "build", "evaluate", "plot")


def _csv_ints(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        value = value.split(",")
    return tuple(int(item) for item in value)


def _csv_strings(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        value = value.split(",")
    return tuple(str(item).strip() for item in value if str(item).strip())


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    revision: str | None = None
    family: str = "auto"
    cache_dir: Path = Path("~/.cache/huggingface/hub")
    offline: bool = False
    dtype: str = "float16"


@dataclass(frozen=True)
class CalibrationConfig:
    dataset: str = "wikitext2"
    num_samples: int = 128
    sequence_length: int = 1024


@dataclass(frozen=True)
class UpdateConfig:
    dataset: str
    num_samples: int
    sequence_length: int
    seed_offset: int = 10000


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "0"
    multi_gpu: bool = False
    devices: tuple[int, ...] = ()


@dataclass(frozen=True)
class EvaluationConfig:
    tasks: tuple[str, ...] = ("hellaswag", "piqa", "wikitext2")
    batch_size: int = 1
    num_fewshot: int = 0
    max_length: int = 2048
    limit: float | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    output_root: Path
    model: ModelConfig
    calibration: CalibrationConfig
    runtime: RuntimeConfig
    evaluation: EvaluationConfig
    methods: tuple[str, ...]
    stages: tuple[str, ...]
    update: UpdateConfig | None = None
    method_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    source_path: Path | None = None

    @classmethod
    def from_toml(cls, path: str | Path) -> ExperimentConfig:
        from aftermath_kv.paths import config_path

        source_path = config_path(path)
        with source_path.open("rb") as handle:
            raw = tomllib.load(handle)

        experiment = raw.get("experiment", {})
        model = raw.get("model", {})
        calibration = raw.get("calibration", {})
        update = raw.get("update")
        runtime = raw.get("runtime", {})
        evaluation = raw.get("evaluation", {})
        pipeline = raw.get("pipeline", {})

        config = cls(
            name=str(experiment.get("name", source_path.stem)),
            seed=int(experiment.get("seed", 2)),
            output_root=Path(experiment.get("output_root", "artifacts")).expanduser(),
            model=ModelConfig(
                model_id=str(model.get("id", "")),
                revision=model.get("revision"),
                family=str(model.get("family", "auto")).lower(),
                cache_dir=Path(
                    os.path.expandvars(str(model.get("cache_dir", "~/.cache/huggingface/hub")))
                ).expanduser(),
                offline=bool(model.get("offline", False)),
                dtype=str(model.get("dtype", "float16")),
            ),
            calibration=CalibrationConfig(
                dataset=str(calibration.get("dataset", "wikitext2")),
                num_samples=int(calibration.get("num_samples", 128)),
                sequence_length=int(calibration.get("sequence_length", 1024)),
            ),
            update=(
                UpdateConfig(
                    dataset=str(update.get("dataset", calibration.get("dataset", "wikitext2"))),
                    num_samples=int(update.get("num_samples", 256)),
                    sequence_length=int(update.get("sequence_length", 2048)),
                    seed_offset=int(update.get("seed_offset", 10000)),
                )
                if update is not None
                else None
            ),
            runtime=RuntimeConfig(
                device=str(runtime.get("device", "0")),
                multi_gpu=bool(runtime.get("multi_gpu", False)),
                devices=_csv_ints(runtime.get("devices"), ()),
            ),
            evaluation=EvaluationConfig(
                tasks=_csv_strings(evaluation.get("tasks"), ("hellaswag", "piqa", "wikitext2")),
                batch_size=int(evaluation.get("batch_size", 1)),
                num_fewshot=int(evaluation.get("num_fewshot", 0)),
                max_length=int(evaluation.get("max_length", 2048)),
                limit=(float(evaluation["limit"]) if evaluation.get("limit") is not None else None),
            ),
            methods=_csv_strings(pipeline.get("methods"), ("learned_qr",)),
            stages=_csv_strings(pipeline.get("stages"), ("fit", "select", "build", "evaluate")),
            method_options={str(k).lower(): dict(v) for k, v in raw.get("method", {}).items()},
            source_path=source_path,
        )
        config.validate()
        return config

    def validate(self) -> None:
        if not self.model.model_id:
            raise ValueError("[model].id is required")
        if self.model.family not in {"auto", "llama", "qwen3", "phi3"}:
            raise ValueError("[model].family must be auto, llama, qwen3, or phi3")
        if self.calibration.num_samples <= 0 or self.calibration.sequence_length <= 0:
            raise ValueError("Calibration sample count and sequence length must be positive")
        if self.update is not None and (
            self.update.num_samples <= 0 or self.update.sequence_length <= 0
        ):
            raise ValueError("Update sample count and sequence length must be positive")
        unknown_stages = set(self.stages) - set(SUPPORTED_STAGES)
        if unknown_stages:
            raise ValueError(f"Unknown pipeline stages: {sorted(unknown_stages)}")
        if not self.methods:
            raise ValueError("[pipeline].methods must contain at least one method")

    def options_for(self, method_id: str) -> dict[str, Any]:
        return dict(self.method_options.get(method_id, {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": {
                "name": self.name,
                "seed": self.seed,
                "output_root": str(self.output_root),
            },
            "model": {
                "id": self.model.model_id,
                "revision": self.model.revision,
                "family": self.model.family,
                "cache_dir": str(self.model.cache_dir),
                "offline": self.model.offline,
                "dtype": self.model.dtype,
            },
            "calibration": {
                "dataset": self.calibration.dataset,
                "num_samples": self.calibration.num_samples,
                "sequence_length": self.calibration.sequence_length,
            },
            **(
                {
                    "update": {
                        "dataset": self.update.dataset,
                        "num_samples": self.update.num_samples,
                        "sequence_length": self.update.sequence_length,
                        "seed_offset": self.update.seed_offset,
                    }
                }
                if self.update is not None
                else {}
            ),
            "runtime": {
                "device": self.runtime.device,
                "multi_gpu": self.runtime.multi_gpu,
                "devices": list(self.runtime.devices),
            },
            "evaluation": {
                "tasks": list(self.evaluation.tasks),
                "batch_size": self.evaluation.batch_size,
                "num_fewshot": self.evaluation.num_fewshot,
                "max_length": self.evaluation.max_length,
                "limit": self.evaluation.limit,
            },
            "pipeline": {"methods": list(self.methods), "stages": list(self.stages)},
            "method": self.method_options,
        }
