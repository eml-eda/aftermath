"""Typed configuration for autonomous multi-model campaigns."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _strings(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    return tuple(str(item) for item in value)


def _ints(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    return tuple(int(item) for item in value)


def _floats(value: Any, default: tuple[float, ...]) -> tuple[float, ...]:
    if value is None:
        return default
    return tuple(float(item) for item in value)


@dataclass(frozen=True)
class CampaignModel:
    name: str
    config_path: Path
    role: str


@dataclass(frozen=True)
class ScreeningConfig:
    layers: tuple[int, ...]
    ranks: tuple[int, ...]
    parameterizations: tuple[str, ...]
    representative_layer: int
    representative_rank: int
    seeds: tuple[int, ...]
    calibration_samples: int
    sequence_length: int
    max_steps: int
    initializations: tuple[str, ...]


@dataclass(frozen=True)
class OptimizationConfig:
    learning_rates: tuple[float, ...]
    losses: tuple[str, ...]
    short_steps: int
    long_steps: int


@dataclass(frozen=True)
class ValidationConfig:
    candidate_ranks: tuple[int, ...]
    target_ratios: tuple[float, ...]
    final_seeds: tuple[int, ...]
    quantization_bits: tuple[int, ...]


@dataclass(frozen=True)
class RefinementConfig:
    steps: int
    learning_rate: float
    batch_size: int
    weight_decay: float
    gradient_clip: float


@dataclass(frozen=True)
class CampaignConfig:
    name: str
    output_root: Path
    wall_clock_hours: float
    finalization_reserve_hours: float
    device: str
    failure_policy: str
    retention: str
    checkpoint_root: Path | None
    require_clean_git: bool
    min_free_gib: float
    models: tuple[CampaignModel, ...]
    screening: ScreeningConfig
    optimization: OptimizationConfig
    validation: ValidationConfig
    refinement: RefinementConfig
    source_path: Path

    @property
    def root(self) -> Path:
        return self.output_root / "campaigns" / self.name

    def model(self, role: str) -> CampaignModel | None:
        return next((model for model in self.models if model.role == role), None)

    @classmethod
    def from_toml(cls, path: str | Path) -> CampaignConfig:
        from aftermath_kv.paths import config_path

        source = config_path(path)
        with source.open("rb") as handle:
            raw = tomllib.load(handle)
        campaign = raw.get("campaign", {})
        model_values = raw.get("models", {})
        models = tuple(
            CampaignModel(
                name=str(name),
                config_path=(source.parent / str(value["config"])).resolve(),
                role=str(value["role"]),
            )
            for name, value in model_values.items()
        )
        screen = raw.get("screening", {})
        optimize = raw.get("optimization", {})
        validate = raw.get("validation", {})
        refinement = raw.get("refinement", {})
        config = cls(
            name=str(campaign.get("name", source.stem)),
            output_root=Path(campaign.get("output_root", "artifacts")).expanduser(),
            wall_clock_hours=float(campaign.get("wall_clock_hours", 168)),
            finalization_reserve_hours=float(campaign.get("finalization_reserve_hours", 2)),
            device=str(campaign.get("device", "0")),
            failure_policy=str(campaign.get("failure_policy", "hybrid")),
            retention=str(campaign.get("retention", "results_only")),
            checkpoint_root=(
                Path(str(campaign["checkpoint_root"])).expanduser().resolve()
                if campaign.get("checkpoint_root")
                else None
            ),
            require_clean_git=bool(campaign.get("require_clean_git", True)),
            min_free_gib=float(campaign.get("min_free_gib", 150)),
            models=models,
            screening=ScreeningConfig(
                layers=_ints(screen.get("layers"), (0, 9, 18, 27, 35)),
                ranks=_ints(screen.get("ranks"), (920, 816, 712)),
                parameterizations=_strings(
                    screen.get("parameterizations"),
                    (
                        "mlp_qr",
                        "direct_qr",
                        "direct_square_qr",
                        "pseudoinverse_ridge",
                        "pseudoinverse_soft_orthogonality",
                        "pseudoinverse_logdet_scale",
                        "untied",
                        "naive_tied",
                    ),
                ),
                representative_layer=int(screen.get("representative_layer", 18)),
                representative_rank=int(screen.get("representative_rank", 816)),
                seeds=_ints(screen.get("seeds"), (1, 2, 3)),
                calibration_samples=int(screen.get("calibration_samples", 64)),
                sequence_length=int(screen.get("sequence_length", 1024)),
                max_steps=int(screen.get("max_steps", 500)),
                initializations=_strings(
                    screen.get("initializations"), ("random_orthogonal",)
                ),
            ),
            optimization=OptimizationConfig(
                learning_rates=_floats(
                    optimize.get("learning_rates"), (1e-4, 3e-4, 1e-3, 3e-3, 5e-3)
                ),
                losses=_strings(
                    optimize.get("losses"),
                    (
                        "relative",
                        "per_token",
                        "layer_normalized",
                        "relative_cosine",
                        "relative_attention_aux",
                    ),
                ),
                short_steps=int(optimize.get("short_steps", 200)),
                long_steps=int(optimize.get("long_steps", 1000)),
            ),
            validation=ValidationConfig(
                candidate_ranks=_ints(validate.get("candidate_ranks"), (1024, 920, 816, 712)),
                target_ratios=_floats(validate.get("target_ratios"), (0.9, 0.8, 0.7)),
                final_seeds=_ints(validate.get("final_seeds"), (1, 2, 3)),
                quantization_bits=_ints(validate.get("quantization_bits"), (16, 8, 4)),
            ),
            refinement=RefinementConfig(
                steps=int(refinement.get("steps", 50)),
                learning_rate=float(refinement.get("learning_rate", 3e-4)),
                batch_size=int(refinement.get("batch_size", 1)),
                weight_decay=float(refinement.get("weight_decay", 0.0)),
                gradient_clip=float(refinement.get("gradient_clip", 1.0)),
            ),
            source_path=source,
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.wall_clock_hours <= self.finalization_reserve_hours:
            raise ValueError("Campaign budget must exceed its finalization reserve")
        if self.failure_policy != "hybrid":
            raise ValueError("Only the audited hybrid failure policy is supported")
        if self.retention not in {"results_only", "external_models"}:
            raise ValueError("retention must be results_only or external_models")
        if self.retention == "external_models" and self.checkpoint_root is None:
            raise ValueError("external_models retention requires checkpoint_root")
        roles = {model.role for model in self.models}
        if not {"primary", "secondary"}.issubset(roles):
            raise ValueError("Campaign requires primary and secondary models")
        for model in self.models:
            if not model.config_path.is_file():
                raise ValueError(f"Missing experiment config: {model.config_path}")
        if not self.screening.layers or not self.screening.ranks:
            raise ValueError("Screening layers and ranks cannot be empty")
        if self.screening.representative_layer not in self.screening.layers:
            raise ValueError("Representative layer must be in screening.layers")
        if self.screening.representative_rank not in self.screening.ranks:
            raise ValueError("Representative rank must be in screening.ranks")
        if self.refinement.steps <= 0 or self.refinement.batch_size <= 0:
            raise ValueError("Refinement steps and batch size must be positive")
        if self.refinement.learning_rate <= 0 or self.refinement.gradient_clip <= 0:
            raise ValueError("Refinement learning rate and gradient clip must be positive")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "output_root": str(self.output_root),
            "wall_clock_hours": self.wall_clock_hours,
            "finalization_reserve_hours": self.finalization_reserve_hours,
            "device": self.device,
            "failure_policy": self.failure_policy,
            "retention": self.retention,
            "require_clean_git": self.require_clean_git,
            "min_free_gib": self.min_free_gib,
            "models": [
                {"name": model.name, "config": str(model.config_path), "role": model.role}
                for model in self.models
            ],
            "screening": self.screening.__dict__,
            "optimization": self.optimization.__dict__,
            "validation": self.validation.__dict__,
        }
        if self.checkpoint_root is not None:
            payload["checkpoint_root"] = str(self.checkpoint_root)
        defaults = RefinementConfig(50, 3e-4, 1, 0.0, 1.0)
        if self.refinement != defaults:
            payload["refinement"] = self.refinement.__dict__
        return payload
