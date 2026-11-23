"""Matched-calibration-budget MatryoshkaKV method adapter."""

from __future__ import annotations

import json

from aftermath_kv.artifacts import write_artifact_manifest
from aftermath_kv.methods.common import as_list, evaluate_model, model_revision_args
from aftermath_kv.registry import MethodSpec, register_method


def _update_args(context) -> list[object]:
    update = context.config.update
    if update is None:
        return []
    return [
        "--update_dataset",
        update.dataset,
        "--update_nsamples",
        update.num_samples,
        "--update_seqlen",
        update.sequence_length,
        "--update_seed",
        context.config.seed + update.seed_offset,
    ]


def _common_args(context) -> list[object]:
    options = context.options
    return [
        "--model",
        context.config.model.model_id,
        *model_revision_args(context),
        "--cache_dir",
        context.config.model.cache_dir,
        "--state_dir",
        context.paths.state,
        "--device",
        context.config.runtime.device,
        "--calib_dataset",
        context.config.calibration.dataset,
        "--nsamples",
        context.config.calibration.num_samples,
        "--seqlen",
        context.config.calibration.sequence_length,
        "--seed",
        context.config.seed,
        "--steps",
        int(options.get("steps", 128)),
        "--learning_rate",
        float(options.get("learning_rate", 1e-4)),
        "--weight_decay",
        float(options.get("weight_decay", 0.0)),
        "--gradient_clip",
        float(options.get("gradient_clip", 1.0)),
        "--rank_levels",
        int(options.get("rank_levels", 8)),
        "--temperature",
        float(options.get("temperature", 1.0)),
        "--kl_weight",
        float(options.get("kl_weight", 0.25)),
        "--ce_weight",
        float(options.get("ce_weight", 0.75)),
        *(
            ["--gradient_checkpointing"]
            if bool(options.get("gradient_checkpointing", False))
            else []
        ),
        *_update_args(context),
    ]


def _ratios(context) -> list[float]:
    return as_list(context.options, "target_kv_ratios", (0.9, 0.8, 0.7, 0.6))


def fit(context) -> None:
    context.run_python("aftermath_kv.commands.matryoshka_native", "fit", *_common_args(context))


def select(context) -> None:
    for ratio in _ratios(context):
        context.run_python(
            "aftermath_kv.commands.matryoshka_native",
            "select",
            *_common_args(context),
            "--target_kv_ratio",
            ratio,
        )


def build(context) -> None:
    for ratio in _ratios(context):
        model_dir = context.paths.models / f"target_kv_ratio_{ratio}"
        config_path = context.paths.state / f"matryoshka_config_target_{ratio}.json"
        context.run_python(
            "aftermath_kv.commands.matryoshka_native",
            "build",
            *_common_args(context),
            "--method_config",
            config_path,
            "--save_dir",
            model_dir,
        )
        if not context.dry_run:
            method_config = json.loads((model_dir / "matryoshka_config.json").read_text())
            write_artifact_manifest(
                model_dir,
                artifact_type="compressed_model",
                method_id="matryoshka_kv",
                model_id=context.config.model.model_id,
                model_revision=context.config.model.revision,
                method_config=method_config,
            )


def evaluate(context) -> None:
    variants = sorted(path for path in context.paths.models.iterdir() if path.is_dir())
    if not variants:
        raise FileNotFoundError(f"No MatryoshkaKV models found in {context.paths.models}")
    for model_dir in variants:
        evaluate_model(context, model_dir, context.paths.results / model_dir.name)


register_method(
    MethodSpec(
        method_id="matryoshka_kv",
        display_name="MatryoshkaKV (matched budget)",
        description="Nested PCA/Cayley projections trained with global KL/CE distillation",
        handlers={"fit": fit, "select": select, "build": build, "evaluate": evaluate},
    )
)
