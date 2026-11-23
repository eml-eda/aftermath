"""PALU adapter; decoder-output refinement enables AfterMath."""

from __future__ import annotations

from pathlib import Path

from aftermath_kv.artifacts import write_artifact_manifest
from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.methods.common import as_list, evaluate_model, model_revision_args
from aftermath_kv.registry import MethodSpec, register_method


def _common_args(context) -> list[object]:
    options = context.options
    state_dir = options.get("shared_state_dir", context.paths.state)
    return [
        "--model",
        context.config.model.model_id,
        *model_revision_args(context),
        "--cache_dir",
        context.config.model.cache_dir,
        "--state_dir",
        state_dir,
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
        "--head_group_size",
        int(options.get("head_group_size", 4)),
        "--rank_block_size",
        int(options.get("rank_block_size", 32)),
        "--search",
        str(options.get("search", "fisher_uniform")),
    ]


def _ratios(context):
    return as_list(context.options, "target_kv_ratios", (0.5, 0.6, 0.7, 0.8, 0.9))


def fit(context) -> None:
    if context.config.model.family not in {"auto", "llama", "qwen3", "phi3"}:
        raise ValueError(f"Palu does not support family {context.config.model.family!r}")
    extra = ["--layerwise_phi_fit"] if context.options.get("layerwise_phi_fit", False) else []
    context.run_python("aftermath_kv.commands.palu_pipeline", "fit", *_common_args(context), *extra)


def select(context) -> None:
    for ratio in _ratios(context):
        context.run_python(
            "aftermath_kv.commands.palu_pipeline",
            "select",
            *_common_args(context),
            "--target_kv_ratio",
            ratio,
        )


def build(context) -> None:
    state_dir = Path(context.options.get("shared_state_dir", context.paths.state))
    for ratio in _ratios(context):
        model_dir = context.paths.models / f"target_kv_ratio_{ratio}"
        config_path = state_dir / f"palu_config_target_{ratio}.json"
        extra: list[object] = []
        if context.options.get("streaming_phi_build", False):
            extra.append("--streaming_phi_build")
        if bool(context.options.get("decoder_finetune", False)):
            update = context.config.update
            if update is not None:
                extra.extend(
                    (
                        "--update_dataset",
                        update.dataset,
                        "--update_nsamples",
                        update.num_samples,
                        "--update_seqlen",
                        update.sequence_length,
                        "--update_seed",
                        context.config.seed + update.seed_offset,
                    )
                )
            extra.extend(
                (
                    "--decoder_finetune",
                    "--finetune_steps",
                    int(context.options.get("finetune_steps", 50)),
                    "--finetune_learning_rate",
                    float(context.options.get("finetune_learning_rate", 3e-4)),
                    "--finetune_batch_size",
                    int(context.options.get("finetune_batch_size", 1)),
                    "--finetune_weight_decay",
                    float(context.options.get("finetune_weight_decay", 0.0)),
                    "--finetune_loss",
                    str(context.options.get("finetune_loss", "layer_normalized")),
                    "--finetune_output_lr_scale",
                    float(context.options.get("finetune_output_lr_scale", 1.0)),
                    "--gradient_clip",
                    float(context.options.get("gradient_clip", 1.0)),
                    "--finetune_start_layer",
                    int(context.options.get("finetune_start_layer", 0)),
                    "--finetune_end_layer",
                    int(context.options.get("finetune_end_layer", 10_000)),
                )
            )
        context.run_python(
            "aftermath_kv.commands.palu_pipeline",
            "build",
            *_common_args(context),
            "--palu_config",
            config_path,
            "--save_dir",
            model_dir,
            *extra,
        )
        if not context.dry_run:
            method_config = load_palu_config(model_dir)
            write_artifact_manifest(
                model_dir,
                artifact_type="compressed_model",
                method_id="palu",
                model_id=context.config.model.model_id,
                model_revision=context.config.model.revision,
                method_config=method_config,
            )


def evaluate(context) -> None:
    variants = sorted(path for path in context.paths.models.iterdir() if path.is_dir())
    if not variants:
        raise FileNotFoundError(f"No Palu models found in {context.paths.models}")
    for model_dir in variants:
        evaluate_model(context, model_dir, context.paths.results / model_dir.name)


register_method(
    MethodSpec(
        method_id="palu",
        display_name="PALU / AfterMath",
        description="Grouped low-rank KV cache; decoder_finetune enables AfterMath",
        handlers={"fit": fit, "select": select, "build": build, "evaluate": evaluate},
    )
)
