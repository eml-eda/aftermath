"""ReCalKV method adapter."""

from __future__ import annotations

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
        "--head_group_size",
        int(options.get("head_group_size", 4)),
        "--rank_block_size",
        int(options.get("rank_block_size", 32)),
        "--search",
        str(options.get("search", "fisher_uniform")),
        *_update_args(context),
    ]


def _ratios(context) -> list[float]:
    return as_list(context.options, "target_kv_ratios", (0.9, 0.8, 0.7, 0.6))


def fit(context) -> None:
    context.run_python("aftermath_kv.commands.recalkv_pipeline", "fit", *_common_args(context))


def select(context) -> None:
    for ratio in _ratios(context):
        context.run_python(
            "aftermath_kv.commands.recalkv_pipeline", "select", *_common_args(context), "--target_kv_ratio", ratio
        )


def build(context) -> None:
    options = context.options
    for ratio in _ratios(context):
        model_dir = context.paths.models / f"target_kv_ratio_{ratio}"
        context.run_python(
            "aftermath_kv.commands.recalkv_pipeline",
            "build",
            *_common_args(context),
            "--palu_config",
            context.paths.state / f"palu_config_target_{ratio}.json",
            "--save_dir",
            model_dir,
            "--num_iter",
            int(options.get("ovc_iterations", 1)),
            "--ovc_ridge",
            float(options.get("ovc_ridge", 1e-5)),
        )
        if not context.dry_run:
            import json

            method_config = json.loads((model_dir / "recalkv_config.json").read_text())
            write_artifact_manifest(
                model_dir,
                artifact_type="compressed_model",
                method_id="recalkv",
                model_id=context.config.model.model_id,
                model_revision=context.config.model.revision,
                method_config=method_config,
            )


def evaluate(context) -> None:
    variants = sorted(path for path in context.paths.models.iterdir() if path.is_dir())
    if not variants:
        raise FileNotFoundError(f"No ReCalKV models found in {context.paths.models}")
    for model_dir in variants:
        evaluate_model(context, model_dir, context.paths.results / model_dir.name)


register_method(
    MethodSpec(
        method_id="recalkv",
        display_name="ReCalKV",
        description="HSR key grouping with offline-calibrated, fused value compression",
        handlers={"fit": fit, "select": select, "build": build, "evaluate": evaluate},
    )
)
