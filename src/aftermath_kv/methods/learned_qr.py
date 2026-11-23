"""LearnedQR method adapter."""

from __future__ import annotations

from aftermath_kv.methods.common import (
    as_list,
    evaluate_model,
    model_revision_args,
    model_variants,
    rank_csv,
    write_model_metadata,
)
from aftermath_kv.registry import MethodSpec, register_method

DEFAULT_RANKS = (920, 816, 712, 608, 512)


def _common_training_args(context) -> list[object]:
    options = context.options
    return [
        "--model",
        context.config.model.model_id,
        *model_revision_args(context),
        "--net",
        context.model_name,
        "--output_dir",
        context.paths.logs,
        "--cache_dir",
        context.config.model.cache_dir,
        "--dtype",
        context.config.model.dtype,
        "--bases_dir",
        context.paths.state / "bases",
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
        "--start_layer",
        int(options.get("start_layer", 0)),
        "--end_layer",
        int(options.get("end_layer", 10_000)),
        "--rank_k_list",
        rank_csv(options, "rank_k", DEFAULT_RANKS),
        "--rank_v_list",
        rank_csv(options, "rank_v", DEFAULT_RANKS),
    ]


def fit(context) -> None:
    options = context.options
    args = _common_training_args(context)
    args.extend(
        (
            "--method",
            "learned_qr",
            "--batch_size_k",
            int(options.get("batch_size_k", 1)),
            "--batch_size_v",
            int(options.get("batch_size_v", 8)),
            "--num_epochs",
            int(options.get("epochs", 50)),
            "--lr_k",
            float(options.get("learning_rate_k", 0.005)),
            "--lr_v",
            float(options.get("learning_rate_v", 0.005)),
            "--early_stopping_patience_k",
            int(options.get("patience_k", 5)),
            "--early_stopping_patience_v",
            int(options.get("patience_v", 10)),
        )
    )
    args.extend(
        (
            "--factor_parameterization",
            str(options.get("parameterization", "mlp_qr")),
            "--factor_initialization",
            str(options.get("initialization", "random_orthogonal")),
            "--factor_regularization",
            str(options.get("regularization", "ridge")),
            "--factor_regularization_weight",
            float(options.get("regularization_weight", 1e-3)),
            "--value_head_group_size",
            int(options.get("value_head_group_size", 1)),
            "--reconstruction_loss",
            str(options.get("reconstruction_loss", "relative")),
            "--weight_decay",
            float(options.get("weight_decay", 1e-4)),
            "--gradient_clip",
            float(options.get("gradient_clip", 1.0)),
            "--max_steps",
            int(options.get("max_steps", 0)),
            "--metrics_path",
            context.paths.logs / "training_metrics.jsonl",
        )
    )
    if bool(options.get("save_checkpoints", True)):
        args.extend(("--checkpoint_dir", context.paths.state / "checkpoints"))
    if bool(options.get("deterministic", True)):
        args.append("--deterministic")
    context.run_python("aftermath_kv.commands.main_training", *args)


def select(context) -> None:
    options = context.options
    mode = str(options.get("selection", "progressive_target"))
    args = _common_training_args(context)
    args.extend(
        (
            "--method",
            "grid_search",
            "--grid_search_mode",
            mode,
            "--batch_size_grid_search",
            int(options.get("selection_batch_size", 8)),
        )
    )
    if mode == "progressive_target":
        for ratio in as_list(options, "target_kv_ratios", (0.5, 0.6, 0.7, 0.8, 0.9)):
            context.run_python("aftermath_kv.commands.main_training", *args, "--target_kv_ratio", ratio)
    elif mode == "progressive":
        for budget in as_list(options, "error_budgets", (0.015, 0.03, 0.06, 0.09)):
            context.run_python("aftermath_kv.commands.main_training", *args, "--error_budget", budget)
    else:
        context.run_python("aftermath_kv.commands.main_training", *args)


def _build_one(context, strategy: str, label: str, extra_args: list[object]) -> None:
    model_dir = context.paths.models / label
    args: list[object] = [
        "--model",
        context.config.model.model_id,
        *model_revision_args(context),
        "--net",
        context.model_name,
        "--strategy",
        strategy,
        "--save_dir",
        model_dir,
        "--bases_dir",
        context.paths.state / "bases",
        "--cache_dir",
        context.config.model.cache_dir,
        "--output_dir",
        context.paths.logs,
        "--seed",
        context.config.seed,
        *extra_args,
    ]
    context.run_python("aftermath_kv.commands.build_compressed_model", *args)
    if not context.dry_run:
        write_model_metadata(context, model_dir)


def build(context) -> None:
    options = context.options
    strategy = str(options.get("selection", "progressive_target"))
    if strategy == "progressive_target":
        for ratio in as_list(options, "target_kv_ratios", (0.5, 0.6, 0.7, 0.8, 0.9)):
            _build_one(
                context,
                strategy,
                f"target_kv_ratio_{ratio}",
                ["--target_kv_ratio", ratio],
            )
    elif strategy in {"budget", "weighted_budget", "pareto", "progressive"}:
        for budget in as_list(options, "error_budgets", (0.015, 0.03, 0.06, 0.09)):
            _build_one(
                context,
                strategy,
                f"error_budget_{budget}",
                ["--error_budget", budget, "--full_rank_fallback"],
            )
    elif strategy == "uniform":
        for rank in as_list(options, "fixed_ranks", DEFAULT_RANKS):
            _build_one(
                context,
                strategy,
                f"uniform_rank_{rank}",
                ["--rank_k", rank, "--rank_v", rank],
            )
    else:
        raise ValueError(f"Unsupported LearnedQR selection strategy: {strategy}")


def evaluate(context) -> None:
    variants = model_variants(context)
    if not variants:
        raise FileNotFoundError(f"No LearnedQR models found in {context.paths.models}")
    for model_dir in variants:
        evaluate_model(context, model_dir, context.paths.results / model_dir.name)


register_method(
    MethodSpec(
        method_id="learned_qr",
        display_name="LearnedQR",
        description="Learned orthonormal low-rank KV-cache projections",
        handlers={"fit": fit, "select": select, "build": build, "evaluate": evaluate},
    )
)

