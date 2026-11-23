"""EigenAttention method adapter."""

from __future__ import annotations

from aftermath_kv.methods.common import (
    as_list,
    evaluate_model,
    model_revision_args,
    model_variants,
    write_model_metadata,
)
from aftermath_kv.registry import MethodSpec, register_method


def _uniform_ranks(context) -> list[tuple[float, int]]:
    from transformers import AutoConfig

    from aftermath_kv.runtime.loading import full_kv_rank

    config = AutoConfig.from_pretrained(
        context.config.model.model_id, cache_dir=context.config.model.cache_dir,
        revision=context.config.model.revision,
    )
    full_rank = full_kv_rank(config)
    heads = int(config.num_key_value_heads)
    ratios = as_list(context.options, "target_kv_ratios", (0.9, 0.8, 0.7, 0.6))
    return [(float(ratio), max(heads, round(float(ratio) * full_rank / heads) * heads)) for ratio in ratios]


def fit(context) -> None:
    options = context.options
    strategy = str(options.get("selection", "budget"))
    if strategy == "decoder_output":
        # Ratio-specific error-budget matching happens in build, not uniform SVD.
        return
    if strategy == "uniform":
        context.run_python(
            "aftermath_kv.reporting.extract_svd_bases",
            "--model", context.config.model.model_id,
            *model_revision_args(context),
            "--output_dir", context.paths.state / "bases",
            "--cache_dir", context.config.model.cache_dir,
            "--device", context.config.runtime.device,
            "--nsamples", context.config.calibration.num_samples,
            "--seqlen", context.config.calibration.sequence_length,
            "--calib_dataset", context.config.calibration.dataset,
            "--seed", context.config.seed,
        )
        return
    for budget in as_list(options, "error_budgets", (0.015, 0.03, 0.06, 0.09)):
        model_dir = context.paths.models / f"error_budget_{budget}"
        context.run_python(
            "aftermath_kv.commands.main_training", "--model", context.config.model.model_id,
            *model_revision_args(context), "--net", context.model_name, "--method", "eigen",
            "--output_dir", context.paths.logs, "--cache_dir", context.config.model.cache_dir,
            "--save_dir", model_dir, "--device", context.config.runtime.device,
            "--dtype", context.config.model.dtype, "--calib_dataset", context.config.calibration.dataset,
            "--nsamples", context.config.calibration.num_samples, "--seqlen", context.config.calibration.sequence_length,
            "--seed", context.config.seed, "--error_budget", budget,
            "--eigen_profile_report", context.paths.state / f"error_budget_{budget}.json",
        )
        if not context.dry_run:
            write_model_metadata(context, model_dir)


def build(context) -> None:
    strategy = str(context.options.get("selection", "budget"))
    if strategy == "decoder_output":
        for ratio in as_list(context.options, "target_kv_ratios", (0.9, 0.8, 0.7, 0.6)):
            model_dir = context.paths.models / f"target_kv_ratio_{ratio}"
            context.run_python(
                "aftermath_kv.commands.eigen_budget", "--model", context.config.model.model_id,
                *model_revision_args(context), "--net", context.model_name,
                "--cache_dir", context.config.model.cache_dir,
                "--state_dir", context.paths.state, "--save_dir", model_dir,
                "--output_dir", context.paths.logs, "--device", context.config.runtime.device,
                "--dtype", context.config.model.dtype,
                "--calib_dataset", context.config.calibration.dataset,
                "--nsamples", context.config.calibration.num_samples,
                "--seqlen", context.config.calibration.sequence_length, "--seed", context.config.seed,
                "--target_kv_ratio", ratio,
                "--max_trials", int(context.options.get("max_budget_trials", 12)),
                "--ratio_tolerance", float(context.options.get("ratio_tolerance", 0.01)),
            )
            if not context.dry_run:
                write_model_metadata(context, model_dir)
        return
    if strategy == "budget":
        return
    if strategy != "uniform":
        raise ValueError(f"Unsupported EigenAttention selection strategy: {strategy}")
    bases_dir = context.options.get("bases_dir", context.paths.state / "bases")
    for ratio, rank in _uniform_ranks(context):
        model_dir = context.paths.models / f"target_kv_ratio_{ratio}"
        context.run_python(
            "aftermath_kv.commands.build_eigen_model", "--model", context.config.model.model_id,
            *model_revision_args(context), "--net", context.model_name, "--bases_dir", bases_dir,
            "--save_dir", model_dir, "--cache_dir", context.config.model.cache_dir,
            "--output_dir", context.paths.logs, "--rank_k", rank, "--rank_v", rank,
            "--seed", context.config.seed,
        )
        if not context.dry_run:
            write_model_metadata(context, model_dir)


def evaluate(context) -> None:
    variants = model_variants(context)
    if not variants:
        raise FileNotFoundError(f"No EigenAttention models found in {context.paths.models}")
    for model_dir in variants:
        evaluate_model(context, model_dir, context.paths.results / model_dir.name)


register_method(
    MethodSpec(
        method_id="eigen",
        display_name="EigenAttention",
        description="Analytic SVD/PCA low-rank KV-cache projections",
        handlers={"fit": fit, "build": build, "evaluate": evaluate},
    )
)

