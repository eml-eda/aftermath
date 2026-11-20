#!/usr/bin/env python3
"""Native Palu fit, rank-selection, and checkpoint-building entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.palu import (
    GroupedLowRankProjection,
    allocate_fisher_uniform_ranks,
    allocate_uniform_ranks,
    fuse_value_projection,
    grouped_projection_diagnostics,
    load_palu_config,
    save_palu_config,
    validate_group_size,
)
from aftermath_kv.models.attention_layout import (
    materialize_qkv,
    projection_input_module,
    projection_views,
)
from aftermath_kv.runtime.loading import copy_compatible_model_weights, palu_model_for_export
from aftermath_kv.runtime.memory import log_host_memory
from aftermath_kv.training.palu import finetune_decoder_outputs


def _load_calibration(args):
    loader, _ = get_loaders(
        args.calib_dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        seqlen=args.seqlen,
        model=args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    return loader


def _load_update(args):
    if args.update_dataset is None:
        return _load_calibration(args)
    loader, _ = get_loaders(
        args.update_dataset,
        nsamples=args.update_nsamples,
        seed=args.update_seed,
        seqlen=args.update_seqlen,
        model=args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    return loader


def fit(args) -> None:
    if getattr(args, "layerwise_phi_fit", False):
        from aftermath_kv.research.phi_streaming import fit as fit_phi
        fit_phi(args)
        return
    config = AutoConfig.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision
    )
    if config.model_type not in {"llama", "qwen3", "phi3"}:
        raise ValueError(f"Palu does not support model type {config.model_type!r}")
    validate_group_size(config.num_key_value_heads, args.head_group_size)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
        dtype=(
            torch.bfloat16 if device.type == "cuda" and config.model_type == "phi3"
            else torch.float16 if device.type == "cuda" else torch.float32
        ),
    ).to(device)
    model.config.use_cache = False
    model.train(False)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "qkv_proj"):
            layer.self_attn.qkv_proj.weight.requires_grad_(True)
        else:
            layer.self_attn.k_proj.weight.requires_grad_(True)
            layer.self_attn.v_proj.weight.requires_grad_(True)

    covariances = [
        torch.zeros(config.hidden_size, config.hidden_size, dtype=torch.float32)
        for _ in model.model.layers
    ]
    token_counts = [0] * len(covariances)
    handles = []
    for index, layer in enumerate(model.model.layers):

        def capture(_module, inputs, layer_index=index):
            values = inputs[0].detach().reshape(-1, config.hidden_size).float()
            covariances[layer_index].add_((values.T @ values).cpu())
            token_counts[layer_index] += values.shape[0]

        handles.append(projection_input_module(layer.self_attn).register_forward_pre_hook(capture))

    fisher_squares = [
        {
            "k": torch.zeros_like(projection_views(layer.self_attn).k_weight, dtype=torch.float32),
            "v": torch.zeros_like(projection_views(layer.self_attn).v_weight, dtype=torch.float32),
        }
        for layer in model.model.layers
    ]
    loader = _load_calibration(args)
    sample_count = 0
    for batch in loader:
        if sample_count >= args.nsamples:
            break
        input_ids = batch[0].to(device)
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        for index, layer in enumerate(model.model.layers):
            views = projection_views(layer.self_attn)
            if hasattr(layer.self_attn, "qkv_proj"):
                gradient = layer.self_attn.qkv_proj.weight.grad
                q_size = views.q_weight.shape[0]
                k_size = views.k_weight.shape[0]
                k_gradient = gradient[q_size : q_size + k_size]
                v_gradient = gradient[q_size + k_size :]
            else:
                k_gradient = layer.self_attn.k_proj.weight.grad
                v_gradient = layer.self_attn.v_proj.weight.grad
            fisher_squares[index]["k"].add_(k_gradient.float().square())
            fisher_squares[index]["v"].add_(v_gradient.float().square())
        model.zero_grad(set_to_none=True)
        sample_count += 1

    for handle in handles:
        handle.remove()
    if sample_count == 0:
        raise RuntimeError("Calibration loader produced no samples")
    fisher = [
        {kind: float((squares[kind] / sample_count).sqrt().mean().cpu()) for kind in ("k", "v")}
        for squares in fisher_squares
    ]

    state_dir = Path(args.state_dir)
    covariance_dir = state_dir / "covariance"
    covariance_dir.mkdir(parents=True, exist_ok=True)
    for index, covariance in enumerate(covariances):
        covariance.div_(max(token_counts[index], 1))
        torch.save(covariance, covariance_dir / f"layer_{index}.pt")
    (state_dir / "fisher.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": args.model,
                "revision": args.revision,
                "num_samples": sample_count,
                "sequence_length": args.seqlen,
                "layers": fisher,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def select(args) -> None:
    config = AutoConfig.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision
    )
    state_dir = Path(args.state_dir)
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    if args.search == "fisher_uniform":
        payload = json.loads((state_dir / "fisher.json").read_text())
        ranks, actual_ratio = allocate_fisher_uniform_ranks(
            payload["layers"],
            target_ratio=args.target_kv_ratio,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            group_size=args.head_group_size,
            block_size=args.rank_block_size,
        )
    elif args.search == "uniform":
        ranks, actual_ratio = allocate_uniform_ranks(
            config.num_hidden_layers,
            target_ratio=args.target_kv_ratio,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            group_size=args.head_group_size,
            block_size=args.rank_block_size,
        )
    else:
        raise ValueError(f"Unsupported Palu rank search {args.search!r}")
    save_palu_config(
        state_dir / f"palu_config_target_{args.target_kv_ratio}.json",
        layers=ranks,
        requested_ratio=args.target_kv_ratio,
        actual_ratio=actual_ratio,
        group_size=args.head_group_size,
        rank_block_size=args.rank_block_size,
        search=args.search,
    )
    print(f"Selected Palu ranks: requested={args.target_kv_ratio:.4f}, actual={actual_ratio:.4f}")


def build(args) -> None:
    if getattr(args, "streaming_phi_build", False):
        from aftermath_kv.research.phi_streaming import build as build_phi
        build_phi(args)
        return
    config = AutoConfig.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
        attn_implementation="eager",
    )
    palu_config = load_palu_config(args.palu_config)
    original = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=config,
        cache_dir=args.cache_dir,
        revision=args.revision,
        dtype=(torch.bfloat16 if config.model_type == "phi3" else torch.float16),
        device_map="cpu",
    )
    storage_dtype = torch.bfloat16 if config.model_type == "phi3" else torch.float16
    if config.model_type == "phi3":
        compressed = AutoModelForCausalLM.from_pretrained(
            args.model, config=config, cache_dir=args.cache_dir, revision=args.revision,
            dtype=storage_dtype, device_map="cpu",
        )
        from aftermath_kv.models.modeling_phi3_compressed import replace_with_palu
        replace_with_palu(compressed, palu_config)
    else:
        compressed = palu_model_for_export(config, palu_config, storage_dtype)
    copy_compatible_model_weights(original, compressed)
    log_host_memory("palu_weights_loaded")
    covariance_dir = Path(args.state_dir) / "covariance"
    factor_diagnostics = []

    for index, (source_layer, target_layer) in enumerate(
        zip(original.model.layers, compressed.model.layers, strict=True)
    ):
        ranks = palu_config["layers"][index]
        covariance = torch.load(
            covariance_dir / f"layer_{index}.pt", map_location="cpu", weights_only=True
        )
        target_attention = target_layer.self_attn
        source_attention = source_layer.self_attn
        _q_source, k_source, v_source = materialize_qkv(source_attention)
        target_attention.k_proj = GroupedLowRankProjection.from_linear_whiten(
            k_source, ranks["k"], covariance
        )
        target_attention.v_proj = GroupedLowRankProjection.from_linear_whiten(
            v_source, ranks["v"], covariance
        )
        fuse_value_projection(target_attention, source_attention.o_proj, target_attention.v_proj)
        factor_diagnostics.append(
            {
                "layer": index,
                "k": grouped_projection_diagnostics(
                    target_attention.k_proj, k_source, covariance
                ),
                "v": grouped_projection_diagnostics(
                    target_attention.v_proj, v_source, covariance
                ),
            }
        )
        log_host_memory("palu_layer_factorized", layer=index)

    palu_config["factor_diagnostics_before_refinement"] = factor_diagnostics
    if args.decoder_finetune:
        log_host_memory("palu_before_refinement")
        loader = _load_update(args)
        update_samples = args.update_nsamples or args.nsamples
        palu_config["decoder_finetune"] = finetune_decoder_outputs(
            original,
            compressed,
            loader,
            state_dir=args.state_dir,
            target_ratio=float(palu_config["requested_ratio"]),
            num_samples=update_samples,
            seed=args.seed,
            device=torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"),
            steps=args.finetune_steps,
            learning_rate=args.finetune_learning_rate,
            batch_size=args.finetune_batch_size,
            weight_decay=args.finetune_weight_decay,
            gradient_clip=args.gradient_clip,
            start_layer=args.finetune_start_layer,
            end_layer=min(args.finetune_end_layer, len(original.model.layers)),
            loss_kind=args.finetune_loss,
            output_lr_scale=args.finetune_output_lr_scale,
        )
        if (
            palu_config["decoder_finetune"]["accepted_layers"] == 0
            and not args.allow_no_finetune_improvement
        ):
            raise RuntimeError(
                "Decoder-output refinement accepted zero layers; refusing to export "
                "a model identical to native PALU. Inspect finetune diagnostics and "
                "retune the optimizer for this model."
            )

    if args.diagnostic_snapshot:
        from aftermath_kv.research.phi_rank_audit import save_pre_export_snapshot

        if config.model_type != "phi3":
            raise ValueError("Pre-export diagnostic snapshot currently supports Phi only")
        save_pre_export_snapshot(
            compressed, model_id=args.model, revision=args.revision,
            cache_dir=args.cache_dir, path=Path(args.diagnostic_snapshot),
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if config.model_type == "phi3":
        from aftermath_kv.models.modeling_phi3_compressed import attention_states
        config.save_pretrained(save_dir)
        torch.save(attention_states(compressed), save_dir / "phi3_attention_state.pt")
    else:
        compressed.save_pretrained(save_dir)
    AutoTokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision
    ).save_pretrained(save_dir)
    (save_dir / "palu_config.json").write_text(
        json.dumps(palu_config, indent=2, sort_keys=True) + "\n"
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("stage", choices=("fit", "select", "build"))
    result.add_argument("--model", required=True)
    result.add_argument("--revision")
    result.add_argument("--cache_dir", required=True)
    result.add_argument("--state_dir", required=True)
    result.add_argument("--device", default="0")
    result.add_argument("--calib_dataset", default="wikitext2")
    result.add_argument("--nsamples", type=int, default=128)
    result.add_argument("--seqlen", type=int, default=1024)
    result.add_argument("--seed", type=int, default=2)
    result.add_argument("--update_dataset")
    result.add_argument("--update_nsamples", type=int)
    result.add_argument("--update_seqlen", type=int)
    result.add_argument("--update_seed", type=int)
    result.add_argument("--head_group_size", type=int, default=4)
    result.add_argument("--rank_block_size", type=int, default=32)
    result.add_argument("--search", choices=("fisher_uniform", "uniform"), default="fisher_uniform")
    result.add_argument("--target_kv_ratio", type=float)
    result.add_argument("--palu_config")
    result.add_argument("--diagnostic_snapshot")
    result.add_argument("--save_dir")
    result.add_argument("--decoder_finetune", action="store_true")
    result.add_argument("--layerwise_phi_fit", action="store_true")
    result.add_argument("--streaming_phi_build", action="store_true")
    result.add_argument("--finetune_steps", type=int, default=50)
    result.add_argument("--finetune_learning_rate", type=float, default=3e-4)
    result.add_argument("--finetune_batch_size", type=int, default=1)
    result.add_argument("--finetune_weight_decay", type=float, default=0.0)
    result.add_argument("--finetune_loss", choices=("layer_normalized", "relative", "per_token"),
                        default="layer_normalized")
    result.add_argument("--finetune_output_lr_scale", type=float, default=1.0)
    result.add_argument("--gradient_clip", type=float, default=1.0)
    result.add_argument("--finetune_start_layer", type=int, default=0)
    result.add_argument("--finetune_end_layer", type=int, default=10_000)
    result.add_argument("--allow_no_finetune_improvement", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    from aftermath_kv.runtime.reproducibility import seed_everything
    seed_everything(args.seed)
    if args.stage == "fit":
        fit(args)
    elif args.stage == "select":
        if args.target_kv_ratio is None:
            raise ValueError("--target_kv_ratio is required for select")
        select(args)
    else:
        if not args.palu_config or not args.save_dir:
            raise ValueError("--palu_config and --save_dir are required for build")
        build(args)


if __name__ == "__main__":
    main()
