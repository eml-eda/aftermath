#!/usr/bin/env python3
"""Native ReCalKV fit, selection, and export entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import aftermath_kv.commands.palu_pipeline as palu_pipeline
from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.palu import (
    GroupedLowRankProjection,
    fuse_value_projection,
    load_palu_config,
)
from aftermath_kv.decomposition.recalkv import (
    calibrated_factors_from_covariance,
    cka_matrix,
    greedy_head_permutation,
    reorder_output_heads,
)
from aftermath_kv.models.attention_layout import materialize_qkv, projection_input_module
from aftermath_kv.runtime.loading import copy_compatible_model_weights, palu_model_for_export
from aftermath_kv.runtime.memory import log_host_memory


def _collect_update_covariances(args: argparse.Namespace) -> None:
    if args.update_dataset is None:
        return
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
        dtype=(
            torch.bfloat16 if device.type == "cuda" and "phi" in args.model.lower()
            else torch.float16 if device.type == "cuda" else torch.float32
        ),
    ).to(device)
    model.eval()
    model.config.use_cache = False
    hidden_size = int(model.config.hidden_size)
    covariances = [
        torch.zeros(hidden_size, hidden_size, dtype=torch.float32) for _ in model.model.layers
    ]
    token_counts = [0] * len(covariances)
    handles = []
    for index, layer in enumerate(model.model.layers):

        def capture(_module, inputs, layer_index=index):
            values = inputs[0].detach().reshape(-1, hidden_size).float()
            covariances[layer_index].add_((values.T @ values).cpu())
            token_counts[layer_index] += values.shape[0]

        handles.append(projection_input_module(layer.self_attn).register_forward_pre_hook(capture))
    loader, _ = get_loaders(
        args.update_dataset,
        nsamples=args.update_nsamples,
        seed=args.update_seed,
        seqlen=args.update_seqlen,
        model=args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    with torch.no_grad():
        for input_ids, _ in loader:
            # Covariance hooks observe projection inputs; LM vocabulary logits are
            # unnecessary and very large for 8K Qwen3-32B calibration sequences.
            model.model(input_ids=input_ids.to(device), use_cache=False)
    for handle in handles:
        handle.remove()
    output = Path(args.state_dir) / "update_covariance"
    output.mkdir(parents=True, exist_ok=True)
    for index, covariance in enumerate(covariances):
        covariance.div_(max(token_counts[index], 1))
        torch.save(covariance, output / f"layer_{index}.pt")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": args.update_dataset,
                "num_samples": args.update_nsamples,
                "sequence_length": args.update_seqlen,
                "seed": args.update_seed,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _covariance_scale(covariance: torch.Tensor) -> torch.Tensor:
    covariance = 0.5 * (covariance.float() + covariance.float().T)
    scale = covariance.diagonal().mean().abs().clamp_min(1.0)
    eye = torch.eye(covariance.shape[0], dtype=torch.float32)
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        factor, info = torch.linalg.cholesky_ex(covariance + jitter * scale * eye)
        if not torch.any(info):
            return factor
    raise torch.linalg.LinAlgError("Could not factor calibration covariance")


def _reordered_linear(module: nn.Linear, order: tuple[int, ...]) -> nn.Linear:
    result = nn.Linear(
        module.in_features,
        module.out_features,
        bias=module.bias is not None,
        device=module.weight.device,
        dtype=module.weight.dtype,
    )
    result.weight.data.copy_(reorder_output_heads(module.weight.data, order))
    if module.bias is not None:
        head_dim = module.out_features // len(order)
        result.bias.data.copy_(module.bias.view(len(order), head_dim)[list(order)].reshape(-1))
    return result


def _joint_projection(
    module: nn.Linear, left: torch.Tensor, right: torch.Tensor
) -> GroupedLowRankProjection:
    result = GroupedLowRankProjection(
        module.in_features, module.out_features, (right.shape[0],), bias=module.bias is not None
    ).to(dtype=module.weight.dtype)
    result.up.data[0].copy_(left)
    result.down.weight.data.copy_(right)
    if module.bias is not None:
        result.bias.data[0].copy_(module.bias.data)
    return result


@torch.no_grad()
def build(args: argparse.Namespace) -> None:
    config = AutoConfig.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision, attn_implementation="eager"
    )
    source_payload = load_palu_config(args.palu_config)
    payload = dict(source_payload)
    payload.update(
        {
            "method": "recalkv",
            "schema_version": 1,
            "decomposition": "hsr_ocmf",
            "ovc_iterations": args.num_iter,
            "ovc_ridge": args.ovc_ridge,
        }
    )
    original = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=config,
        cache_dir=args.cache_dir,
        revision=args.revision,
        dtype=(torch.bfloat16 if config.model_type == "phi3" else torch.float16),
        device_map="cpu",
    )
    # ReCalKV uses grouped HSR for K and one joint calibrated V factor.
    for layer in payload["layers"]:
        layer["v"] = [sum(layer["v"])]
    storage_dtype = torch.bfloat16 if config.model_type == "phi3" else torch.float16
    if config.model_type == "phi3":
        compressed = AutoModelForCausalLM.from_pretrained(
            args.model, config=config, cache_dir=args.cache_dir, revision=args.revision,
            dtype=storage_dtype, device_map="cpu",
        )
        from aftermath_kv.models.modeling_phi3_compressed import replace_with_palu
        replace_with_palu(compressed, payload)
    else:
        compressed = palu_model_for_export(config, payload, storage_dtype)
    copy_compatible_model_weights(original, compressed)
    log_host_memory("recalkv_weights_loaded")
    update_covariance_dir = Path(args.state_dir) / "update_covariance"
    covariance_dir = (
        update_covariance_dir
        if update_covariance_dir.is_dir()
        else Path(args.state_dir) / "covariance"
    )
    diagnostics = []
    for index, (source_layer, target_layer) in enumerate(
        zip(original.model.layers, compressed.model.layers, strict=True)
    ):
        covariance = torch.load(
            covariance_dir / f"layer_{index}.pt", map_location="cpu", weights_only=True
        )
        ranks = payload["layers"][index]
        source_attention = source_layer.self_attn
        target_attention = target_layer.self_attn
        _q_source, k_source, v_source = materialize_qkv(source_attention)
        whitened_k = k_source.weight.float() @ _covariance_scale(covariance)
        similarity = cka_matrix(whitened_k, config.num_key_value_heads)
        permutation = greedy_head_permutation(similarity, args.head_group_size)
        ranks["k_head_order"] = list(permutation.order)
        target_attention.k_head_order = permutation.order
        target_attention.k_head_inverse = permutation.inverse
        target_attention.k_proj = GroupedLowRankProjection.from_linear_whiten(
            _reordered_linear(k_source, permutation.order), ranks["k"], covariance
        )

        value_rank = ranks["v"][0]
        left, right = calibrated_factors_from_covariance(
            v_source.weight,
            covariance,
            value_rank,
            iterations=args.num_iter,
            ridge=args.ovc_ridge,
        )
        baseline_error = torch.sum(
            (v_source.weight.float() - left.float() @ right.float())
            @ covariance
            * (v_source.weight.float() - left.float() @ right.float())
        ).item()
        target_attention.v_proj = _joint_projection(v_source, left, right)
        fuse_value_projection(target_attention, source_attention.o_proj, target_attention.v_proj)
        diagnostics.append(
            {
                "layer": index,
                "k_head_order": list(permutation.order),
                "value_weighted_error": baseline_error,
            }
        )
        log_host_memory("recalkv_layer_factorized", layer=index)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "recalkv_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    (save_dir / "recalkv_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n"
    )
    if config.model_type == "phi3":
        from aftermath_kv.models.modeling_phi3_compressed import attention_states
        config.save_pretrained(save_dir)
        torch.save(attention_states(compressed), save_dir / "phi3_attention_state.pt")
    else:
        compressed.save_pretrained(save_dir)
    AutoTokenizer.from_pretrained(
        args.model, cache_dir=args.cache_dir, revision=args.revision
    ).save_pretrained(save_dir)


def parser() -> argparse.ArgumentParser:
    result = palu_pipeline.parser()
    result.description = "ReCalKV offline compression pipeline"
    result.add_argument("--num_iter", type=int, default=1)
    result.add_argument("--ovc_ridge", type=float, default=1e-5)
    return result


def main() -> None:
    args = parser().parse_args()
    from aftermath_kv.runtime.reproducibility import seed_everything
    seed_everything(args.seed)
    if args.stage == "fit":
        palu_pipeline.fit(args)
        _collect_update_covariances(args)
    elif args.stage == "select":
        palu_pipeline.select(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
