#!/usr/bin/env python3
"""Targeted full-rank equivalence diagnosis for the Phi PALU runtime."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.decomposition.palu import (
    GroupedLowRankProjection,
    fuse_value_projection,
    load_palu_config,
)
from aftermath_kv.models.modeling_phi3_compressed import (
    Phi3PaluAttention,
    initialize_q_from_source,
)


def _identity_projection(module: torch.nn.Linear, ranks: list[int]) -> GroupedLowRankProjection:
    """Represent a grouped linear projection exactly with identity up factors."""
    group_dim = module.out_features // len(ranks)
    if any(rank != group_dim for rank in ranks):
        raise ValueError("Identity diagnosis requires full rank in every group")
    result = GroupedLowRankProjection(
        module.in_features,
        group_dim,
        ranks,
        bias=module.bias is not None,
    ).to(device=module.weight.device, dtype=module.weight.dtype)
    result.down.weight.data.copy_(module.weight.data)
    identity = torch.eye(group_dim, device=module.weight.device, dtype=module.weight.dtype)
    result.up.data.copy_(identity.unsqueeze(0).expand(len(ranks), -1, -1))
    if module.bias is not None:
        result.bias.data.copy_(module.bias.data.view(len(ranks), group_dim))
    return result


def build_identity_attention(source: torch.nn.Module, config: Any, layer_idx: int, ranks: dict):
    """Build the PALU runtime with algebraically exact full-rank factors."""
    target = Phi3PaluAttention(config, layer_idx, ranks)
    _query, key, value = initialize_q_from_source(target, source)
    target.k_proj = _identity_projection(key, list(target.rank_k))
    target.v_proj = _identity_projection(value, list(target.rank_v))
    target.to(device=next(source.parameters()).device, dtype=next(source.parameters()).dtype)
    fuse_value_projection(target, source.o_proj, target.v_proj)
    target.eval()
    return target


def build_saved_attention(
    source: torch.nn.Module,
    config: Any,
    layer_idx: int,
    ranks: dict,
    state: dict[str, torch.Tensor],
):
    """Restore the exact attention sidecar used by normal Phi PALU evaluation."""
    target = Phi3PaluAttention(config, layer_idx, ranks)
    initialize_q_from_source(target, source)
    target.load_state_dict(state)
    target.to(device=next(source.parameters()).device, dtype=next(source.parameters()).dtype)
    target.eval()
    return target


def _metrics(reference: torch.Tensor, prediction: torch.Tensor) -> dict[str, float]:
    reference = reference.detach().float()
    prediction = prediction.detach().float()
    residual = prediction - reference
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(
        reference.double().reshape(1, -1), prediction.double().reshape(1, -1)
    ).item()
    reference_top = reference.argmax(dim=-1)
    prediction_top = prediction.argmax(dim=-1)
    return {
        "relative_l2": float(torch.linalg.vector_norm(residual) / denominator),
        "maximum_absolute_error": float(residual.abs().max()),
        "mean_absolute_error": float(residual.abs().mean()),
        "cosine_similarity": float(cosine),
        "top1_agreement": float((reference_top == prediction_top).float().mean()),
    }


def _load_model(args, config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        config=config,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    return model, device


@torch.inference_mode()
def _logits(model, input_ids):
    return model(input_ids=input_ids, use_cache=False).logits.detach().cpu()


def _release(model) -> None:
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    del model
    gc.collect()


def _write_reports(output_dir: Path, rows: list[dict[str, Any]], verdict: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with (output_dir / "equivalence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "equivalence.json").write_text(
        json.dumps({"rows": rows, "verdict": verdict}, indent=2, sort_keys=True) + "\n"
    )


def diagnose(args) -> None:
    output_dir = Path(args.output_dir)
    config = AutoConfig.from_pretrained(
        args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        attn_implementation="eager",
    )
    if config.model_type != "phi3":
        raise ValueError(f"Expected a phi3-family checkpoint, got {config.model_type!r}")
    payload = load_palu_config(args.palu_config)
    states = torch.load(args.attention_state, map_location="cpu", weights_only=True)
    num_layers = int(config.num_hidden_layers)
    if len(payload["layers"]) != num_layers or len(states) != num_layers:
        raise ValueError("PALU configuration/state layer count does not match the model")
    group_dim = args.head_group_size * int(
        getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    )
    if any(rank != group_dim for layer in payload["layers"] for rank in (*layer["k"], *layer["v"])):
        raise ValueError("The supplied PALU artifact is not full rank")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir
    )
    text = (args.prompt.strip() + " ") * max(args.sequence_length, 1)
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=args.sequence_length,
    )
    input_ids_cpu = encoded.input_ids
    if input_ids_cpu.shape[1] < min(args.sequence_length, 32):
        raise RuntimeError("Diagnostic prompt tokenized to an unexpectedly short sequence")

    baseline, device = _load_model(args, config)
    input_ids = input_ids_cpu.to(device)
    reference = _logits(baseline, input_ids)
    baseline_repeat = _logits(baseline, input_ids)
    rows: list[dict[str, Any]] = [
        {
            "mode": "native_repeat",
            "scope": "full_model",
            "layers_replaced": 0,
            **_metrics(reference, baseline_repeat),
        }
    ]
    _release(baseline)
    baseline = None

    prefixes = sorted({num_layers, *(min(max(value, 1), num_layers) for value in args.prefixes)})
    representative_layers = sorted(
        {min(max(value, 0), num_layers - 1) for value in args.representative_layers}
    )
    for mode in ("identity_bf16", "whitened_bf16"):
        model, device = _load_model(args, config)
        input_ids = input_ids_cpu.to(device)
        native_reload = _logits(model, input_ids)
        rows.append(
            {
                "mode": mode,
                "scope": "native_reload",
                "layers_replaced": 0,
                **_metrics(reference, native_reload),
            }
        )

        def make_target(
            layer_idx: int,
            source: torch.nn.Module,
            selected_mode: str = mode,
        ):
            ranks = payload["layers"][layer_idx]
            if selected_mode == "identity_bf16":
                return build_identity_attention(source, config, layer_idx, ranks)
            return build_saved_attention(source, config, layer_idx, ranks, states[layer_idx])

        for layer_idx in representative_layers:
            layer = model.model.layers[layer_idx]
            source = layer.self_attn
            layer.self_attn = make_target(layer_idx, source)
            prediction = _logits(model, input_ids)
            rows.append(
                {
                    "mode": mode,
                    "scope": f"single_layer_{layer_idx}",
                    "layers_replaced": 1,
                    **_metrics(reference, prediction),
                }
            )
            layer.self_attn = source

        next_prefix = iter(prefixes)
        target_prefix = next(next_prefix, None)
        for layer_idx, layer in enumerate(model.model.layers):
            layer.self_attn = make_target(layer_idx, layer.self_attn)
            replaced = layer_idx + 1
            if replaced == target_prefix:
                prediction = _logits(model, input_ids)
                rows.append(
                    {
                        "mode": mode,
                        "scope": f"prefix_{replaced}",
                        "layers_replaced": replaced,
                        **_metrics(reference, prediction),
                    }
                )
                target_prefix = next(next_prefix, None)
        _release(model)
        model = None

    final_identity = next(
        row
        for row in rows
        if row["mode"] == "identity_bf16" and row["scope"] == f"prefix_{num_layers}"
    )
    final_whitened = next(
        row
        for row in rows
        if row["mode"] == "whitened_bf16" and row["scope"] == f"prefix_{num_layers}"
    )
    identity_passed = (
        final_identity["relative_l2"] <= args.relative_tolerance
        and final_identity["top1_agreement"] >= args.top1_tolerance
    )
    whitened_passed = (
        final_whitened["relative_l2"] <= args.relative_tolerance
        and final_whitened["top1_agreement"] >= args.top1_tolerance
    )
    if not identity_passed:
        diagnosis = "runtime_or_fused_qkv_layout_failure"
    elif not whitened_passed:
        diagnosis = "whitening_factorization_or_bf16_precision_failure"
    else:
        diagnosis = "full_rank_equivalence_passed"
    verdict = {
        "diagnosis": diagnosis,
        "identity_passed": identity_passed,
        "whitened_passed": whitened_passed,
        "relative_tolerance": args.relative_tolerance,
        "top1_tolerance": args.top1_tolerance,
        "model": args.model,
        "revision": args.revision,
        "sequence_length": int(input_ids_cpu.shape[1]),
        "prefixes": prefixes,
        "representative_layers": representative_layers,
    }
    _write_reports(output_dir, rows, verdict)
    print(json.dumps(verdict, indent=2, sort_keys=True))
    print(f"Detailed results: {output_dir / 'equivalence.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--palu_config", required=True)
    parser.add_argument("--attention_state", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--head_group_size", type=int, default=5)
    parser.add_argument("--sequence_length", type=int, default=256)
    parser.add_argument("--prefixes", type=int, nargs="+", default=[1, 2, 4, 8, 20, 40])
    parser.add_argument("--representative_layers", type=int, nargs="+", default=[0, 20, 39])
    parser.add_argument("--relative_tolerance", type=float, default=0.01)
    parser.add_argument("--top1_tolerance", type=float, default=0.99)
    parser.add_argument(
        "--prompt",
        default="Full-rank compression should preserve the decoder output of this model.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    diagnose(parse_args())
