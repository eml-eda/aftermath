"""Diagnose full-rank Phi PALU factor rounding and value folding."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.decomposition.palu import _whitened_factorization
from aftermath_kv.models.attention_layout import materialize_qkv


def relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference = reference.float()
    candidate = candidate.float()
    return float(
        torch.linalg.vector_norm(candidate - reference)
        / torch.linalg.vector_norm(reference).clamp_min(1e-12)
    )


def attention_hidden_states(
    inputs: tuple[torch.Tensor, ...], kwargs: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Find attention inputs for both positional and keyword-style model calls."""
    hidden_states = kwargs.get("hidden_states")
    if hidden_states is None:
        if not inputs:
            raise ValueError("Attention hook received no hidden states")
        hidden_states = inputs[0]
    return hidden_states


def precision_metrics(
    weight: torch.Tensor,
    covariance: torch.Tensor,
    inputs: torch.Tensor,
    *,
    group_size: int,
    output_weight: torch.Tensor | None = None,
    gqa_repeats: int = 1,
    head_dim: int | None = None,
) -> dict[str, float]:
    """Compare FP32 and BF16 full-rank factors on real projection inputs.

    The factorized weight is grouped by contiguous KV heads. For values, the
    optional output matrix measures folded and unfused per-query-head outputs.
    """
    if weight.shape[0] % group_size or inputs.shape[-1] != weight.shape[1]:
        raise ValueError("Incompatible projection and grouping dimensions")
    group_dim = group_size
    head_dim = head_dim or group_dim
    if group_dim % head_dim:
        raise ValueError("Group dimension must be divisible by head dimension")
    heads_per_group = group_dim // head_dim
    groups = weight.shape[0] // group_dim
    weights = weight.float().reshape(groups, group_dim, -1)
    activations = inputs.float().reshape(-1, weight.shape[1])
    ups, downs = [], []
    for group in range(groups):
        up, down = _whitened_factorization(weights[group], covariance, group_dim)
        ups.append(up)
        downs.append(down)
    up32, down32 = torch.stack(ups), torch.stack(downs)
    up16, down16 = up32.bfloat16(), down32.bfloat16()
    reconstructed32 = torch.bmm(up32, down32).reshape_as(weight)
    reconstructed16 = torch.bmm(up16.float(), down16.float()).reshape_as(weight)
    reference_weight = weight.float()
    reference_output = activations @ reference_weight.T
    latent32 = torch.einsum("ni,gri->ngr", activations, down32)
    output32 = torch.einsum("ngr,gdr->ngd", latent32, up32).reshape_as(reference_output)
    latent16 = torch.einsum("ni,gri->ngr", activations, down16.float())
    output16 = torch.einsum("ngr,gdr->ngd", latent16, up16.float()).reshape_as(reference_output)
    result = {
        "fp32_weight_error": relative_error(reference_weight, reconstructed32),
        "bf16_factor_weight_error": relative_error(reference_weight, reconstructed16),
        "fp32_activation_error": relative_error(reference_output, output32),
        "bf16_factor_activation_error": relative_error(reference_output, output16),
        "up_abs_max": float(up32.abs().max()),
        "down_abs_max": float(down32.abs().max()),
    }
    if output_weight is not None:
        # Each query head sees one KV head. Folding happens after V expansion.
        kv_heads = groups * heads_per_group
        if output_weight.shape[1] != kv_heads * gqa_repeats * head_dim:
            raise ValueError("Output projection does not match GQA dimensions")
        native = torch.zeros(
            activations.shape[0], output_weight.shape[0], dtype=torch.float32
        )
        folded32 = torch.zeros_like(native)
        folded16 = torch.zeros_like(native)
        for query_head in range(kv_heads * gqa_repeats):
            kv_head = query_head // gqa_repeats
            group = kv_head // heads_per_group
            offset = kv_head % heads_per_group
            o_slice = output_weight[:, query_head * head_dim : (query_head + 1) * head_dim]
            native += reference_output[:, kv_head * head_dim : (kv_head + 1) * head_dim] @ o_slice.float().T
            up_slice32 = up32[group, offset * head_dim : (offset + 1) * head_dim]
            up_slice16 = up16[group, offset * head_dim : (offset + 1) * head_dim]
            native_up = latent32[:, group] @ up_slice32.T
            folded32 += native_up @ o_slice.float().T
            folded_weight16 = (o_slice.bfloat16() @ up_slice16).float()
            folded16 += latent16[:, group] @ folded_weight16.T
        result["fp32_value_fold_error"] = relative_error(native, folded32)
        result["bf16_value_fold_error"] = relative_error(native, folded16)
    return result


@torch.inference_mode()
def diagnose(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        attn_implementation="eager",
    )
    if config.model_type != "phi3":
        raise ValueError("This diagnostic is for Phi3/Phi-4 attention only")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        config=config, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir
    )
    tokens = tokenizer(
        (args.prompt + " ") * args.sequence_length,
        return_tensors="pt", truncation=True, max_length=args.sequence_length,
    ).input_ids.to(device)
    selected = sorted(set(args.layers))
    if any(index < 0 or index >= len(model.model.layers) for index in selected):
        raise ValueError("Selected layer is outside the model")
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for index in selected:
        def capture(_module, inputs, kwargs, _index=index):
            hidden_states = attention_hidden_states(inputs, kwargs)
            captured[_index] = hidden_states.detach().float().cpu()
        hooks.append(
            model.model.layers[index].self_attn.register_forward_pre_hook(
                capture, with_kwargs=True
            )
        )
    model(tokens, use_cache=False)
    for hook in hooks:
        hook.remove()
    rows = []
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    kv_heads = int(config.num_key_value_heads)
    repeats = int(config.num_attention_heads) // kv_heads
    for index in selected:
        source = model.model.layers[index].self_attn
        _, key, value = materialize_qkv(source)
        covariance = torch.load(
            Path(args.covariance_dir) / f"layer_{index}.pt",
            map_location="cpu", weights_only=True,
        )
        for pathway, projection in (("k", key), ("v", value)):
            metrics = precision_metrics(
                projection.weight.detach().cpu(), covariance, captured[index],
                group_size=args.head_group_size * head_dim,
                output_weight=(source.o_proj.weight.detach().cpu() if pathway == "v" else None),
                gqa_repeats=repeats,
                head_dim=head_dim,
            )
            rows.append({"layer": index, "pathway": pathway, **metrics})
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "factor_precision.json").write_text(json.dumps(rows, indent=2) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "factor_precision.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--covariance_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--head_group_size", type=int, default=1)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 20, 39])
    parser.add_argument("--sequence_length", type=int, default=128)
    parser.add_argument("--prompt", default="Full rank projection should preserve Phi attention.")
    return parser.parse_args()


if __name__ == "__main__":
    diagnose(parse_args())
