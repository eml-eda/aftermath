"""End-to-end Phi-4 full-rank PALU precision ablation."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.palu import GroupedLowRankProjection, fuse_value_projection
from aftermath_kv.models.attention_layout import materialize_qkv
from aftermath_kv.models.modeling_phi3_compressed import (
    Phi3PaluAttention,
    initialize_q_from_source,
)
from aftermath_kv.research.phi_equivalence import _metrics, build_identity_attention


def full_rank_factors(
    weight: torch.Tensor, covariance: torch.Tensor, group_dim: int,
    *, device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FP32 PALU factors, sharing the covariance decomposition across groups."""
    device = device or covariance.device
    covariance = covariance.to(device=device, dtype=torch.float32)
    covariance = (covariance + covariance.T) * 0.5
    diagonal_scale = covariance.diagonal().mean().abs().clamp_min(1.0)
    eye = torch.eye(covariance.shape[0], dtype=torch.float32, device=device)
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        try:
            scale = torch.linalg.cholesky(covariance + jitter * diagonal_scale * eye)
            break
        except torch.linalg.LinAlgError:
            continue
    else:
        raise ValueError("Calibration covariance is not numerically positive semidefinite")
    inverse_scale = torch.linalg.inv(scale)
    groups = weight.shape[0] // group_dim
    if groups * group_dim != weight.shape[0]:
        raise ValueError("Projection width is not divisible by group dimension")
    ups, downs = [], []
    for grouped_weight in weight.to(device=device, dtype=torch.float32).reshape(groups, group_dim, -1):
        u, singular, vh = torch.linalg.svd(grouped_weight @ scale, full_matrices=False)
        root = singular.sqrt()
        ups.append(u * root.unsqueeze(0))
        downs.append(root.unsqueeze(1) * (vh @ inverse_scale))
    return torch.stack(ups).cpu(), torch.stack(downs).cpu()


class UnfoldedValueOutput(nn.Module):
    """Reference V reconstruction followed by the original output projection."""

    def __init__(self, projection: GroupedLowRankProjection, original: nn.Linear, *,
                 num_query_heads: int, kv_repeats: int, head_dim: int) -> None:
        super().__init__()
        self.projection = projection
        self.original = original
        self.num_query_heads = num_query_heads
        self.kv_repeats = kv_repeats
        self.head_dim = head_dim

    def forward(self, compact: torch.Tensor) -> torch.Tensor:
        batch, length, _ = compact.shape
        rank = self.projection.latent_rank
        query_latents = compact.reshape(batch, length, self.num_query_heads, rank)
        kv_indices = torch.arange(self.num_query_heads, device=compact.device) // self.kv_repeats
        heads_per_group = self.projection.group_dim // self.head_dim
        group_indices = kv_indices // heads_per_group
        head_offsets = kv_indices % heads_per_group
        up = self.projection.up[
            group_indices[:, None],
            head_offsets[:, None] * self.head_dim
            + torch.arange(self.head_dim, device=compact.device)[None, :],
        ]
        values = torch.einsum("btqr,qdr->btqd", query_latents, up)
        return self.original(values.reshape(batch, length, -1))


class CastAttention(nn.Module):
    """Run one FP32 attention replacement inside a BF16 decoder stack."""

    def __init__(self, attention: Phi3PaluAttention) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        dtype = hidden_states.dtype
        output, weights = self.attention(hidden_states.float(), **kwargs)
        return output.to(dtype), weights


def _projection(
    source: nn.Linear, factors: tuple[torch.Tensor, torch.Tensor], *,
    dtype: torch.dtype, group_dim: int, device: torch.device,
) -> GroupedLowRankProjection:
    up, down = factors
    result = GroupedLowRankProjection(
        source.in_features, group_dim, [group_dim] * up.shape[0]
    ).to(device=device, dtype=dtype)
    result.up.data.copy_(up.to(device=device, dtype=dtype))
    result.down.weight.data.copy_(down.reshape(-1, source.in_features).to(device=device, dtype=dtype))
    return result


def build_whitened_attention(
    source: nn.Module, config, layer_idx: int,
    key_factors: tuple[torch.Tensor, torch.Tensor],
    value_factors: tuple[torch.Tensor, torch.Tensor], *,
    group_size: int, mode: str,
) -> nn.Module:
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    group_dim = group_size * head_dim
    groups = int(config.num_key_value_heads) // group_size
    ranks = {"k": [group_dim] * groups, "v": [group_dim] * groups}
    dtype = torch.float32 if mode == "whitened_fp32_unfolded" else torch.bfloat16
    device = next(source.parameters()).device
    target = Phi3PaluAttention(config, layer_idx, ranks)
    _, key, value = initialize_q_from_source(target, source)
    if mode.endswith("unfolded"):
        target.o_proj = nn.Identity()
    target.k_proj = _projection(key, key_factors, dtype=dtype, group_dim=group_dim, device=device)
    target.v_proj = _projection(value, value_factors, dtype=dtype, group_dim=group_dim, device=device)
    target.to(device=device, dtype=dtype)
    if mode.endswith("unfolded"):
        original_o = nn.Linear(
            source.o_proj.in_features, source.o_proj.out_features, bias=False,
            device=device, dtype=dtype,
        )
        original_o.weight.data.copy_(source.o_proj.weight.data.to(dtype))
        target.unfolded_value_output = UnfoldedValueOutput(
            target.v_proj, original_o, num_query_heads=int(config.num_attention_heads),
            kv_repeats=int(config.num_attention_heads) // int(config.num_key_value_heads),
            head_dim=head_dim,
        )
    else:
        fuse_value_projection(target, source.o_proj, target.v_proj)
    target.eval()
    return CastAttention(target) if dtype == torch.float32 else target


@torch.inference_mode()
def _run(model, batches: list[torch.Tensor], reference: list[torch.Tensor] | None = None):
    total_loss = 0.0
    total_tokens = 0
    layer_outputs: dict[int, torch.Tensor] = {}
    hooks = []
    for index, layer in enumerate(model.model.layers):
        def capture(_module, _inputs, output, _index=index):
            hidden = output[0] if isinstance(output, tuple) else output
            layer_outputs[_index] = hidden.detach().float().cpu()
        hooks.append(layer.register_forward_hook(capture))
    device = next(model.parameters()).device
    for batch in batches:
        ids = batch.to(device)
        logits = model(input_ids=ids, use_cache=False).logits.float()
        labels = ids[:, 1:]
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), labels.reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss)
        total_tokens += labels.numel()
    for hook in hooks:
        hook.remove()
    # The last batch is used for layer-wise comparisons in every mode.
    errors = {
        index: _metrics(reference[index], output)["relative_l2"]
        for index, output in layer_outputs.items()
    } if reference is not None else {}
    return total_loss / total_tokens, layer_outputs, errors


def diagnose(args: argparse.Namespace) -> None:
    config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        attn_implementation="eager",
    )
    if config.model_type != "phi3":
        raise ValueError("Expected Phi3-family model")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        config=config, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    loader, _ = get_loaders(
        "wikitext2", nsamples=args.samples, seed=args.seed, seqlen=args.sequence_length,
        model=args.model, cache_dir=args.cache_dir, revision=args.revision,
    )
    batches = [entry[0].cpu() for entry in loader[:args.samples]]
    native_nll, native_layers, _ = _run(model, batches)
    print(f"native NLL={native_nll:.6f}, PPL={math.exp(native_nll):.4f}", flush=True)
    original_attentions = [layer.self_attn for layer in model.model.layers]
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    group_dim = args.head_group_size * head_dim
    groups = int(config.num_key_value_heads) // args.head_group_size
    if groups * args.head_group_size != int(config.num_key_value_heads):
        raise ValueError("Head group size must divide KV head count")
    factors = []
    for index, source in enumerate(original_attentions):
        print(f"factorizing layer {index + 1}/{len(original_attentions)}", flush=True)
        covariance = torch.load(
            Path(args.covariance_dir) / f"layer_{index}.pt", map_location="cpu", weights_only=True
        )
        _, key, value = materialize_qkv(source)
        factors.append((
            full_rank_factors(key.weight.detach(), covariance, group_dim, device=device),
            full_rank_factors(value.weight.detach(), covariance, group_dim, device=device),
        ))
    rows = [{"mode": "native", "nll": native_nll, "perplexity": math.exp(native_nll),
             "max_layer_relative_l2": 0.0, "first_layer_over_1pct": ""}]
    modes = (
        "identity_bf16", "whitened_fp32_unfolded",
        "whitened_bf16_unfolded", "whitened_bf16_folded",
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        print(f"evaluating {mode}", flush=True)
        try:
            for index, layer in enumerate(model.model.layers):
                if mode == "identity_bf16":
                    ranks = {"k": [group_dim] * groups, "v": [group_dim] * groups}
                    target = build_identity_attention(original_attentions[index], config, index, ranks)
                else:
                    target = build_whitened_attention(
                        original_attentions[index], config, index, *factors[index],
                        group_size=args.head_group_size, mode=mode,
                    )
                layer.self_attn = target
            nll, _, errors = _run(model, batches, native_layers)
            first = next((index for index, error in errors.items() if error > 0.01), "")
            row = {"mode": mode, "nll": nll, "perplexity": math.exp(nll),
                   "max_layer_relative_l2": max(errors.values()), "first_layer_over_1pct": first}
            rows.append(row)
            (output_dir / f"layers_{mode}.json").write_text(json.dumps(errors, indent=2) + "\n")
            print(json.dumps(row), flush=True)
        finally:
            for layer, source in zip(model.model.layers, original_attentions, strict=True):
                layer.self_attn = source
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        with (output_dir / "fullrank_precision.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--covariance_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--head_group_size", type=int, default=5)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--sequence_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


if __name__ == "__main__":
    diagnose(parse_args())
