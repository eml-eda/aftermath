"""Diagnostic-only decomposition of a single paged decode attention call."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def tensor_error(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a, b = actual.double(), expected.double()
    if a.shape != b.shape:
        raise ValueError("Diagnostic tensors must have identical shapes")
    delta = a - b
    return {
        "relative_l2": float(delta.norm() / b.norm().clamp_min(1e-30)),
        "maximum_absolute_error": float(delta.abs().max()),
        "exact_fraction": float((a == b).double().mean()),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
    }


def score_bridge(raw_scores: torch.Tensor, values: torch.Tensor, scale: float):
    """Diagnostic CUTLASS softmax/PV on supplied FP32 scores, not a backend.

    Encode a scalar score in three FP16 products, avoiding the FP16-only bias
    API's score truncation. This changes QK geometry and must be checked against
    the reference; it is an isolation tool, not a production attention kernel.
    """
    heads, length = raw_scores.shape
    encoded = torch.zeros(1, heads, length, 8, device=values.device, dtype=values.dtype)
    query = torch.zeros(1, heads, 1, 8, device=values.device, dtype=values.dtype)
    residual = raw_scores.float().clone()
    for index, weight in enumerate((1.0, 2**-7, 2**-14)):
        query[..., index] = weight
        component = (residual / weight).to(values.dtype)
        encoded[0, ..., index] = component
        residual = residual - component.float() * weight
    output = F.scaled_dot_product_attention(query, encoded, values, scale=scale)
    recovered = (query.double() @ encoded.double().transpose(-1, -2)).squeeze(0).squeeze(1)
    return output, recovered.float()


@torch.inference_mode()
def inspect(owner, query, cache, metadata, dense_keys, actual, arithmetic, splits, materialized):
    """Report identities/controls; no captured buffers are used by production."""
    from palu_vllm.kernels import paged_decode_gqa
    from palu_vllm.numerics import paged_sdpa
    from palu_vllm.reference import rotate

    options = dict(
        kv_heads=owner.kv_heads,
        groups_v=owner.groups_v,
        rank_v=owner.rank_v,
        norm_weight=owner.k_norm.weight if owner.k_norm else None,
        bias=owner.k_proj.bias,
        eps=owner.eps,
        rope_scaling=owner.rope_scaling,
        arithmetic=arithmetic,
        splits=splits,
        dense_keys=dense_keys if materialized else None,
    )
    args = (
        query,
        cache,
        metadata.block_table,
        metadata.query_start_loc,
        metadata.seq_lens,
        owner.k_proj.up,
        owner.inv_freq,
    )
    captured = {}
    instrumented = paged_decode_gqa(*args, capture=captured, **options)
    length = dense_keys.shape[0]
    times = torch.arange(length, device=query.device)
    pages = metadata.block_table[0, times // cache.shape[2]].long()
    states = cache[pages, 0, times % cache.shape[2]]
    width_k = owner.groups_k * owner.rank_k
    kv = torch.arange(owner.heads, device=query.device) // (owner.heads // owner.kv_heads)
    vg = kv // (owner.kv_heads // owner.groups_v)
    values = states[:, width_k:].reshape(length, owner.groups_v, owner.rank_v)[:, vg]
    values = values.transpose(0, 1).unsqueeze(0).contiguous()
    q = query.transpose(0, 1).unsqueeze(0).contiguous()

    raw = torch.einsum(
        "tgr,gdr->tgd",
        states[:, :width_k].reshape(length, owner.groups_k, owner.rank_k),
        owner.k_proj.up,
    )
    if owner.k_proj.bias is not None:
        raw = raw + owner.k_proj.bias
    raw = raw.reshape(length, owner.kv_heads, owner.dim)

    def normalize(keys):
        if owner.k_norm is None:
            return keys
        normalized = keys.float()
        normalized = normalized * torch.rsqrt(
            normalized.square().mean(-1, keepdim=True) + owner.eps
        )
        return normalized.to(query.dtype) * owner.k_norm.weight

    source_norm = normalize(raw)
    same_raw_norm = normalize(captured["raw_keys"].to(query.dtype))
    same_norm_rope = rotate(
        captured["normalized_keys"].to(query.dtype),
        times.unsqueeze(-1),
        owner.inv_freq,
        owner.rope_scaling,
    )

    def expand_keys(keys):
        return keys.to(query.dtype)[:, kv].transpose(0, 1).unsqueeze(0).contiguous()

    k = expand_keys(dense_keys)
    fused_k = expand_keys(captured["keys"])
    selected = F.scaled_dot_product_attention(q, k, values, scale=owner.dim**-0.5)
    efficient, efficient_lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, values, None, True, scale=owner.dim**-0.5
    )
    same_fused_keys = F.scaled_dot_product_attention(q, fused_k, values, scale=owner.dim**-0.5)
    scores64 = torch.matmul(q.double(), k.double().transpose(-1, -2)).squeeze(0).squeeze(1)
    scores64 = scores64 * owner.dim**-0.5
    fused_scores64 = (
        torch.matmul(q.double(), fused_k.double().transpose(-1, -2)).squeeze(0).squeeze(1)
    )
    fused_scores64 = fused_scores64 * owner.dim**-0.5
    kernel_lse = captured["split_lse"][:, 0].double().logsumexp(0)
    # Reweight tile-local probabilities into the global normalizer, retaining
    # the actual FP16/BF16 probability cast used by the tensor-core PV product.
    tile_size = (
        128
        if arithmetic.startswith("efficient_cutlass")
        else (64 if arithmetic.startswith("efficient") else 32)
    )
    tile_max = torch.nan_to_num(captured["state"][..., 0], nan=-float("inf"))
    tile_max = tile_max.amax(0)[:, times // tile_size].double()
    probabilities = captured["probabilities"]
    high = probabilities.to(query.dtype).float()
    quantized = high
    if arithmetic == "compensated":
        quantized = high + (probabilities - high).to(query.dtype).float()
    effective = quantized.double() * torch.exp(tile_max - kernel_lse[:, None])
    replay = torch.matmul(effective[:, None], values.squeeze(0).double()).squeeze(1)
    final = instrumented.squeeze(0)

    # V = columns of identity: isolate individual probabilities without changing
    # attention geometry or running a long value reduction.
    identity_cache = cache.clone()
    basis = torch.zeros(
        length, owner.groups_v, owner.rank_v, device=query.device, dtype=query.dtype
    )
    columns = torch.arange(min(length, owner.rank_v), device=query.device)
    basis[columns, :, columns] = 1
    identity_cache[pages, 0, times % cache.shape[2], width_k:] = basis.flatten(1)
    identity_args = (query, identity_cache, *args[2:])
    identity_actual = paged_decode_gqa(*identity_args, **options)
    identity_expected = paged_sdpa(
        owner, query, identity_cache, metadata, torch.empty_like(identity_actual)
    )
    actual_columns = [identity_actual[..., : min(length, owner.rank_v)]]
    expected_columns = [identity_expected[..., : min(length, owner.rank_v)]]
    for start in range(owner.rank_v, length, owner.rank_v):
        basis.zero_()
        count = min(owner.rank_v, length - start)
        columns = torch.arange(count, device=query.device)
        basis[start + columns, :, columns] = 1
        identity_cache[pages, 0, times % cache.shape[2], width_k:] = basis.flatten(1)
        actual_block = paged_decode_gqa(*identity_args, **options)
        expected_block = paged_sdpa(
            owner, query, identity_cache, metadata, torch.empty_like(actual_block)
        )
        actual_columns.append(actual_block[..., :count])
        expected_columns.append(expected_block[..., :count])
    identity_all_actual = torch.cat(actual_columns, -1)
    identity_all_expected = torch.cat(expected_columns, -1)
    # Restore the first identity block for the same-key control below.
    basis.zero_()
    columns = torch.arange(min(length, owner.rank_v), device=query.device)
    basis[columns, :, columns] = 1
    identity_with_fused_keys = F.scaled_dot_product_attention(
        q, fused_k, basis[:, vg].transpose(0, 1).unsqueeze(0).contiguous(), scale=owner.dim**-0.5
    )
    efficient_lse = efficient_lse[0, :, 0]
    report = {
        "compiled_kernel": {
            key: int(captured[key])
            for key in ("mma_k8_instructions", "mma_k16_instructions", "registers", "spills")
        },
        "instrumentation_vs_production": tensor_error(instrumented, actual),
        "fused_keys_vs_torch": tensor_error(captured["keys"], dense_keys),
        "raw_keys_vs_torch": tensor_error(captured["raw_keys"], raw),
        "normalized_keys_vs_torch": tensor_error(captured["normalized_keys"], source_norm),
        "normalization_same_raw_keys": tensor_error(captured["normalized_keys"], same_raw_norm),
        "rope_same_normalized_keys": tensor_error(captured["onchip_keys"], same_norm_rope),
        "scores_vs_float64_source_keys": tensor_error(captured["scores"], scores64),
        "scores_vs_float64_fused_keys": tensor_error(captured["scores"], fused_scores64),
        "efficient_operator_vs_selected_sdpa": tensor_error(efficient, selected),
        "sdpa_fused_keys_vs_source_keys": tensor_error(same_fused_keys, selected),
        "kernel_lse_vs_efficient_lse": tensor_error(kernel_lse, efficient_lse),
        "kernel_lse_vs_score_logsumexp": tensor_error(
            kernel_lse, captured["scores"].double().logsumexp(-1)
        ),
        "effective_probability_vs_score_softmax": tensor_error(
            effective, captured["scores"].double().softmax(-1)
        ),
        "pv_vs_float64_effective_probability_replay": tensor_error(final, replay.to(query.dtype)),
        "identity_values_vs_sdpa": tensor_error(identity_actual, identity_expected),
        "identity_all_tokens_vs_sdpa": tensor_error(identity_all_actual, identity_all_expected),
        "identity_all_tokens_nonzero_fraction": float((identity_all_expected != 0).float().mean()),
        "identity_values_vs_sdpa_fused_keys": tensor_error(
            identity_actual.squeeze(0), identity_with_fused_keys.squeeze(0).squeeze(1)
        ),
        "effective_probability_mass": [
            float(effective.sum(-1).min()),
            float(effective.sum(-1).max()),
        ],
    }
    if arithmetic.startswith("efficient_cutlass"):
        bridge, recovered = score_bridge(captured["raw_scores"], values, owner.dim**-0.5)
        report["score_bridge_encoding"] = tensor_error(recovered, captured["raw_scores"])
        report["score_bridge_vs_sdpa_source_keys"] = tensor_error(bridge, selected)
        report["score_bridge_vs_sdpa_fused_keys"] = tensor_error(bridge, same_fused_keys)
        report["kernel_vs_score_bridge"] = tensor_error(final, bridge.squeeze(0).squeeze(1))
    if arithmetic == "efficient_cutlass" and materialized:
        from palu_vllm.mma_probe import compare_mma

        report["mma_isolation"] = compare_mma(query, dense_keys, values, owner.dim**-0.5)
    return report
