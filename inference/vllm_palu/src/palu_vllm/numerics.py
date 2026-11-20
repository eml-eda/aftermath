"""HF-compatible arithmetic for the validated PALU execution path.

The paged cache stays compressed. SDPA reconstructs temporary keys per request;
the separate Triton backend remains available for performance experiments.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from palu_vllm.reference import rotate


def numerical_mode(engine: dict) -> str:
    return engine.get(
        "numerics",
        "hf"
        if engine.get("backend", "sdpa")
        in {
            "sdpa",
            "triton_decode",
            "triton_materialized",
            "triton_efficient",
            "triton_epilogue",
            "triton_cutlass",
            "triton_cutlass_zero8",
            "triton_compatible8",
            "triton_compatible8_materialized",
            "triton_scores",
            "triton_palu_library",
        }
        else "native",
    )


def decode_split_count(engine: dict) -> int:
    """Resolve the arithmetic-sensitive split count for execution and gating."""
    value = engine.get("decode_splits")
    if value is None:
        value = 16 if engine.get("backend") == "triton_decode" else 1
    if type(value) is not int or value not in {1, 2, 4, 8, 16}:
        raise ValueError("Unsupported decode split count")
    return value


class HFRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is not None:
            hidden = hidden + residual
            residual = hidden
        dtype = hidden.dtype
        states = hidden.float()
        states = states * torch.rsqrt(
            states.square().mean(-1, keepdim=True) + self.variance_epsilon
        )
        output = self.weight * states.to(dtype)
        return output if residual is None else (output, residual)


def separate_mlp(module, hidden: torch.Tensor) -> torch.Tensor:
    gate, up = module.gate_up_proj.weight.chunk(2, dim=0)
    bias = module.gate_up_proj.bias
    gate_bias, up_bias = bias.chunk(2) if bias is not None else (None, None)
    return F.linear(
        F.silu(F.linear(hidden, gate, gate_bias)) * F.linear(hidden, up, up_bias),
        module.down_proj.weight,
        module.down_proj.bias,
    )


def paged_sdpa(
    owner,
    query: torch.Tensor,
    cache: torch.Tensor,
    metadata,
    output: torch.Tensor,
    *,
    decode_kernel: bool = False,
    decode_arithmetic: str = "compensated",
    decode_splits: int = 16,
) -> torch.Tensor:
    """Reconstruct one request at a time, with lower-right chunk causality.

    Padding rows are explicitly zeroed. No reconstructed K/V is retained between
    calls. This path uses Python metadata traversal and requires eager execution.
    """
    output.zero_()
    for request in range(metadata.seq_lens.numel()):
        start = int(metadata.query_start_loc[request])
        end = int(metadata.query_start_loc[request + 1])
        count = end - start
        if not count:
            continue
        length = int(metadata.seq_lens[request])
        if count > length:
            raise ValueError("Query chunk is longer than the cache sequence")
        times = torch.arange(length, device=query.device)
        pages = metadata.block_table[request, times // cache.shape[2]].long()
        states = cache[pages, 0, times % cache.shape[2]]
        width = owner.groups_k * owner.rank_k
        latents = states[:, :width].reshape(length, owner.groups_k, owner.rank_k)
        keys = torch.einsum("tgr,gdr->tgd", latents, owner.k_proj.up)
        if owner.k_proj.bias is not None:
            keys = keys + owner.k_proj.bias
        keys = keys.reshape(length, owner.kv_heads, owner.dim)
        if owner.k_norm is not None:
            dtype = keys.dtype
            normalized = keys.float()
            normalized = normalized * torch.rsqrt(
                normalized.square().mean(-1, keepdim=True) + owner.eps
            )
            keys = normalized.to(dtype) * owner.k_norm.weight
        keys = rotate(keys, times.unsqueeze(-1), owner.inv_freq, owner.rope_scaling)
        if decode_kernel and count == 1:
            from palu_vllm.kernels import paged_decode_gqa

            paged_decode_gqa(
                query[start:end],
                cache,
                metadata.block_table[request : request + 1],
                metadata.query_start_loc[request : request + 2] - start,
                metadata.seq_lens[request : request + 1],
                owner.k_proj.up,
                owner.inv_freq,
                kv_heads=owner.kv_heads,
                groups_v=owner.groups_v,
                rank_v=owner.rank_v,
                dense_keys=keys.contiguous(),
                output=output[start:end],
                arithmetic=decode_arithmetic,
                splits=decode_splits,
            )
            continue
        kv = torch.arange(owner.heads, device=query.device) // (owner.heads // owner.kv_heads)
        keys = keys[:, kv].transpose(0, 1).unsqueeze(0).contiguous()
        values = states[:, width:].reshape(length, owner.groups_v, owner.rank_v)
        values = values[:, kv // (owner.kv_heads // owner.groups_v)]
        values = values.transpose(0, 1).unsqueeze(0).contiguous()
        mask = None
        if 1 < count < length:
            positions = torch.arange(count, device=query.device) + length - count
            mask = times.unsqueeze(0) <= positions.unsqueeze(1)
        result = F.scaled_dot_product_attention(
            query[start:end].transpose(0, 1).unsqueeze(0).contiguous(),
            keys,
            values,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=count == length and count > 1,
            scale=owner.dim**-0.5,
        )
        output[start:end].copy_(result.squeeze(0).transpose(0, 1))
    return output
