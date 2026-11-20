"""Bounded-memory paged attention oracle, independent of vLLM."""

from __future__ import annotations

import torch


def rotate(
    states: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, scaling: float = 1.0
) -> torch.Tensor:
    phases = positions.float().unsqueeze(-1) * inv_freq.float()
    cos = torch.cat((phases.cos(), phases.cos()), -1).mul(scaling).to(states.dtype)
    sin = torch.cat((phases.sin(), phases.sin()), -1).mul(scaling).to(states.dtype)
    half = states.shape[-1] // 2
    return states * cos + torch.cat((-states[..., half:], states[..., :half]), -1) * sin


def write_cache(
    cache: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, slots: torch.Tensor
) -> None:
    """Cache logical layout is [blocks, 1, tokens, concatenated K/V]."""
    valid = slots >= 0
    slots = slots[valid].long()
    cache[slots // cache.shape[2], 0, slots % cache.shape[2]] = torch.cat(
        (keys[valid].flatten(1), values[valid].flatten(1)), -1
    )


def paged_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    up: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    kv_heads: int,
    groups_v: int,
    rank_v: int,
    norm_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    rope_scaling: float = 1.0,
    tile_size: int = 128,
) -> torch.Tensor:
    """Online softmax oracle; never constructs the full key history or score matrix."""
    tokens, heads, dim = query.shape
    groups_k, group_dim, rank_k = up.shape
    width_k = groups_k * rank_k
    out = query.new_zeros((tokens, heads, rank_v))
    for req in range(seq_lens.numel()):
        start, end = int(query_starts[req]), int(query_starts[req + 1])
        seq_len = int(seq_lens[req])
        for token in range(start, end):
            position = seq_len - (end - start) + token - start
            for head in range(heads):
                kv_head = head // (heads // kv_heads)
                kg, kh = divmod(kv_head, kv_heads // groups_k)
                vg = kv_head // (kv_heads // groups_v)
                q = query[token, head].float()
                maximum = q.new_tensor(-float("inf"))
                denominator = q.new_zeros(())
                acc = q.new_zeros(rank_v)
                for begin in range(0, position + 1, tile_size):
                    times = torch.arange(
                        begin, min(position + 1, begin + tile_size), device=query.device
                    )
                    pages = block_table[req, times // cache.shape[2]].long()
                    states = cache[pages, 0, times % cache.shape[2]]
                    key = (
                        states[:, kg * rank_k : (kg + 1) * rank_k].float()
                        @ up[kg, kh * dim : (kh + 1) * dim].float().T
                    ).to(query.dtype)
                    if bias is not None:
                        key = key + bias[kg, kh * dim : (kh + 1) * dim]
                    if norm_weight is not None:
                        norm = key.float() * torch.rsqrt(
                            key.float().square().mean(-1, keepdim=True) + eps
                        )
                        key = norm.to(query.dtype) * norm_weight
                    key = rotate(key, times, inv_freq, rope_scaling)
                    scores = key.float() @ q * dim**-0.5
                    new_max = torch.maximum(maximum, scores.max())
                    alpha = (maximum - new_max).exp()
                    probs = (scores - new_max).exp()
                    value = states[:, width_k + vg * rank_v : width_k + (vg + 1) * rank_v]
                    acc = acc * alpha + probs @ value.float()
                    denominator = denominator * alpha + probs.sum()
                    maximum = new_max
                out[token, head] = (acc / denominator).to(query.dtype)
    return out
