"""Shared eager and memory-efficient attention helpers."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    dropout_p: float,
    scale: float,
    implementation: str,
    output_attentions: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute causal attention without materializing scores on the SDPA path."""
    if attention_mask is not None:
        attention_mask = attention_mask[..., : key.shape[-2]]
        if attention_mask.dtype != torch.bool and attention_mask.dtype != query.dtype:
            attention_mask = attention_mask.to(dtype=query.dtype)

    query_length = query.shape[-2]
    key_length = key.shape[-2]
    is_causal = False
    if attention_mask is None and query_length > 1:
        if query_length == key_length:
            is_causal = True
        else:
            # Chunked cached prefills need a lower-right-aligned causal mask.
            past_length = key_length - query_length
            query_positions = torch.arange(query_length, device=query.device) + past_length
            key_positions = torch.arange(key_length, device=query.device)
            attention_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)

    if implementation == "eager" or output_attentions:
        weights = torch.matmul(query, key.transpose(2, 3)) * scale
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                weights = weights.masked_fill(~attention_mask, torch.finfo(weights.dtype).min)
            else:
                weights = weights + attention_mask
        elif is_causal:
            causal = torch.ones(
                query_length, key_length, dtype=torch.bool, device=query.device
            ).tril()
            weights = weights.masked_fill(~causal, torch.finfo(weights.dtype).min)
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
        weights = F.dropout(weights, p=dropout_p, training=dropout_p > 0.0)
        return torch.matmul(weights, value), weights

    # A single-token cached decode must not use is_causal=True: SDPA non-square
    # causal bias is upper-left aligned and would otherwise expose only key 0.
    output = F.scaled_dot_product_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        attn_mask=attention_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
    )
    return output, None
