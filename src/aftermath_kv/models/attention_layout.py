"""Logical attention projections across separate and fused QKV layouts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ProjectionViews:
    q_weight: torch.Tensor
    k_weight: torch.Tensor
    v_weight: torch.Tensor
    q_bias: torch.Tensor | None
    k_bias: torch.Tensor | None
    v_bias: torch.Tensor | None


def projection_input_module(attention: nn.Module) -> nn.Linear:
    if hasattr(attention, "qkv_proj"):
        return attention.qkv_proj
    return attention.q_proj


def projection_views(attention: nn.Module) -> ProjectionViews:
    if not hasattr(attention, "qkv_proj"):
        return ProjectionViews(
            attention.q_proj.weight,
            attention.k_proj.weight,
            attention.v_proj.weight,
            attention.q_proj.bias,
            attention.k_proj.bias,
            attention.v_proj.bias,
        )
    q_size = attention.config.num_attention_heads * attention.head_dim
    kv_size = attention.config.num_key_value_heads * attention.head_dim
    q_weight, k_weight, v_weight = attention.qkv_proj.weight.split(
        (q_size, kv_size, kv_size), dim=0
    )
    bias = attention.qkv_proj.bias
    q_bias, k_bias, v_bias = (None, None, None) if bias is None else bias.split(
        (q_size, kv_size, kv_size), dim=0
    )
    return ProjectionViews(q_weight, k_weight, v_weight, q_bias, k_bias, v_bias)


def materialize_linear(weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Linear:
    result = nn.Linear(
        weight.shape[1], weight.shape[0], bias=bias is not None,
        device=weight.device, dtype=weight.dtype,
    )
    result.weight.data.copy_(weight)
    result.weight.requires_grad_(weight.requires_grad)
    if bias is not None:
        result.bias.data.copy_(bias)
        result.bias.requires_grad_(bias.requires_grad)
    return result


def materialize_qkv(attention: nn.Module) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    views = projection_views(attention)
    return (
        materialize_linear(views.q_weight, views.q_bias),
        materialize_linear(views.k_weight, views.k_bias),
        materialize_linear(views.v_weight, views.v_bias),
    )
