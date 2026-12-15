# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
# Portions adapted from Hugging Face Transformers; modified for AfterMath's
# low-rank attention and latent cache. See docs/licenses/Apache-2.0.txt.

"""Phi-3/Phi-4 attention modules with compressed latent KV caches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding, apply_rotary_pos_emb

from aftermath_kv.decomposition.palu import GroupedLowRankProjection
from aftermath_kv.models.attention import attention_forward
from aftermath_kv.models.attention_layout import materialize_qkv


class Phi3Float32RotaryEmbedding(Phi3RotaryEmbedding):
    """Keep accurate frequencies when compressed attention changes device or dtype."""

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Phi3Float32RotaryEmbedding:
        # Module.to(dtype) also casts nonpersistent buffers. Widening those
        # rounded frequencies afterward cannot recover their original values;
        # retain the originals and move them directly to the destination in FP32.
        frequencies = {
            name: buffer
            for name, buffer in self._buffers.items()
            if buffer is not None and buffer.is_floating_point()
        }
        super()._apply(fn, recurse=recurse)
        for name, original in frequencies.items():
            self._buffers[name] = original.to(
                device=self._buffers[name].device, dtype=torch.float32
            )
        return self


def _fuse_compact_linears(*modules: nn.Linear) -> nn.Linear:
    """Concatenate compatible projections into one GEMM without changing values."""
    if not modules or len({module.in_features for module in modules}) != 1:
        raise ValueError("Compact projections must share an input dimension")
    if len({module.bias is not None for module in modules}) != 1:
        raise ValueError("Compact projections must use the same bias convention")
    reference = modules[0].weight
    result = nn.Linear(
        modules[0].in_features,
        sum(module.out_features for module in modules),
        bias=modules[0].bias is not None,
        device=reference.device,
        dtype=reference.dtype,
    )
    with torch.no_grad():
        result.weight.copy_(torch.cat([module.weight for module in modules], dim=0))
        if result.bias is not None:
            result.bias.copy_(torch.cat([module.bias for module in modules], dim=0))
    result.requires_grad_(False)
    return result


def _positions(cache: Any, layer_idx: int, position_ids: torch.Tensor) -> torch.Tensor:
    values = getattr(cache, "learned_qr_position_cache", None)
    if values is None:
        values = []
        cache.learned_qr_position_cache = values
    while len(values) <= layer_idx:
        values.append(None)
    current = position_ids[:1].detach()
    values[layer_idx] = (
        current if values[layer_idx] is None else torch.cat((values[layer_idx], current), dim=-1)
    )
    return values[layer_idx]


def _sdpa_attention(module, query, key, value, attention_mask):
    """Honor causality even when Transformers elides the mask for SDPA."""
    key = key.repeat_interleave(module.num_key_value_groups, dim=1)
    value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    return attention_forward(
        query, key, value, attention_mask=attention_mask,
        dropout_p=module.attention_dropout if module.training else 0.0,
        scale=module.scaling, implementation="sdpa", output_attentions=False,
    )


class Phi3LowRankAttention(nn.Module):
    """Shared-key/per-head-value projection used by Eigen and LearnedQR variants."""

    def __init__(self, config, layer_idx: int, rank_k: int, rank_v: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        if rank_k % self.num_key_value_heads or rank_v % self.num_key_value_heads:
            raise ValueError("Phi-3 low ranks must be divisible by num_key_value_heads")
        self.rank_kq = int(rank_k)
        self.rank_v = int(rank_v)
        self.key_rank = rank_k // self.num_key_value_heads
        self.value_rank = rank_v // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = float(config.attention_dropout)
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj_low = nn.Linear(config.hidden_size, rank_k, bias=False)
        self.k_proj_up = nn.Linear(self.key_rank, self.head_dim, bias=False)
        self.v_proj_low = nn.Linear(config.hidden_size, rank_v, bias=False)
        self.o_proj_up = nn.Linear(self.num_heads * self.value_rank, config.hidden_size, bias=False)
        self.rotary_emb = Phi3Float32RotaryEmbedding(config=config)
        self.qkv_low_proj: nn.Linear | None = None

    def fuse_compact_projection(self) -> None:
        """Fuse Q and compressed K/V projections for inference."""
        if self.qkv_low_proj is not None:
            return
        self.qkv_low_proj = _fuse_compact_linears(self.q_proj, self.k_proj_low, self.v_proj_low)
        self.q_proj = None
        self.k_proj_low = None
        self.v_proj_low = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        cache_position: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ):
        del kwargs
        batch, length, _ = hidden_states.shape
        if self.qkv_low_proj is None:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj_low(hidden_states)
            value_states = self.v_proj_low(hidden_states)
        else:
            compact = self.qkv_low_proj(hidden_states)
            query_states, key_states, value_states = compact.split(
                (self.num_heads * self.head_dim, self.rank_kq, self.rank_v), dim=-1
            )
        query = query_states.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key_states.view(batch, length, self.num_key_value_heads, self.key_rank).transpose(
            1, 2
        )
        value = value_states.view(
            batch, length, self.num_key_value_heads, self.value_rank
        ).transpose(1, 2)
        if past_key_values is not None:
            key, value = past_key_values.update(
                key, value, self.layer_idx, {"cache_position": cache_position}
            )
            current_positions = position_ids
            if current_positions is None and cache_position is not None:
                current_positions = cache_position.unsqueeze(0)
            if current_positions is None:
                raise ValueError("Phi-3 compressed caching requires cache positions")
            key_positions = _positions(past_key_values, self.layer_idx, current_positions)
        else:
            key_positions = None
        key = self.k_proj_up(key)
        query = apply_rotary_pos_emb(query, query, *position_embeddings)[0]
        key_embeddings = (
            position_embeddings if key_positions is None else self.rotary_emb(key, key_positions)
        )
        key = apply_rotary_pos_emb(key, key, *key_embeddings)[0]
        output, weights = _sdpa_attention(self, query, key, value, attention_mask)
        output = output.transpose(1, 2).reshape(batch, length, self.num_heads * self.value_rank)
        return self.o_proj_up(output.contiguous()), weights


class Phi3PaluAttention(nn.Module):
    """Grouped PALU/ReCalKV factors with a latent Phi-3 cache."""

    def __init__(self, config, layer_idx: int, layer_ranks: dict[str, list[int]]) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.rank_k = tuple(int(x) for x in layer_ranks["k"])
        self.rank_v = tuple(int(x) for x in layer_ranks["v"])
        self.head_group_size = self.num_key_value_heads // len(self.rank_k)
        self.value_head_group_size = self.num_key_value_heads // len(self.rank_v)
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = float(config.attention_dropout)
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = GroupedLowRankProjection(
            config.hidden_size, self.head_group_size * self.head_dim, self.rank_k, bias=False
        )
        self.v_proj = GroupedLowRankProjection(
            config.hidden_size, self.value_head_group_size * self.head_dim, self.rank_v, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_proj.latent_rank, config.hidden_size, bias=False
        )
        order = layer_ranks.get("k_head_order", list(range(self.num_key_value_heads)))
        inverse = [0] * self.num_key_value_heads
        for new, old in enumerate(order):
            inverse[old] = new
        self.k_head_inverse = tuple(inverse)
        self.rotary_emb = Phi3Float32RotaryEmbedding(config=config)

        self.qkv_low_proj: nn.Linear | None = None
        self.unfolded_value_output: nn.Module | None = None

    def fuse_compact_projection(self) -> None:
        """Fuse Q and grouped K/V down-projections for inference."""
        if self.qkv_low_proj is not None:
            return
        self.qkv_low_proj = _fuse_compact_linears(self.q_proj, self.k_proj.down, self.v_proj.down)
        self.q_proj = None
        self.k_proj.down = None
        self.v_proj.down = None

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=None,
        cache_position=None,
        position_ids=None,
        **kwargs,
    ):
        del kwargs
        batch, length, _ = hidden_states.shape
        if self.qkv_low_proj is None:
            query_states = self.q_proj(hidden_states)
            key = self.k_proj.project(hidden_states)
            value = self.v_proj.project(hidden_states)
        else:
            compact = self.qkv_low_proj(hidden_states)
            query_width = self.num_heads * self.head_dim
            key_width = self.k_proj.num_groups * self.k_proj.latent_rank
            value_width = self.v_proj.num_groups * self.v_proj.latent_rank
            query_states, key_states, value_states = compact.split(
                (query_width, key_width, value_width), dim=-1
            )
            key = key_states.view(batch, length, self.k_proj.num_groups, self.k_proj.latent_rank)
            value = value_states.view(
                batch, length, self.v_proj.num_groups, self.v_proj.latent_rank
            )
        query = query_states.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if past_key_values is not None:
            key, value = past_key_values.update(
                key, value, self.layer_idx, {"cache_position": cache_position}
            )
            current_positions = position_ids
            if current_positions is None and cache_position is not None:
                current_positions = cache_position.unsqueeze(0)
            if current_positions is None:
                raise ValueError("Phi-3 compressed caching requires cache positions")
            key_positions = _positions(past_key_values, self.layer_idx, current_positions)
        else:
            key_positions = None
        key = self.k_proj.reconstruct(key.transpose(1, 2)).reshape(
            batch, -1, self.num_key_value_heads, self.head_dim
        )
        inverse = torch.tensor(self.k_head_inverse, device=key.device)
        key = key.index_select(2, inverse).transpose(1, 2)
        query = apply_rotary_pos_emb(query, query, *position_embeddings)[0]
        key_embeddings = (
            position_embeddings if key_positions is None else self.rotary_emb(key, key_positions)
        )
        key = apply_rotary_pos_emb(key, key, *key_embeddings)[0]
        key = key.repeat_interleave(self.num_key_value_groups, dim=1)
        kv_for_query = (
            torch.arange(self.num_heads, device=hidden_states.device) // self.num_key_value_groups
        )
        group_for_query = kv_for_query // self.value_head_group_size
        output, weights = attention_forward(
            query, key, value[:, group_for_query], attention_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scaling, implementation="sdpa", output_attentions=False,
        )
        output = output.transpose(1, 2).reshape(batch, length, -1).contiguous()
        projection = self.unfolded_value_output or self.o_proj
        return projection(output), weights


def initialize_q_from_source(
    target: nn.Module, source: nn.Module
) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    q_proj, k_proj, v_proj = materialize_qkv(source)
    target.q_proj.load_state_dict(q_proj.state_dict())
    return q_proj, k_proj, v_proj


def replace_with_low_rank(model: nn.Module, rank_config, states=None):
    modules = []
    for index, (layer, ranks) in enumerate(zip(model.model.layers, rank_config, strict=True)):
        source = layer.self_attn
        target = Phi3LowRankAttention(model.config, index, int(ranks[0]), int(ranks[1]))
        initialize_q_from_source(target, source)
        if states is not None:
            target.load_state_dict(states[index])
        target.to(device=next(source.parameters()).device, dtype=next(source.parameters()).dtype)
        if states is not None:
            target.fuse_compact_projection()
        layer.self_attn = target
        modules.append(target)
    return modules


def replace_with_palu(model: nn.Module, payload, states=None):
    modules = []
    for index, (layer, ranks) in enumerate(zip(model.model.layers, payload["layers"], strict=True)):
        source = layer.self_attn
        target = Phi3PaluAttention(model.config, index, ranks)
        initialize_q_from_source(target, source)
        if states is not None:
            target.load_state_dict(states[index])
        target.to(device=next(source.parameters()).device, dtype=next(source.parameters()).dtype)
        if states is not None:
            target.fuse_compact_projection()
        layer.self_attn = target
        modules.append(target)
    return modules


def _attention_state(attention: nn.Module) -> dict[str, torch.Tensor]:
    state = {
        name: value.detach().cpu()
        for name, value in attention.state_dict().items()
        if not name.startswith("qkv_low_proj.")
    }
    if attention.qkv_low_proj is None:
        return state

    fused_weight = attention.qkv_low_proj.weight.detach().cpu()
    query_width = attention.num_heads * attention.head_dim
    if isinstance(attention, Phi3LowRankAttention):
        query, key, value = fused_weight.split(
            (query_width, attention.rank_kq, attention.rank_v), dim=0
        )
        state["q_proj.weight"] = query.clone()
        state["k_proj_low.weight"] = key.clone()
        state["v_proj_low.weight"] = value.clone()
    else:
        key_width = attention.k_proj.num_groups * attention.k_proj.latent_rank
        value_width = attention.v_proj.num_groups * attention.v_proj.latent_rank
        query, key, value = fused_weight.split((query_width, key_width, value_width), dim=0)
        state["q_proj.weight"] = query.clone()
        state["k_proj.down.weight"] = key.clone()
        state["v_proj.down.weight"] = value.clone()
    return state


def attention_states(model: nn.Module) -> list[dict[str, torch.Tensor]]:
    """Serialize split factors even when the in-memory inference runtime is fused."""
    return [_attention_state(layer.self_attn) for layer in model.model.layers]
