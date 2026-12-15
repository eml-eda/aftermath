# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
# Portions adapted from Hugging Face Transformers; modified for AfterMath's
# grouped KV factors and latent cache. See docs/licenses/Apache-2.0.txt.

"""Serializable Llama model with Palu grouped latent KV caching."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.models.llama.modeling_llama import (
    LlamaMLP,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    rotate_half,
)

from aftermath_kv.decomposition.palu import GroupedLowRankProjection
from aftermath_kv.models.attention import attention_forward
from aftermath_kv.models.modeling_llama_low_rank import (
    LlamaLowRankForCausalLM,
    LlamaLowRankModel,
)


class PaluDynamicCache(DynamicCache):
    """Dynamic cache that tracks positions alongside grouped Palu latents."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.position_cache: list[torch.Tensor | None] = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        cache_kwargs = cache_kwargs or {}
        positions = cache_kwargs.get("position_ids")
        while len(self.position_cache) <= layer_idx:
            self.position_cache.append(None)
        if positions is not None:
            positions = positions.detach()
            previous = self.position_cache[layer_idx]
            self.position_cache[layer_idx] = (
                positions if previous is None else torch.cat((previous, positions), dim=-1)
            )
        return super().update(key_states, value_states, layer_idx, cache_kwargs)

    def positions(self, layer_idx: int) -> torch.Tensor | None:
        return self.position_cache[layer_idx] if layer_idx < len(self.position_cache) else None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        self.position_cache = [
            value.index_select(0, beam_idx.to(value.device)) if value is not None else None
            for value in self.position_cache
        ]


def _apply_rope(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return states * cos + rotate_half(states) * sin


class LlamaPaluAttention(nn.Module):
    def __init__(self, layer_ranks: dict[str, list[int]], config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.rank_k = tuple(int(value) for value in layer_ranks["k"])
        self.rank_v = tuple(int(value) for value in layer_ranks["v"])
        if self.num_key_value_heads % len(self.rank_k) or self.num_key_value_heads % len(self.rank_v):
            raise ValueError("Palu groups must divide the number of KV heads")
        self.num_palu_groups = len(self.rank_k)
        self.num_value_groups = len(self.rank_v)
        self.head_group_size = self.num_key_value_heads // self.num_palu_groups
        self.value_head_group_size = self.num_key_value_heads // self.num_value_groups
        self.group_dim = self.head_group_size * self.head_dim
        self.value_group_dim = self.value_head_group_size * self.head_dim
        order = layer_ranks.get("k_head_order", list(range(self.num_key_value_heads)))
        if sorted(order) != list(range(self.num_key_value_heads)):
            raise ValueError("Invalid K-head permutation")
        self.k_head_order = tuple(order)
        inverse_values = [0] * self.num_key_value_heads
        for reordered_index, original_index in enumerate(order):
            inverse_values[original_index] = reordered_index
        self.k_head_inverse = tuple(inverse_values)

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        projection_bias = bool(layer_ranks.get("projection_bias", config.attention_bias))
        self.k_proj = GroupedLowRankProjection(
            self.hidden_size, self.group_dim, self.rank_k, bias=projection_bias
        )
        self.v_proj = GroupedLowRankProjection(
            self.hidden_size, self.value_group_dim, self.rank_v, bias=projection_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_proj.latent_rank,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.rotary_emb = LlamaRotaryEmbedding(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Any,
    ):
        batch_size, query_length, _ = hidden_states.shape
        query_states = (
            self.q_proj(hidden_states)
            .view(batch_size, query_length, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key_latents = self.k_proj.project(hidden_states).transpose(1, 2)
        value_latents = self.v_proj.project(hidden_states).transpose(1, 2)

        if past_key_value is not None:
            if not isinstance(past_key_value, PaluDynamicCache):
                raise TypeError("Palu requires PaluDynamicCache for latent KV states")
            key_latents, value_latents = past_key_value.update(
                key_latents,
                value_latents,
                self.layer_idx,
                {"cache_position": cache_position, "position_ids": position_ids},
            )
            key_position_ids = past_key_value.positions(self.layer_idx)
        else:
            key_position_ids = position_ids

        if position_ids is None or key_position_ids is None:
            raise ValueError("position_ids are required for Palu latent-key reconstruction")

        key_states = self.k_proj.reconstruct(key_latents.transpose(1, 2))
        key_states = key_states.reshape(
            batch_size,
            key_states.shape[1],
            self.num_key_value_heads,
            self.head_dim,
        )
        key_inverse = torch.tensor(self.k_head_inverse, device=key_states.device)
        key_states = key_states.index_select(2, key_inverse).transpose(1, 2)
        query_cos, query_sin = self.rotary_emb(query_states, position_ids)
        key_cos, key_sin = self.rotary_emb(key_states, key_position_ids)
        query_states = _apply_rope(query_states, query_cos, query_sin)
        key_states = _apply_rope(key_states, key_cos, key_sin)
        key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)

        kv_head_for_query = torch.arange(self.num_heads, device=hidden_states.device)
        kv_head_for_query = kv_head_for_query // self.num_key_value_groups
        value_group_for_query = kv_head_for_query // self.value_head_group_size
        query_values = value_latents[:, value_group_for_query]
        attention_output, attention_weights = attention_forward(
            query_states,
            key_states,
            query_values,
            attention_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.head_dim**-0.5,
            implementation=self.config._attn_implementation,
            output_attentions=output_attentions,
        )
        attention_output = (
            attention_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, query_length, self.num_heads * self.v_proj.latent_rank)
        )
        attention_output = self.o_proj(attention_output)
        return (
            attention_output,
            attention_weights if output_attentions else None,
            past_key_value,
        )


class LlamaPaluDecoderLayer(nn.Module):
    def __init__(self, layer_ranks: dict[str, list[int]], config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = LlamaPaluAttention(layer_ranks, config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, weights, cache = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        output = (hidden_states,)
        if output_attentions:
            output += (weights,)
        if use_cache:
            output += (cache,)
        return output


class LlamaPaluModel(LlamaLowRankModel):
    _no_split_modules = ["LlamaPaluDecoderLayer"]

    def __init__(self, palu_config: dict[str, Any], config) -> None:
        LlamaPreTrainedModel.__init__(self, config)
        layers = palu_config["layers"]
        if len(layers) != config.num_hidden_layers:
            raise ValueError(
                f"Palu config has {len(layers)} layers; model has {config.num_hidden_layers}"
            )
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            LlamaPaluDecoderLayer(layer, config, index) for index, layer in enumerate(layers)
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, *args, past_key_values=None, use_cache=None, **kwargs):
        resolved_use_cache = self.config.use_cache if use_cache is None else use_cache
        if resolved_use_cache and past_key_values is None:
            past_key_values = PaluDynamicCache(config=self.config)
        elif resolved_use_cache and not isinstance(past_key_values, PaluDynamicCache):
            if past_key_values.get_seq_length() != 0:
                raise TypeError("Cannot convert a populated standard cache to Palu latents")
            past_key_values = PaluDynamicCache(config=self.config)
        return super().forward(
            *args,
            past_key_values=past_key_values,
            use_cache=resolved_use_cache,
            **kwargs,
        )


class LlamaPaluForCausalLM(LlamaLowRankForCausalLM, GenerationMixin):
    _no_split_modules = ["LlamaPaluDecoderLayer"]

    prepare_inputs_for_generation = GenerationMixin.prepare_inputs_for_generation

    def __init__(self, config, **kwargs) -> None:
        palu_config = kwargs.pop("palu_config")
        LlamaPreTrainedModel.__init__(self, config)
        self.model = LlamaPaluModel(palu_config, config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

