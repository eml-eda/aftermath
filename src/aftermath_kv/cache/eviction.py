"""Qwen3 reference runtime for quantization and layer-shared SnapKV studies.

Opt-in installation only: existing model and checkpoint formats are unchanged.
The cache holds original absolute positions separately from its retained length.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from aftermath_kv.cache.quantization import QuantizedLatents, fake_quantize
from aftermath_kv.models.attention import attention_forward
from aftermath_kv.models.modeling_llama_palu import PaluDynamicCache
from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluAttention, _apply_rope


@dataclass(frozen=True)
class CompositionPolicy:
    bits: int = 16
    rotation: bool = True
    seed: int = 1
    mode: str = "none"
    budget: float = 0.5
    window: int = 32
    kernel: int = 5
    matched_tokens: bool = False
    token_fraction: float | None = None

    def __post_init__(self):
        if self.bits not in {3, 4, 16} or self.mode not in {"none", "evict", "tiered"}:
            raise ValueError("Invalid composition policy")
        if not 0 < self.budget <= 1 or self.window < 1 or self.kernel % 2 != 1:
            raise ValueError("Invalid byte budget/window/pooling")
        if self.mode == "tiered" and self.bits != 16:
            raise ValueError("Quantized two-tier storage is unsupported")
        if self.token_fraction is not None and (
            self.mode != "evict" or not 0 < self.token_fraction <= 1
        ):
            raise ValueError("Token fraction requires eviction and must be in (0, 1]")


class LatentBottleneck(nn.Module):
    """Independent rank-specific latent encoder/decoder, never basis truncation."""

    def __init__(self, groups: int, width: int, rank: int):
        super().__init__()
        if not 1 <= rank <= width:
            raise ValueError("Invalid tail rank")
        identity = torch.eye(width)[:, :rank].expand(groups, -1, -1).clone()
        self.encoder = nn.Parameter(identity)
        self.decoder = nn.Parameter(identity.transpose(1, 2).contiguous())

    def encode(self, x):
        return torch.einsum("bgtr,grs->bgts", x, self.encoder.to(x.dtype))

    def decode(self, x):
        return torch.einsum("bgts,gsr->bgtr", x, self.decoder.to(x.dtype))


def snapkv_scores(query: torch.Tensor, key: torch.Tensor, *, window: int, kernel: int):
    """True Q/K observation scores; official avgpool, then layer-shared head mean.

    Allocates only [heads, window, prompt] scores, never prompt-squared scores.
    """
    window = min(window, query.shape[-2])
    scores = query[..., -window:, :] @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    total = key.shape[-2]
    qpos = torch.arange(total - window, total, device=query.device)
    kpos = torch.arange(total, device=query.device)
    scores = scores.masked_fill(kpos[None, :] > qpos[:, None], -torch.inf)
    votes = scores.float().softmax(-1)[..., : total - window].sum(-2)
    if votes.shape[-1] == 0:
        return votes.mean(1)
    votes = F.avg_pool1d(votes, kernel, stride=1, padding=kernel // 2)
    return votes.mean(1)


def select_positions(scores: torch.Tensor, total: int, capacity: int, window: int):
    if capacity < min(window, total):
        raise ValueError("Byte budget cannot retain the mandatory observation window")
    capacity = min(capacity, total)
    old = total - min(window, total)
    count = capacity - (total - old)
    selected = scores[0].topk(count).indices if count else torch.empty(
        0, device=scores.device, dtype=torch.long
    )
    return torch.cat((selected, torch.arange(old, total, device=scores.device))).sort().values


def _bytes(value):
    if isinstance(value, QuantizedLatents):
        return value.nbytes
    return value.numel() * value.element_size()


class CompositionCache(PaluDynamicCache):
    """Batch-one reference storage, including packed quantization and two tiers."""

    def __init__(self, config, policy: CompositionPolicy):
        super().__init__(config=config)
        self.policy = policy
        self.entries: dict[int, dict[str, Any]] = {}
        self.logical_lengths: dict[int, int] = {}
        self.audit: dict[int, dict[str, Any]] = {}

    def get_seq_length(self, layer_idx=0):
        return self.logical_lengths.get(layer_idx, 0)

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    def positions(self, layer_idx):
        return self.entries[layer_idx]["positions"]

    def _store(self, x, layer, pathway):
        if self.policy.bits == 16:
            return x.detach().contiguous()
        seed = self.policy.seed + layer * 2 + pathway if self.policy.rotation else None
        return QuantizedLatents.encode(x.detach(), self.policy.bits, rotation_seed=seed)

    @staticmethod
    def _read(value):
        return value.decode() if isinstance(value, QuantizedLatents) else value

    def append(self, key, value, positions, layer, attention):
        if key.shape[0] != 1:
            raise ValueError("Composition study requires batch size one")
        entry = self.entries.get(layer)
        # Immutable packed segments: historical entries are never requantized.
        pending = entry is None and self.policy.mode == "evict" and self.policy.bits < 16
        segment = ((key.detach().contiguous(), value.detach().contiguous()) if pending else
                   (self._store(key, layer, 0), self._store(value, layer, 1)))
        if entry is None:
            entry = {"segments": [segment], "positions": positions.clone(), "tail": None}
            self.entries[layer] = entry
        else:
            entry["segments"].append(segment)
            entry["positions"] = torch.cat((entry["positions"], positions), -1)
        self.logical_lengths[layer] = int(positions.max()) + 1
        keys = [self._read(pair[0]) for pair in entry["segments"]]
        values = [self._read(pair[1]) for pair in entry["segments"]]
        if pending:
            # Prefill uses the same quantized numerics as the no-eviction control,
            # but selection packs the original retained rows exactly once.
            keys = [self._read(self._store(key, layer, 0))]
            values = [self._read(self._store(value, layer, 1))]
        if entry["tail"] is not None:
            low_k, low_v = entry["tail"]
            keys.insert(0, attention.tail_k.decode(low_k))
            values.insert(0, attention.tail_v.decode(low_v))
        return torch.cat(keys, 2), torch.cat(values, 2)

    def prune(self, layer, attention, query, key, native_token_bytes):
        if self.policy.mode == "none":
            positions = self.entries[layer]["positions"]
            self.audit[layer] = {
                "prompt_tokens": positions.shape[-1], "selected_positions": positions[0].tolist(),
                "retained_high_tokens": positions.shape[-1], "tail_tokens": 0,
                "prompt_cache_bytes": self.layer_bytes(layer), "budget_bytes": None,
            }
            return
        entry = self.entries[layer]
        raw_k, raw_v = entry["segments"][0]
        total = raw_k.shape[2]
        high_bytes = (raw_k.numel() + raw_v.numel()) * raw_k.element_size() // total
        limit = int(total * native_token_bytes * self.policy.budget)
        metadata = total * 8  # two-tier stores every position once
        if self.policy.mode == "tiered":
            low_bytes = (attention.tail_k.encoder.shape[0] * attention.tail_k.encoder.shape[-1]
                         + attention.tail_v.encoder.shape[0] * attention.tail_v.encoder.shape[-1])
            low_bytes *= raw_k.element_size()
            if high_bytes <= low_bytes:
                raise ValueError("Tail ranks must be smaller than parent ranks")
            capacity = (limit - metadata - total * low_bytes) // (high_bytes - low_bytes)
        else:
            if self.policy.bits < 16:
                high_bytes = sum(x.shape[1] * ((x.shape[-1] * self.policy.bits + 7) // 8 + 8)
                                 for x in (raw_k, raw_v))
            capacity = limit // (high_bytes + 8)
        if self.policy.token_fraction is not None:
            capacity = max(min(self.policy.window, total), int(total * self.policy.token_fraction))
            limit = None
        if self.policy.matched_tokens:
            capacity = min(capacity, limit // (native_token_bytes + 8))
        capacity = min(capacity, total)
        scores = snapkv_scores(query, key, window=self.policy.window, kernel=self.policy.kernel)
        selected = select_positions(scores, total, capacity, self.policy.window)
        keep = torch.zeros(total, device=raw_k.device, dtype=torch.bool)
        keep[selected] = True
        discarded = (~keep).nonzero().flatten()
        entry["segments"] = [(self._store(raw_k.index_select(2, selected), layer, 0),
                              self._store(raw_v.index_select(2, selected), layer, 1))]
        positions = entry["positions"]
        entry["positions"] = positions.index_select(-1, selected)
        if self.policy.mode == "tiered":
            entry["tail"] = (
                attention.tail_k.encode(raw_k.index_select(2, discarded)).detach(),
                attention.tail_v.encode(raw_v.index_select(2, discarded)).detach(),
            )
            entry["positions"] = torch.cat((positions.index_select(-1, discarded), entry["positions"]), -1)
        actual = self.layer_bytes(layer)
        if limit is not None and actual > limit:
            raise RuntimeError(f"Cache exceeds budget: {actual} > {limit}")
        self.audit[layer] = {
            "prompt_tokens": total, "selected_positions": positions[0, selected].tolist(),
            "retained_high_tokens": len(selected), "tail_tokens": len(discarded) if entry["tail"] else 0,
            "prompt_cache_bytes": actual, "budget_bytes": limit,
        }

    def layer_bytes(self, layer):
        entry = self.entries[layer]
        result = _bytes(entry["positions"])
        result += sum(_bytes(x) for pair in entry["segments"] for x in pair)
        if entry["tail"] is not None:
            result += sum(_bytes(x) for x in entry["tail"])
        return result

    @property
    def nbytes(self):
        return sum(self.layer_bytes(layer) for layer in self.entries)

    def storage_breakdown(self):
        payload, quantization_metadata, positions = 0, 0, 0
        for entry in self.entries.values():
            positions += _bytes(entry["positions"])
            for pair in entry["segments"]:
                for value in pair:
                    if isinstance(value, QuantizedLatents):
                        payload += _bytes(value.data)
                        quantization_metadata += _bytes(value.scale) + _bytes(value.zero)
                    else:
                        payload += _bytes(value)
            if entry["tail"] is not None:
                payload += sum(_bytes(value) for value in entry["tail"])
        return {"payload_bytes": payload, "quantization_metadata_bytes": quantization_metadata,
                "position_bytes": positions, "total_bytes": payload + quantization_metadata + positions}

    def reorder_cache(self, beam_idx):
        raise NotImplementedError("Composition studies support greedy batch-one generation only")


def composition_forward(self, hidden_states, attention_mask=None, position_ids=None,
                        past_key_value=None, past_key_values=None, **kwargs):
    """Same reconstruction/normalization/RoPE order as Qwen3PaluAttention."""
    cache = past_key_value if past_key_value is not None else past_key_values
    config = self.config
    batch, length, _ = hidden_states.shape
    if batch != 1:
        raise ValueError("Only unpadded batch-one evaluation is supported")
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    dim = config.head_dim
    grouped = isinstance(self, Qwen3PaluAttention)
    query = self.q_norm(self.q_proj(hidden_states).reshape(batch, length, heads, dim)).transpose(1, 2)
    if grouped:
        k = self.k_proj.project(hidden_states).transpose(1, 2)
        v = self.v_proj.project(hidden_states).transpose(1, 2)
    else:
        k = self.k_proj(hidden_states).reshape(batch, length, kv_heads, dim).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(batch, length, kv_heads, dim).transpose(1, 2)
    policy = self.composition_policy
    if getattr(self, "tail_training", False):
        k = self.tail_k.decode(self.tail_k.encode(k))
        v = self.tail_v.decode(self.tail_v.encode(v))
    if position_ids is None:
        start = cache.get_seq_length(self.layer_idx) if cache is not None else 0
        position_ids = torch.arange(start, start + length, device=hidden_states.device)[None]
    if cache is not None and not isinstance(cache, CompositionCache):
        raise TypeError("Expected CompositionCache")
    first = cache is not None and self.layer_idx not in cache.entries
    if cache is not None:
        if not isinstance(cache, CompositionCache):
            raise TypeError("Expected CompositionCache")
        k, v = cache.append(k, v, position_ids, self.layer_idx, self)
        key_positions = cache.positions(self.layer_idx)
    else:
        k = fake_quantize(k, policy.bits, policy.seed + 2 * self.layer_idx if policy.rotation else None)
        v = fake_quantize(v, policy.bits, policy.seed + 2 * self.layer_idx + 1 if policy.rotation else None)
        key_positions = position_ids
    if grouped:
        key = self.k_proj.reconstruct(k.transpose(1, 2)).reshape(batch, -1, kv_heads, dim)
        key = key[:, :, self.k_head_inverse]
    else:
        key = k.transpose(1, 2)
    key = self.k_norm(key).transpose(1, 2)
    rotary = self.rotary_emb if grouped else self.composition_rotary
    query = _apply_rope(query, *rotary(query, position_ids))
    key = _apply_rope(key, *rotary(key, key_positions)).repeat_interleave(heads // kv_heads, 1)
    kv_for_query = torch.arange(heads, device=query.device) // (heads // kv_heads)
    value_groups = kv_for_query // self.value_head_group_size if grouped else kv_for_query
    values = v[:, value_groups]
    value_width = values.shape[-1]
    if values.is_cuda and value_width % 8:
        # Kernel alignment is temporary only and is excluded from cache storage.
        values = F.pad(values, (0, 8 - value_width % 8))
    # Masks follow original token positions, not retained-cache indices. Initial
    # prefill keeps the fused causal path (no quadratic explicit mask).
    mask = None
    if not first and (length > 1 and key.shape[2] != length):
        mask = key_positions[:, None, None, :] <= position_ids[:, None, :, None]
    if attention_mask is not None and attention_mask.ndim == 2 and (attention_mask == 0).any():
        raise ValueError("Padded inputs are unsupported")
    # Do not silently allocate a quadratic math-backend attention matrix on GPU.
    from contextlib import nullcontext

    from torch.nn.attention import SDPBackend, sdpa_kernel

    efficient = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                             SDPBackend.CUDNN_ATTENTION]) if query.is_cuda else nullcontext()
    with efficient:
        output, _ = attention_forward(query, key, values, attention_mask=mask, dropout_p=0.0,
                                      scale=dim**-0.5, implementation="sdpa", output_attentions=False)
    output = self.o_proj(output[..., :value_width].transpose(1, 2).reshape(batch, length, -1))
    if first:
        cache.prune(self.layer_idx, self, query, key, 2 * kv_heads * dim * k.element_size())
    if grouped:
        return output, None, cache
    return output, None


def install_composition(model: nn.Module, policy: CompositionPolicy):
    """Install an isolated reference adapter; return an idempotent restore callable."""
    if model.config.model_type != "qwen3":
        raise ValueError("Composition experiments currently support Qwen3 only")
    if getattr(model, "_composition_installed", False):
        raise ValueError("Composition adapter already installed")
    originals = []
    for layer in model.model.layers:
        attention = layer.self_attn
        originals.append((attention, attention.forward))
        attention.composition_policy = policy
        if not isinstance(attention, Qwen3PaluAttention):
            attention.composition_rotary = model.model.rotary_emb
        attention.forward = MethodType(composition_forward, attention)

    def new_cache(module, args, kwargs):
        use_cache = kwargs.get("use_cache", model.config.use_cache)
        previous = kwargs.get("past_key_values")
        if use_cache and not isinstance(previous, CompositionCache):
            if previous is not None and previous.get_seq_length() != 0:
                raise ValueError("Cannot convert populated cache")
            cache = CompositionCache(model.config, policy)
            kwargs["past_key_values"] = cache
            model.composition_last_cache = cache
        return args, kwargs

    handle = model.model.register_forward_pre_hook(new_cache, with_kwargs=True)
    model._composition_installed = True

    def restore():
        handle.remove()
        for attention, forward in originals:
            attention.forward = forward
            del attention.composition_policy
            if hasattr(attention, "composition_rotary"):
                del attention.composition_rotary
        model._composition_installed = False
        if hasattr(model, "composition_last_cache"):
            del model.composition_last_cache

    return restore
