"""Trainable and fixed MatryoshkaKV attention for Llama and Qwen3."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from aftermath_kv.decomposition.matryoshka import CayleyBasis
from aftermath_kv.models.attention import attention_forward
from aftermath_kv.models.attention_layout import materialize_qkv


def _stable_principal_basis(covariance: torch.Tensor) -> torch.Tensor:
    """Return descending covariance eigenvectors with robust per-head fallbacks."""
    if covariance.ndim != 3 or covariance.shape[-1] != covariance.shape[-2]:
        raise ValueError(f"Expected batched square covariance matrices, got {covariance.shape}")
    matrices = covariance.to(dtype=torch.float64)
    if not torch.isfinite(matrices).all():
        raise RuntimeError("Matryoshka covariance contains NaN or Inf values")
    matrices = (matrices + matrices.mT) * 0.5
    dimension = matrices.shape[-1]
    identity = torch.eye(dimension, dtype=torch.float64, device=matrices.device)
    scales = matrices.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1)
    degenerate = scales <= torch.finfo(torch.float64).eps
    regularized = matrices + scales.clamp_min(torch.finfo(torch.float64).eps)[
        :, None, None
    ] * 1e-6 * identity
    try:
        _, vectors = torch.linalg.eigh(regularized)
        bases = vectors.flip(-1)
    except (torch._C._LinAlgError, RuntimeError):
        recovered = []
        for matrix, is_degenerate in zip(regularized, degenerate, strict=True):
            if bool(is_degenerate):
                recovered.append(identity)
                continue
            cpu_matrix = matrix.cpu()
            try:
                _, vectors = torch.linalg.eigh(cpu_matrix)
                recovered.append(vectors.flip(-1).to(covariance.device))
            except (torch._C._LinAlgError, RuntimeError):
                vectors, _, _ = torch.linalg.svd(cpu_matrix, full_matrices=True)
                recovered.append(vectors.to(covariance.device))
        bases = torch.stack(recovered)
    if degenerate.any():
        bases = torch.where(degenerate[:, None, None], identity, bases)
    return bases.to(dtype=torch.float32)


def _rotate_half(values: torch.Tensor) -> torch.Tensor:
    first, second = values.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rope(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return query * cos + _rotate_half(query) * sin, key * cos + _rotate_half(key) * sin


def _masked_basis(basis: torch.Tensor, ranks: list[int]) -> torch.Tensor:
    columns = torch.arange(basis.shape[-1], device=basis.device)
    rank_tensor = torch.tensor(ranks, device=basis.device)
    return basis * (columns.unsqueeze(0) < rank_tensor.unsqueeze(1)).unsqueeze(1)


class MatryoshkaAttention(nn.Module):
    """Drop-in attention with nested headwise orthogonal K/V projections."""

    def __init__(
        self,
        source: nn.Module,
        *,
        key_basis: torch.Tensor | None = None,
        value_basis: torch.Tensor | None = None,
        key_mean: torch.Tensor | None = None,
        value_mean: torch.Tensor | None = None,
        fixed_rank_k: int | None = None,
        fixed_rank_v: int | None = None,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        self.config = source.config
        self.layer_idx = source.layer_idx
        self.head_dim = source.head_dim
        self.num_heads = source.config.num_attention_heads
        self.num_key_value_heads = source.config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = source.attention_dropout
        self.is_causal = True
        self.scaling = getattr(source, "scaling", self.head_dim**-0.5)
        self.sliding_window = getattr(source, "sliding_window", None)
        self.q_proj, self.k_proj, self.v_proj = materialize_qkv(source)
        self.o_proj = source.o_proj
        self.q_norm = getattr(source, "q_norm", None)
        self.k_norm = getattr(source, "k_norm", None)
        identity = torch.eye(self.head_dim).repeat(self.num_key_value_heads, 1, 1)
        key_basis = identity if key_basis is None else key_basis.float()
        value_basis = identity if value_basis is None else value_basis.float()
        self.trainable_basis = bool(trainable)
        if trainable:
            self.key_factor = CayleyBasis(key_basis)
            self.value_factor = CayleyBasis(value_basis)
        else:
            self.register_buffer("key_basis", key_basis, persistent=True)
            self.register_buffer("value_basis", value_basis, persistent=True)
        zeros = torch.zeros(self.num_key_value_heads, self.head_dim)
        self.register_buffer(
            "key_mean", zeros.clone() if key_mean is None else key_mean.float(), persistent=True
        )
        self.register_buffer(
            "value_mean", zeros.clone() if value_mean is None else value_mean.float(), persistent=True
        )
        self.fixed_rank_k = fixed_rank_k
        self.fixed_rank_v = fixed_rank_v
        self.sampled_rank_k = [self.head_dim] * self.num_key_value_heads
        self.sampled_rank_v = [self.head_dim] * self.num_key_value_heads
        self.mode = "teacher"
        self.register_buffer("key_sum", zeros.clone(), persistent=False)
        self.register_buffer("value_sum", zeros.clone(), persistent=False)
        self.register_buffer(
            "key_second", torch.zeros(self.num_key_value_heads, self.head_dim, self.head_dim),
            persistent=False,
        )
        self.register_buffer(
            "value_second", torch.zeros(self.num_key_value_heads, self.head_dim, self.head_dim),
            persistent=False,
        )
        self.statistics_count = 0

    def _bases(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.trainable_basis:
            return self.key_factor(), self.value_factor()
        return self.key_basis, self.value_basis

    def reset_statistics(self) -> None:
        self.key_sum.zero_()
        self.value_sum.zero_()
        self.key_second.zero_()
        self.value_second.zero_()
        self.statistics_count = 0

    def finalize_statistics(self) -> None:
        if self.statistics_count == 0:
            raise RuntimeError("Cannot initialize MatryoshkaKV without calibration activations")
        count = float(self.statistics_count)
        key_mean = self.key_sum / count
        value_mean = self.value_sum / count
        key_covariance = self.key_second / count - torch.einsum(
            "hd,he->hde", key_mean, key_mean
        )
        value_covariance = self.value_second / count - torch.einsum(
            "hd,he->hde", value_mean, value_mean
        )
        key_vectors = _stable_principal_basis(key_covariance)
        value_vectors = _stable_principal_basis(value_covariance)
        self.key_mean.copy_(key_mean)
        self.value_mean.copy_(value_mean)
        self.key_factor.initial_basis.copy_(key_vectors)
        self.value_factor.initial_basis.copy_(value_vectors)

    def _collect(self, key: torch.Tensor, value: torch.Tensor) -> None:
        key_values = key.detach().transpose(1, 2).reshape(-1, self.num_key_value_heads, self.head_dim)
        value_values = value.detach().transpose(1, 2).reshape(
            -1, self.num_key_value_heads, self.head_dim
        )
        self.key_sum.add_(key_values.float().sum(dim=0))
        self.value_sum.add_(value_values.float().sum(dim=0))
        self.key_second.add_(torch.einsum("nhd,nhe->hde", key_values.float(), key_values.float()))
        self.value_second.add_(
            torch.einsum("nhd,nhe->hde", value_values.float(), value_values.float())
        )
        self.statistics_count += key_values.shape[0]

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        output_attentions = bool(kwargs.pop("output_attentions", False))
        if position_embeddings is None:
            raise ValueError("MatryoshkaKV requires precomputed rotary position embeddings")
        batch, length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        value = self.v_proj(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        query, key = _apply_rope(query, key, *position_embeddings)
        if self.mode == "collect":
            self._collect(key, value)

        key_basis, value_basis = self._bases()
        key_basis = key_basis.to(device=hidden_states.device, dtype=hidden_states.dtype)
        value_basis = value_basis.to(device=hidden_states.device, dtype=hidden_states.dtype)
        key_mean = self.key_mean.to(device=hidden_states.device, dtype=hidden_states.dtype)
        value_mean = self.value_mean.to(device=hidden_states.device, dtype=hidden_states.dtype)
        if self.mode in {"teacher", "collect"}:
            key_ranks = [self.head_dim] * self.num_key_value_heads
            value_ranks = [self.head_dim] * self.num_key_value_heads
        elif self.fixed_rank_k is not None and self.fixed_rank_v is not None:
            key_ranks = [self.fixed_rank_k] * self.num_key_value_heads
            value_ranks = [self.fixed_rank_v] * self.num_key_value_heads
        else:
            key_ranks = self.sampled_rank_k
            value_ranks = self.sampled_rank_v

        uniform_fixed = (
            self.fixed_rank_k is not None
            and self.fixed_rank_v is not None
            and self.mode == "student"
        )
        if uniform_fixed:
            key_basis = key_basis[..., : self.fixed_rank_k]
            value_basis = value_basis[..., : self.fixed_rank_v]
        else:
            key_basis = _masked_basis(key_basis, key_ranks)
            value_basis = _masked_basis(value_basis, value_ranks)
        query_basis = key_basis.repeat_interleave(self.num_key_value_groups, dim=0)
        query_latent = torch.einsum("bhld,hdr->bhlr", query, query_basis)
        key_latent = torch.einsum(
            "bhld,hdr->bhlr", key - key_mean[None, :, None, :], key_basis
        )
        value_latent = torch.einsum(
            "bhld,hdr->bhlr", value - value_mean[None, :, None, :], value_basis
        )
        if past_key_values is not None:
            key_latent, value_latent = past_key_values.update(
                key_latent,
                value_latent,
                self.layer_idx,
                {"cache_position": cache_position},
            )
        key_latent = key_latent.repeat_interleave(self.num_key_value_groups, dim=1)
        value_latent = value_latent.repeat_interleave(self.num_key_value_groups, dim=1)
        output_latent, weights = attention_forward(
            query_latent,
            key_latent,
            value_latent,
            attention_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scaling,
            implementation=self.config._attn_implementation,
            output_attentions=output_attentions,
        )
        query_value_basis = value_basis.repeat_interleave(self.num_key_value_groups, dim=0)
        query_value_mean = value_mean.repeat_interleave(self.num_key_value_groups, dim=0)
        output = torch.einsum("bhlr,hdr->bhld", output_latent, query_value_basis)
        output = output + query_value_mean[None, :, None, :]
        output = output.transpose(1, 2).reshape(batch, length, -1).contiguous()
        return self.o_proj(output), weights


def replace_attention_modules(
    model: nn.Module,
    *,
    state: dict[str, Any] | None = None,
    trainable: bool = False,
) -> list[MatryoshkaAttention]:
    """Replace every decoder attention module and return replacements."""
    modules = []
    for index, layer in enumerate(model.model.layers):
        values = {} if state is None else state["layers"][index]
        replacement = MatryoshkaAttention(
            layer.self_attn,
            key_basis=values.get("key_basis"),
            value_basis=values.get("value_basis"),
            key_mean=values.get("key_mean"),
            value_mean=values.get("value_mean"),
            fixed_rank_k=values.get("rank_k"),
            fixed_rank_v=values.get("rank_v"),
            trainable=trainable,
        )
        replacement.mode = "student" if state is not None else "teacher"
        replacement.to(
            device=next(layer.self_attn.parameters()).device,
            dtype=next(layer.self_attn.parameters()).dtype,
        )
        layer.self_attn = replacement
        modules.append(replacement)
    return modules
