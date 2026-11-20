"""Palu calibration, rank allocation, and grouped low-rank decomposition."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class PaluLayerRanks:
    k: tuple[int, ...]
    v: tuple[int, ...]

    def to_dict(self) -> dict[str, list[int]]:
        return {"k": list(self.k), "v": list(self.v)}


def validate_group_size(num_kv_heads: int, group_size: int) -> int:
    if group_size <= 0 or num_kv_heads % group_size:
        raise ValueError(
            f"head_group_size={group_size} must divide num_key_value_heads={num_kv_heads}"
        )
    return num_kv_heads // group_size


def allocate_fisher_uniform_ranks(
    fisher: list[dict[str, float]],
    *,
    target_ratio: float,
    num_kv_heads: int,
    head_dim: int,
    group_size: int,
    block_size: int = 32,
) -> tuple[list[PaluLayerRanks], float]:
    """Allocate per-layer K/V group ranks from Fisher importance."""
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be in (0, 1]")
    num_groups = validate_group_size(num_kv_heads, group_size)
    group_dim = group_size * head_dim
    entries = [(index, kind) for index in range(len(fisher)) for kind in ("k", "v")]
    weights = [max(float(fisher[index].get(kind, 0.0)), 0.0) for index, kind in entries]
    if not any(weights):
        weights = [1.0] * len(entries)

    if group_dim % block_size:
        raise ValueError("rank_block_size must divide the Palu group dimension")
    maximum_units = group_dim // block_size
    target_units = round(target_ratio * len(entries) * maximum_units)
    target_units = min(max(target_units, len(entries)), len(entries) * maximum_units)
    weight_sum = sum(weights)
    raw_units = [target_units * weight / weight_sum for weight in weights]
    units = [min(max(math.floor(value), 1), maximum_units) for value in raw_units]
    while sum(units) < target_units:
        candidates = [index for index, value in enumerate(units) if value < maximum_units]
        index = max(candidates, key=lambda item: (raw_units[item] - units[item], weights[item]))
        units[index] += 1
    while sum(units) > target_units:
        candidates = [index for index, value in enumerate(units) if value > 1]
        index = min(candidates, key=lambda item: (raw_units[item] - units[item], weights[item]))
        units[index] -= 1
    module_ranks = {entry: units[index] * block_size for index, entry in enumerate(entries)}
    full_total = len(fisher) * 2 * num_groups * group_dim

    ranks = [
        PaluLayerRanks(
            k=(module_ranks[(index, "k")],) * num_groups,
            v=(module_ranks[(index, "v")],) * num_groups,
        )
        for index in range(len(fisher))
    ]
    compressed_total = sum(sum(layer.k) + sum(layer.v) for layer in ranks)
    return ranks, compressed_total / full_total


def allocate_uniform_ranks(
    num_layers: int,
    *,
    target_ratio: float,
    num_kv_heads: int,
    head_dim: int,
    group_size: int,
    block_size: int = 32,
) -> tuple[list[PaluLayerRanks], float]:
    """Allocate one identical block-aligned rank to every layer/pathway/group."""
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be in (0, 1]")
    num_groups = validate_group_size(num_kv_heads, group_size)
    group_dim = group_size * head_dim
    if group_dim % block_size:
        raise ValueError("rank_block_size must divide the Palu group dimension")
    units = min(max(round(target_ratio * group_dim / block_size), 1), group_dim // block_size)
    rank = units * block_size
    layer = PaluLayerRanks(k=(rank,) * num_groups, v=(rank,) * num_groups)
    return [layer for _ in range(num_layers)], rank / group_dim


def save_palu_config(
    path: Path,
    *,
    layers: list[PaluLayerRanks],
    requested_ratio: float,
    actual_ratio: float,
    group_size: int,
    rank_block_size: int,
    search: str = "fisher_uniform",
) -> Path:
    payload = {
        "schema_version": 1,
        "method": "palu",
        "search": search,
        "decomposition": "whiten",
        "head_group_size": group_size,
        "rank_block_size": rank_block_size,
        "requested_ratio": requested_ratio,
        "actual_ratio": actual_ratio,
        "layers": [layer.to_dict() for layer in layers],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_palu_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "palu_config.json"
    payload = json.loads(path.read_text())
    if payload.get("method") not in {"palu", "recalkv", "matryoshka_kv"} or not payload.get(
        "layers"
    ):
        raise ValueError(f"Invalid Palu configuration: {path}")
    return payload


def _whitened_factorization(
    weight: torch.Tensor, covariance: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return output and input factors for W using Palu's whitening objective."""
    dtype = weight.dtype
    covariance = covariance.float()
    covariance = (covariance + covariance.T) * 0.5
    diagonal_scale = covariance.diagonal().mean().abs().clamp_min(1.0)
    eye = torch.eye(covariance.shape[0], dtype=covariance.dtype)
    for relative_jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        try:
            scale = torch.linalg.cholesky(covariance + relative_jitter * diagonal_scale * eye)
            break
        except torch.linalg.LinAlgError:
            continue
    else:
        raise ValueError("Calibration covariance is not numerically positive semidefinite")
    scaled_weight = weight.float() @ scale
    u, singular, vh = torch.linalg.svd(scaled_weight, full_matrices=False)
    root = singular[:rank].sqrt()
    left = u[:, :rank] * root.unsqueeze(0)
    right = root.unsqueeze(1) * (vh[:rank] @ torch.linalg.inv(scale))
    return left.to(dtype), right.to(dtype)


class GroupedLowRankProjection(nn.Module):
    """Grouped projection whose latent output is suitable for KV caching."""

    def __init__(
        self,
        in_features: int,
        group_dim: int,
        ranks: list[int] | tuple[int, ...],
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if len(set(ranks)) != 1:
            raise ValueError(
                "The reference Palu cache currently requires uniform rank within a layer"
            )
        self.ranks = tuple(int(rank) for rank in ranks)
        self.group_dim = int(group_dim)
        self.num_groups = len(self.ranks)
        self.latent_rank = self.ranks[0]
        self.down = nn.Linear(in_features, self.num_groups * self.latent_rank, bias=False)
        self.up = nn.Parameter(torch.empty(self.num_groups, self.group_dim, self.latent_rank))
        self.bias = nn.Parameter(torch.zeros(self.num_groups, self.group_dim)) if bias else None
        nn.init.normal_(self.up, std=0.02)

    def project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Go through __call__: CPU-offload hooks must materialize this module's
        # parameters even when callers request only the latent projection.
        return self(hidden_states, operation="project")

    def _project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = (*hidden_states.shape[:-1], self.num_groups, self.latent_rank)
        return self.down(hidden_states).view(shape)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        return self(latents, operation="reconstruct")

    def _reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        output = torch.einsum("...gr,gdr->...gd", latents, self.up)
        if self.bias is not None:
            output = output + self.bias
        return output

    def forward(self, hidden_states: torch.Tensor, *, operation: str = "full") -> torch.Tensor:
        if operation == "project":
            return self._project(hidden_states)
        if operation == "reconstruct":
            return self._reconstruct(hidden_states)
        if operation != "full":
            raise ValueError(f"Unknown grouped projection operation: {operation}")
        output = self._reconstruct(self._project(hidden_states))
        return output.flatten(-2)

    @classmethod
    def from_linear_whiten(
        cls,
        module: nn.Linear,
        ranks: list[int] | tuple[int, ...],
        covariance: torch.Tensor,
    ) -> GroupedLowRankProjection:
        group_dim = module.out_features // len(ranks)
        result = cls(module.in_features, group_dim, ranks, bias=module.bias is not None)
        result.to(device=module.weight.device, dtype=module.weight.dtype)
        weights = module.weight.detach().view(len(ranks), group_dim, module.in_features)
        down = []
        for index, rank in enumerate(ranks):
            left, right = _whitened_factorization(weights[index], covariance, rank)
            result.up.data[index].copy_(left)
            down.append(right)
        result.down.weight.data.copy_(torch.cat(down, dim=0))
        if module.bias is not None:
            result.bias.data.copy_(module.bias.detach().view(len(ranks), group_dim))
        return result


def fuse_value_projection(target, source_o_proj: nn.Linear, value_projection) -> None:
    """Fuse reconstructed value heads into a Palu output projection."""
    rank = value_projection.latent_rank
    for query_head in range(target.num_heads):
        kv_head = query_head // target.num_key_value_groups
        group = kv_head // target.value_head_group_size
        offset = kv_head % target.value_head_group_size
        value_up = value_projection.up.data[
            group, offset * target.head_dim : (offset + 1) * target.head_dim
        ]
        source_slice = source_o_proj.weight.data[
            :, query_head * target.head_dim : (query_head + 1) * target.head_dim
        ]
        target.o_proj.weight.data[:, query_head * rank : (query_head + 1) * rank] = (
            source_slice @ value_up
        )
    if source_o_proj.bias is not None and target.o_proj.bias is not None:
        target.o_proj.bias.data.copy_(source_o_proj.bias.data)


def grouped_projection_diagnostics(
    projection: GroupedLowRankProjection,
    source: nn.Linear,
    covariance: torch.Tensor,
) -> dict[str, float | int | bool]:
    """Measure reconstruction and stored-factor stability without dense covariance products."""
    groups = projection.num_groups
    weights = source.weight.detach().float().view(groups, projection.group_dim, -1)
    down = projection.down.weight.detach().float().view(groups, projection.latent_rank, -1)
    up = projection.up.detach().float()
    reconstructed = torch.einsum("gdr,gri->gdi", up, down)
    residual = weights - reconstructed
    diagonal = covariance.detach().float().diagonal().clamp_min(0)
    scale = diagonal.sqrt().view(1, 1, -1)
    denominator = torch.linalg.vector_norm(weights).clamp_min(1e-12)
    weighted_denominator = torch.linalg.vector_norm(weights * scale).clamp_min(1e-12)
    positive = diagonal[diagonal > 0]
    diagonal_condition = (
        float(positive.max() / positive.min()) if positive.numel() else float("inf")
    )
    return {
        "num_groups": groups,
        "group_dim": projection.group_dim,
        "latent_rank": projection.latent_rank,
        "relative_weight_error": float(torch.linalg.vector_norm(residual) / denominator),
        "diagonal_weighted_error": float(
            torch.linalg.vector_norm(residual * scale) / weighted_denominator
        ),
        "up_norm": float(torch.linalg.vector_norm(up)),
        "down_norm": float(torch.linalg.vector_norm(down)),
        "up_abs_max": float(up.abs().max()),
        "down_abs_max": float(down.abs().max()),
        "covariance_diagonal_condition": diagonal_condition,
        "finite": bool(torch.isfinite(up).all() and torch.isfinite(down).all()),
    }
