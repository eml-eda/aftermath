# SPDX-License-Identifier: MIT AND Apache-2.0
# Portions adapted from ReCalKV (Apache-2.0); modified for AfterMath.
# See docs/THIRD_PARTY_NOTICES.md and docs/licenses/Apache-2.0.txt.

"""ReCalKV head reordering and offline value calibration primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HeadPermutation:
    """A deterministic grouping order and its inverse."""

    order: tuple[int, ...]
    inverse: tuple[int, ...]


def linear_cka(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Linear centered-kernel alignment used by ReCalKV HSR."""
    x = left.float() - left.float().mean(dim=0, keepdim=True)
    y = right.float() - right.float().mean(dim=0, keepdim=True)
    # ||X.T Y||_F² = <XX.T, YY.T>; heads have far fewer rows
    # (typically 128) than input features (4096+).
    gram_x = x @ x.T
    gram_y = y @ y.T
    numerator = (gram_x * gram_y).sum()
    denominator = torch.linalg.vector_norm(gram_x) * torch.linalg.vector_norm(gram_y)
    return numerator / denominator.clamp_min(1e-12)


@torch.no_grad()
def cka_matrix(weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Return pairwise CKA for contiguous output-head blocks."""
    if weight.ndim != 2 or num_heads <= 0 or weight.shape[0] % num_heads:
        raise ValueError("Weight rows must divide evenly into heads")
    heads = weight.float().view(num_heads, weight.shape[0] // num_heads, weight.shape[1])
    heads = heads - heads.mean(dim=1, keepdim=True)
    grams = (heads @ heads.transpose(1, 2)).flatten(1)
    norms = torch.linalg.vector_norm(grams, dim=1)
    result = (grams @ grams.T) / (norms[:, None] * norms[None, :]).clamp_min(1e-12)
    # Preserve historical self-similarity, including zero/constant head blocks.
    result.fill_diagonal_(1.0)
    return result


def greedy_head_permutation(similarity: torch.Tensor, group_size: int) -> HeadPermutation:
    """Greedily place mutually similar heads into fixed-size groups."""
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("Similarity must be square")
    count = similarity.shape[0]
    if group_size <= 0 or count % group_size:
        raise ValueError("group_size must divide the head count")
    groups: list[list[int]] = [[] for _ in range(count // group_size)]
    assigned = [-1] * count
    edges = sorted(
        ((float(similarity[i, j]), i, j) for i in range(count) for j in range(i + 1, count)),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    for _, first, second in edges:
        first_group, second_group = assigned[first], assigned[second]
        if first_group < 0 and second_group < 0:
            target = next((index for index, group in enumerate(groups) if len(group) <= group_size - 2), None)
            if target is not None:
                groups[target].extend((first, second))
                assigned[first] = assigned[second] = target
        elif first_group >= 0 and second_group < 0 and len(groups[first_group]) < group_size:
            groups[first_group].append(second)
            assigned[second] = first_group
        elif second_group >= 0 and first_group < 0 and len(groups[second_group]) < group_size:
            groups[second_group].append(first)
            assigned[first] = second_group
    remaining = [head for head, group in enumerate(assigned) if group < 0]
    for group in groups:
        while len(group) < group_size:
            group.append(remaining.pop(0))
    order = tuple(head for group in groups for head in group)
    inverse_values = [0] * count
    for new, old in enumerate(order):
        inverse_values[old] = new
    return HeadPermutation(order, tuple(inverse_values))


def reorder_output_heads(weight: torch.Tensor, order: tuple[int, ...]) -> torch.Tensor:
    """Reorder contiguous projection-output head blocks."""
    heads = weight.view(len(order), weight.shape[0] // len(order), weight.shape[1])
    return heads[list(order)].reshape_as(weight)


def calibrated_low_rank_factors(
    inputs: torch.Tensor,
    outputs: torch.Tensor,
    rank: int,
    *,
    iterations: int = 1,
    ridge: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit X @ right.T @ left.T to observed outputs with alternating ridge solves."""
    x = inputs.detach().float().reshape(-1, inputs.shape[-1])
    y = outputs.detach().float().reshape(-1, outputs.shape[-1])
    if x.shape[0] != y.shape[0]:
        raise ValueError("Inputs and outputs must contain the same observations")
    _, _, vh = torch.linalg.svd(y, full_matrices=False)
    left = vh[:rank].transpose(0, 1).contiguous()
    eye_rank = torch.eye(rank, device=x.device, dtype=torch.float32)
    eye_input = torch.eye(x.shape[1], device=x.device, dtype=torch.float32)
    for _ in range(max(1, iterations)):
        target_latent = y @ left
        right_t = torch.linalg.solve(x.transpose(0, 1) @ x + ridge * eye_input, x.transpose(0, 1) @ target_latent)
        latent = x @ right_t
        left_t = torch.linalg.solve(latent.transpose(0, 1) @ latent + ridge * eye_rank, latent.transpose(0, 1) @ y)
        left = left_t.transpose(0, 1).contiguous()
    return left, right_t.transpose(0, 1).contiguous()


def calibrated_factors_from_covariance(
    weight: torch.Tensor,
    covariance: torch.Tensor,
    rank: int,
    *,
    iterations: int = 1,
    ridge: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline-calibrate W≈left@right from activation sufficient statistics."""
    w = weight.detach().float()
    covariance = covariance.detach().float()
    covariance = 0.5 * (covariance + covariance.T)
    scale = covariance.diagonal().mean().abs().clamp_min(1.0)
    output_covariance = w @ covariance @ w.T
    _, vectors = torch.linalg.eigh(0.5 * (output_covariance + output_covariance.T))
    left = vectors[:, -rank:].flip(-1).contiguous()
    rank_eye = torch.eye(rank, device=w.device, dtype=torch.float32)
    for _ in range(max(1, iterations)):
        right = torch.linalg.solve(left.T @ left + ridge * rank_eye, left.T @ w)
        latent_covariance = right @ covariance @ right.T
        cross = right @ covariance @ w.T
        left = torch.linalg.solve(
            latent_covariance + ridge * scale * rank_eye, cross
        ).T.contiguous()
        right = torch.linalg.solve(left.T @ left + ridge * rank_eye, left.T @ w)
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise FloatingPointError("Offline value calibration produced non-finite factors")
    return left.to(weight.dtype), right.to(weight.dtype)
