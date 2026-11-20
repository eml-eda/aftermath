"""Paper-derived primitives for the matched-budget MatryoshkaKV adaptation.

The upstream research repository does not currently declare a top-level
license, so this module is an independent implementation of the algorithms
described in arXiv:2410.14731 rather than copied source.
"""

from __future__ import annotations

import torch
from torch import nn


def centered_pca(samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the feature mean and a descending full orthogonal PCA basis."""
    values = samples.detach().float().reshape(-1, samples.shape[-1])
    mean = values.mean(dim=0)
    centered = values - mean
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    return mean, vh.transpose(0, 1).contiguous()


def cayley(skew_parameter: torch.Tensor, initial_basis: torch.Tensor) -> torch.Tensor:
    """Map an unconstrained square parameter to an orthogonal basis in FP32."""
    raw = skew_parameter.float()
    skew = 0.5 * (raw - raw.transpose(-1, -2))
    size = skew.shape[-1]
    identity = torch.eye(size, dtype=torch.float32, device=skew.device)
    # solve is more stable than explicitly forming (I-S)^{-1}.
    rotation = torch.linalg.solve(identity - skew, identity + skew)
    return rotation @ initial_basis.float()


class CayleyBasis(nn.Module):
    """Trainable full orthogonal basis anchored at a PCA initialization."""

    def __init__(self, initial_basis: torch.Tensor) -> None:
        super().__init__()
        if initial_basis.ndim < 2 or initial_basis.shape[-2] != initial_basis.shape[-1]:
            raise ValueError("Matryoshka bases must be square in their last two dimensions")
        self.register_buffer("initial_basis", initial_basis.detach().float().clone())
        self.raw = nn.Parameter(torch.zeros_like(self.initial_basis))

    def forward(self, rank: int | None = None) -> torch.Tensor:
        basis = cayley(self.raw, self.initial_basis)
        if rank is None:
            return basis
        if rank <= 0 or rank > basis.shape[-1]:
            raise ValueError(f"rank must be in [1, {basis.shape[-1]}]")
        return basis[..., :rank]


def rank_schedule(head_dim: int, levels: int = 8) -> tuple[int, ...]:
    """Return the nested rank schedule from the MatryoshkaKV paper."""
    if head_dim <= 0 or levels <= 0 or head_dim % levels:
        raise ValueError("head_dim must be positive and divisible by levels")
    step = head_dim // levels
    return tuple(step * index for index in range(1, levels + 1))


def sample_nested_ranks(
    shape: tuple[int, ...], schedule: tuple[int, ...], generator: torch.Generator
) -> torch.Tensor:
    """Sample independent schedule entries reproducibly."""
    if not schedule:
        raise ValueError("schedule cannot be empty")
    indices = torch.randint(len(schedule), shape, generator=generator)
    values = torch.tensor(schedule, dtype=torch.long)
    return values[indices]


def distillation_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    kl_weight: float = 0.25,
    ce_weight: float = 0.75,
) -> torch.Tensor:
    """MatryoshkaKV's forward-KL plus next-token cross-entropy objective."""
    teacher = teacher_logits.detach().float()
    student = student_logits.float()
    soft_targets = torch.softmax(teacher / temperature, dim=-1)
    log_probabilities = torch.log_softmax(student / temperature, dim=-1)
    kl = torch.nn.functional.kl_div(log_probabilities, soft_targets, reduction="none")
    kl = kl.sum(dim=-1).mean()
    shifted_logits = student[..., :-1, :].contiguous()
    shifted_labels = labels[..., 1:].contiguous().to(student.device)
    ce = torch.nn.functional.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]), shifted_labels.reshape(-1)
    )
    return kl_weight * temperature**2 * kl + ce_weight * ce


def logical_cache_ratio(key_ranks: torch.Tensor, value_ranks: torch.Tensor, head_dim: int) -> float:
    """Compute stored-rank ratio relative to an uncompressed KV cache."""
    if key_ranks.shape != value_ranks.shape:
        raise ValueError("K and V rank tensors must have the same shape")
    return float((key_ranks.sum() + value_ranks.sum()) / (2 * key_ranks.numel() * head_dim))
