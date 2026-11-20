"""Trainable low-rank factor parameterizations used by StiefAttention.

The original implementation represented every compression using an orthogonal
basis ``U`` and reconstructed activations with ``U @ U.T``.  This module makes
the encoder/decoder distinction explicit so the training, selection, and
export paths can compare orthogonal, pseudoinverse, and untied factors without
duplicating attention implementations.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from aftermath_kv.decomposition.nets import MLP_Vanilla

FACTOR_SCHEMA_VERSION = 1
PARAMETERIZATIONS = (
    "mlp_qr",
    "direct_qr",
    "stiefel",
    "direct_square_qr",
    "pseudoinverse",
    "untied",
    "naive_tied",
)
INITIALIZATIONS = (
    "random_gaussian",
    "random_orthogonal",
    "activation_svd",
    "weight_svd",
    "eigen",
    "covariance_weighted",
)


@dataclass
class FactorPair:
    """An encoder/decoder pair acting on the final feature dimension.

    ``encoder`` has shape ``[..., input_dim, rank]`` and ``decoder`` has
    shape ``[..., rank, input_dim]``.  Leading dimensions normally identify
    KV heads or head groups.
    """

    encoder: torch.Tensor
    decoder: torch.Tensor
    parameterization: str = "legacy_orthogonal"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return int(self.encoder.shape[-1])

    @property
    def input_dim(self) -> int:
        return int(self.encoder.shape[-2])

    def to(self, *args: Any, **kwargs: Any) -> FactorPair:
        return FactorPair(
            self.encoder.to(*args, **kwargs),
            self.decoder.to(*args, **kwargs),
            self.parameterization,
            dict(self.metadata),
        )

    def detach(self) -> FactorPair:
        return FactorPair(
            self.encoder.detach(),
            self.decoder.detach(),
            self.parameterization,
            dict(self.metadata),
        )

    def cpu(self) -> FactorPair:
        return self.to("cpu")

    def as_payload(self) -> dict[str, Any]:
        return {
            "schema_version": FACTOR_SCHEMA_VERSION,
            "parameterization": self.parameterization,
            "encoder": self.encoder.detach().cpu(),
            "decoder": self.decoder.detach().cpu(),
            "metadata": dict(self.metadata),
        }


def as_factor_pair(value: Any, rank: int | None = None) -> FactorPair:
    """Convert a legacy basis tensor or structured payload to ``FactorPair``."""
    if isinstance(value, FactorPair):
        factor = value
    elif isinstance(value, Mapping) and "encoder" in value and "decoder" in value:
        factor = FactorPair(
            encoder=value["encoder"],
            decoder=value["decoder"],
            parameterization=str(value.get("parameterization", "structured")),
            metadata=dict(value.get("metadata", {})),
        )
    elif isinstance(value, torch.Tensor):
        basis = value
        factor = FactorPair(
            encoder=basis,
            decoder=basis.transpose(-1, -2),
            parameterization="legacy_orthogonal",
        )
    else:
        raise TypeError(f"Unsupported factor value: {type(value).__name__}")

    if rank is None or factor.rank == rank:
        return factor
    if rank <= 0 or rank > factor.rank:
        raise ValueError(f"Requested rank {rank} outside available rank 1..{factor.rank}")
    return FactorPair(
        factor.encoder[..., :rank],
        factor.decoder[..., :rank, :],
        factor.parameterization,
        dict(factor.metadata),
    )


def save_factor(path: str | Path, factor: FactorPair) -> Path:
    """Atomically save a factor checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(factor.as_payload(), temporary)
    os.replace(temporary, path)
    return path


def load_factor(path: str | Path, *, rank: int | None = None) -> FactorPair:
    """Load either a structured factor or a legacy basis tensor."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    return as_factor_pair(payload, rank)


def stack_factors(factors: list[FactorPair]) -> FactorPair:
    if not factors:
        raise ValueError("At least one factor is required")
    parameterizations = {factor.parameterization for factor in factors}
    if len(parameterizations) != 1:
        raise ValueError("Cannot stack factors with different parameterizations")
    return FactorPair(
        torch.stack([factor.encoder for factor in factors]),
        torch.stack([factor.decoder for factor in factors]),
        factors[0].parameterization,
        {"num_groups": len(factors)},
    )


def apply_factor(inputs: torch.Tensor, factor: FactorPair) -> torch.Tensor:
    """Encode and reconstruct a tensor along its last dimension."""
    return (inputs @ factor.encoder) @ factor.decoder


def stable_pseudoinverse(
    matrix: torch.Tensor,
    *,
    relative_epsilon: float = 1e-5,
    minimum_epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a ridge pseudoinverse and the regularized Gram matrix.

    All linear algebra is intentionally performed in fp32.  ``matrix`` may
    contain leading batch/head dimensions.
    """
    source_dtype = matrix.dtype
    value = matrix.float()
    gram = value.transpose(-1, -2) @ value
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(minimum_epsilon)
    epsilon = (relative_epsilon * scale).clamp_min(minimum_epsilon)
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    regularized = gram + epsilon[..., None, None] * eye
    chol, info = torch.linalg.cholesky_ex(regularized)
    if torch.any(info):
        failing = torch.nonzero(info, as_tuple=False).flatten().tolist()
        raise torch.linalg.LinAlgError(f"Cholesky failed for factor batches {failing}")
    rhs = value.transpose(-1, -2)
    result = torch.cholesky_solve(rhs, chol)
    return result.to(source_dtype), regularized


def factor_diagnostics(factor: FactorPair) -> dict[str, float]:
    """Return finite conditioning diagnostics suitable for JSON logging."""
    singular = torch.linalg.svdvals(factor.encoder.detach().float())
    minimum = singular.amin().item()
    maximum = singular.amax().item()
    condition = math.inf if minimum == 0 else maximum / minimum
    gram = factor.encoder.detach().float().transpose(-1, -2) @ factor.encoder.detach().float()
    orthogonality = (
        torch.linalg.matrix_norm(gram - torch.eye(gram.shape[-1], device=gram.device), ord="fro")
        .mean()
        .item()
    )
    return {
        "singular_min": float(minimum),
        "singular_max": float(maximum),
        "condition_number": float(condition),
        "encoder_norm": float(torch.linalg.vector_norm(factor.encoder.detach().float()).item()),
        "decoder_norm": float(torch.linalg.vector_norm(factor.decoder.detach().float()).item()),
        "orthogonality_error": float(orthogonality),
    }


def _orthogonal_columns(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    q, _ = torch.linalg.qr(matrix.float(), mode="reduced")
    return q[:, :rank]


def _activation_basis(samples: torch.Tensor, rank: int) -> torch.Tensor:
    flattened = samples.detach().float().reshape(-1, samples.shape[-1])
    _, _, vh = torch.linalg.svd(flattened, full_matrices=False)
    return vh[:rank].transpose(0, 1).contiguous()


def _weight_basis(weight: torch.Tensor, rank: int) -> torch.Tensor:
    """Return dominant output-space directions from one or more head weights."""
    values = weight.detach().float()
    if values.ndim == 2:
        values = values.unsqueeze(0)
    covariance = values @ values.transpose(-1, -2)
    covariance = covariance.sum(dim=0)
    _, eigenvectors = torch.linalg.eigh(covariance)
    return eigenvectors[:, -rank:].flip(-1).contiguous()


def covariance_weighted_basis(
    weight: torch.Tensor, input_covariance: torch.Tensor, rank: int
) -> torch.Tensor:
    """Return output directions ranked by activation-weighted covariance."""
    values = weight.detach().float()
    if values.ndim == 2:
        values = values.unsqueeze(0)
    covariance = input_covariance.detach().to(device=values.device, dtype=torch.float32)
    covariance = (covariance + covariance.transpose(-1, -2)) * 0.5
    output_covariance = values @ covariance @ values.transpose(-1, -2)
    output_covariance = output_covariance.sum(dim=0)
    _, eigenvectors = torch.linalg.eigh(output_covariance)
    return eigenvectors[:, -rank:].flip(-1).contiguous()


def initial_encoder(
    input_dim: int,
    rank: int,
    initialization: str,
    *,
    samples: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    input_covariance: torch.Tensor | None = None,
    initial_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    if initialization not in INITIALIZATIONS:
        raise ValueError(f"Unknown initialization {initialization!r}")
    if initialization == "random_gaussian":
        return torch.randn(input_dim, rank) / math.sqrt(input_dim)
    if initialization == "random_orthogonal":
        return _orthogonal_columns(torch.randn(input_dim, rank), rank)
    if initialization == "activation_svd":
        if samples is None:
            raise ValueError("activation_svd initialization requires samples")
        return _activation_basis(samples, rank)
    if initialization == "weight_svd":
        if weight is None:
            raise ValueError("weight_svd initialization requires weight")
        return _weight_basis(weight, rank)
    if initialization == "eigen":
        if initial_basis is not None:
            return as_factor_pair(initial_basis, rank).encoder.detach().float().clone()
        if samples is None:
            raise ValueError("eigen initialization requires initial_basis or activation samples")
        # The repository's EigenAttention path uses right singular vectors of
        # calibration activations for its K/V bases.
        return _activation_basis(samples, rank)
    if weight is None or input_covariance is None:
        raise ValueError("covariance_weighted initialization requires weight and input_covariance")
    return covariance_weighted_basis(weight, input_covariance, rank)


class TrainableFactor(nn.Module):
    """Base class for factor parameterizations."""

    parameterization: str

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        raise NotImplementedError

    def regularization_loss(self) -> torch.Tensor:
        parameter = next(self.parameters())
        return parameter.new_zeros(())

    def retract_(self) -> None:
        """Optional post-optimizer Stiefel retraction."""


class MLPQRFactor(TrainableFactor):
    parameterization = "mlp_qr"

    def __init__(self, input_dim: int, rank: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.rank = rank
        self.predictor = MLP_Vanilla(input_dim, input_dim, hidden_dim)

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        if samples is None:
            raise ValueError("mlp_qr requires activation samples")
        basis = self.predictor(samples)[..., : self.rank]
        return FactorPair(basis, basis.transpose(-1, -2), self.parameterization)


class DirectQRFactor(TrainableFactor):
    parameterization = "direct_qr"

    def __init__(self, encoder: torch.Tensor) -> None:
        super().__init__()
        self.raw = nn.Parameter(encoder.float())

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        del samples
        basis = _orthogonal_columns(self.raw, self.raw.shape[-1])
        return FactorPair(basis, basis.transpose(-1, -2), self.parameterization)


class StiefelFactor(DirectQRFactor):
    parameterization = "stiefel"

    def retract_(self) -> None:
        with torch.no_grad():
            self.raw.copy_(_orthogonal_columns(self.raw, self.raw.shape[-1]))


class DirectSquareQRFactor(TrainableFactor):
    parameterization = "direct_square_qr"

    def __init__(self, input_dim: int, rank: int, encoder: torch.Tensor) -> None:
        super().__init__()
        self.rank = rank
        raw = torch.randn(input_dim, input_dim) / math.sqrt(input_dim)
        raw[:, :rank] = encoder
        self.raw = nn.Parameter(raw.float())

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        del samples
        basis = _orthogonal_columns(self.raw, self.rank)
        return FactorPair(basis, basis.transpose(-1, -2), self.parameterization)


class PseudoinverseFactor(TrainableFactor):
    parameterization = "pseudoinverse"

    def __init__(
        self,
        encoder: torch.Tensor,
        *,
        regularization: str = "ridge",
        regularization_weight: float = 1e-3,
    ) -> None:
        super().__init__()
        if regularization not in {"ridge", "soft_orthogonality", "logdet_scale"}:
            raise ValueError(f"Unknown pseudoinverse regularization {regularization!r}")
        self.raw = nn.Parameter(encoder.float())
        self.regularization = regularization
        self.regularization_weight = float(regularization_weight)

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        del samples
        decoder, gram = stable_pseudoinverse(self.raw)
        return FactorPair(
            self.raw,
            decoder,
            self.parameterization,
            {"regularization": self.regularization, "gram": gram.detach().cpu()},
        )

    def regularization_loss(self) -> torch.Tensor:
        if self.regularization == "ridge":
            return self.raw.new_zeros(())
        gram = self.raw.transpose(-1, -2) @ self.raw
        rank = gram.shape[-1]
        eye = torch.eye(rank, device=gram.device, dtype=gram.dtype)
        if self.regularization == "soft_orthogonality":
            return self.regularization_weight * (gram - eye).square().mean()
        regularized = gram + 1e-6 * eye
        sign, logabsdet = torch.linalg.slogdet(regularized)
        barrier = torch.where(sign > 0, -logabsdet / rank, torch.full_like(logabsdet, 1e6))
        scale = torch.trace(gram) / rank
        return self.regularization_weight * (barrier + scale)


class UntiedFactor(TrainableFactor):
    parameterization = "untied"

    def __init__(
        self,
        encoder: torch.Tensor,
        *,
        balanced_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = nn.Parameter(encoder.float())
        self.decoder = nn.Parameter(encoder.transpose(-1, -2).float().clone())
        self.balanced_weight = float(balanced_weight)

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        del samples
        return FactorPair(self.encoder, self.decoder, self.parameterization)

    def regularization_loss(self) -> torch.Tensor:
        if self.balanced_weight == 0:
            return self.encoder.new_zeros(())
        left = self.encoder.transpose(-1, -2) @ self.encoder
        right = self.decoder @ self.decoder.transpose(-1, -2)
        return self.balanced_weight * (left - right).square().mean()


class NaiveTiedFactor(TrainableFactor):
    parameterization = "naive_tied"

    def __init__(self, encoder: torch.Tensor) -> None:
        super().__init__()
        self.raw = nn.Parameter(encoder.float())

    def factor(self, samples: torch.Tensor | None = None) -> FactorPair:
        del samples
        return FactorPair(self.raw, self.raw.transpose(-1, -2), self.parameterization)


def make_factor(
    parameterization: str,
    input_dim: int,
    rank: int,
    *,
    initialization: str = "random_orthogonal",
    samples: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    input_covariance: torch.Tensor | None = None,
    initial_basis: torch.Tensor | None = None,
    regularization: str = "ridge",
    regularization_weight: float = 1e-3,
) -> TrainableFactor:
    """Construct one trainable factor with a reproducible initialization."""
    if parameterization not in PARAMETERIZATIONS:
        raise ValueError(f"Unknown parameterization {parameterization!r}")
    if parameterization == "mlp_qr":
        return MLPQRFactor(input_dim, rank)

    encoder = initial_encoder(
        input_dim,
        rank,
        initialization,
        samples=samples,
        weight=weight,
        input_covariance=input_covariance,
        initial_basis=initial_basis,
    )
    if parameterization == "direct_qr":
        return DirectQRFactor(encoder)
    if parameterization == "stiefel":
        return StiefelFactor(encoder)
    if parameterization == "direct_square_qr":
        return DirectSquareQRFactor(input_dim, rank, encoder)
    if parameterization == "pseudoinverse":
        return PseudoinverseFactor(
            encoder,
            regularization=regularization,
            regularization_weight=regularization_weight,
        )
    if parameterization == "untied":
        balanced_weight = regularization_weight if regularization == "balanced" else 0.0
        return UntiedFactor(encoder, balanced_weight=balanced_weight)
    return NaiveTiedFactor(encoder)
