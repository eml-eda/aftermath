"""Reusable diagnostics, losses, and checkpoints for factor experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


def reconstruction_loss(
    reference: torch.Tensor,
    prediction: torch.Tensor,
    kind: str = "relative",
    reference_attention: torch.Tensor | None = None,
    prediction_attention: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute one explicitly selected decoder-output reconstruction loss."""
    reference = reference.float()
    prediction = prediction.float()
    if reference.shape != prediction.shape:
        raise ValueError(
            "Decoder reconstruction tensors must have identical shapes; "
            f"reference={tuple(reference.shape)}, prediction={tuple(prediction.shape)}"
        )
    if reference.ndim != 3:
        raise ValueError(
            f"Expected decoder outputs [batch, sequence, hidden], got {tuple(reference.shape)}"
        )
    difference = reference - prediction
    if kind == "relative":
        numerator = torch.linalg.vector_norm(difference, dim=(1, 2))
        denominator = torch.linalg.vector_norm(reference, dim=(1, 2)).clamp_min(1e-8)
        return (numerator / denominator).mean()
    if kind == "per_token":
        numerator = torch.linalg.vector_norm(difference, dim=-1)
        denominator = torch.linalg.vector_norm(reference, dim=-1).clamp_min(1e-8)
        return (numerator / denominator).mean()
    if kind == "layer_normalized":
        normalized_reference = torch.nn.functional.layer_norm(reference, (reference.shape[-1],))
        normalized_prediction = torch.nn.functional.layer_norm(prediction, (prediction.shape[-1],))
        return torch.nn.functional.mse_loss(normalized_prediction, normalized_reference)
    relative = reconstruction_loss(reference, prediction, "relative")
    cosine = (
        1
        - torch.nn.functional.cosine_similarity(
            reference.reshape(reference.shape[0], -1),
            prediction.reshape(prediction.shape[0], -1),
        ).mean()
    )
    if kind == "relative_cosine":
        return relative + 0.01 * cosine
    if kind == "relative_attention_aux":
        if reference_attention is None or prediction_attention is None:
            raise ValueError("relative_attention_aux requires both attention outputs")
        attention_error = reconstruction_loss(
            reference_attention,
            prediction_attention,
            "relative",
        )
        return relative + 0.001 * attention_error
    raise ValueError(f"Unknown reconstruction loss {kind!r}")


def append_jsonl(path: str | Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def checkpoint_path(
    root: str | Path | None,
    layer: int,
    pathway: str,
    rank: int,
) -> Path | None:
    if root is None:
        return None
    return Path(root) / f"layer_{layer}" / pathway / f"rank_{rank}.pt"


def save_training_checkpoint(
    path: Path | None,
    *,
    models: list[torch.nn.Module],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_loss: float,
    best_states: list[dict[str, torch.Tensor]],
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "models": [model.state_dict() for model in models],
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "best_states": best_states,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        temporary,
    )
    os.replace(temporary, path)


def load_training_checkpoint(
    path: Path | None,
    *,
    models: list[torch.nn.Module],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[int, int, float, list[dict[str, torch.Tensor]]] | None:
    if path is None or not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    for model, state in zip(models, payload["models"], strict=True):
        model.load_state_dict(state)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    torch.set_rng_state(payload["torch_rng_state"])
    if torch.cuda.is_available() and payload.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
    return (
        int(payload["epoch"]) + 1,
        int(payload["global_step"]),
        float(payload["best_loss"]),
        list(payload["best_states"]),
    )
