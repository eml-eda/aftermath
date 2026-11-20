"""Layerwise decoder-output fitting of the experimental compressed tail.

Only the new latent bottlenecks are optimized. Parent factors remain frozen;
parent-prefix outputs, not benchmark examples, provide the training targets.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import MethodType

import torch

from aftermath_kv.cache.eviction import CompositionPolicy, LatentBottleneck, composition_forward
from aftermath_kv.training.losses import reconstruction_loss
from aftermath_kv.training.palu import _capture_first_layer_inputs, _target_forward


def _layer_output(layer, batch):
    positions = torch.arange(batch.shape[1], device=batch.device)[None]
    return _target_forward(layer, batch, None, positions)


def initialize_bottleneck(projection, hidden: torch.Tensor, *, divisor: int = 8) -> LatentBottleneck:
    """Activation second-moment SVD without retaining all projected activations."""
    groups, width = projection.num_groups, projection.latent_rank
    rank = max(1, math.ceil(width / divisor))
    device = next(projection.parameters()).device
    covariance = torch.zeros(groups, width, width, device=device, dtype=torch.float32)
    with torch.no_grad():
        for sample in hidden:
            z = projection.project(sample[None].to(device)).squeeze(0).float()
            covariance += torch.einsum("tgr,tgs->grs", z, z)
        _, vectors = torch.linalg.eigh(covariance)
    module = LatentBottleneck(groups, width, rank).to(device)
    with torch.no_grad():
        module.encoder.copy_(vectors[..., -rank:])
        module.decoder.copy_(vectors[..., -rank:].transpose(-1, -2))
    return module


def attach_tail(attention: torch.nn.Module, payload: dict) -> None:
    for pathway in ("k", "v"):
        state = payload[pathway]
        groups, width, rank = state["encoder"].shape
        module = LatentBottleneck(groups, width, rank)
        module.load_state_dict(state)
        module.to(next(attention.parameters()).device)
        setattr(attention, f"tail_{pathway}", module)


def train_tail(model, calibration_loader, update_loader, output: Path, *, device,
               calibration_samples=256, update_samples=256, steps=50,
               learning_rate=3e-4, seed=1):
    """Resume by completed layer; atomically save only small adapter tensors."""
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model.cpu().eval()
    calibration, _, _ = _capture_first_layer_inputs(
        model, calibration_loader, num_samples=calibration_samples, device=device,
    )
    inputs, _, _ = _capture_first_layer_inputs(
        model, update_loader, num_samples=update_samples, device=device,
    )
    metrics = []
    for index, source in enumerate(model.model.layers):
        print(f"tail refinement layer {index + 1}/{len(model.model.layers)}", flush=True)
        storage_dtype = next(source.parameters()).dtype
        source.to(device=device, dtype=torch.float32)
        calibration_next = torch.empty_like(calibration)
        references = torch.empty_like(inputs)
        with torch.no_grad():
            for batch_index, sample in enumerate(calibration):
                calibration_next[batch_index].copy_(
                    _layer_output(source, sample[None].to(device).float())[0].cpu()
                )
            for batch_index, sample in enumerate(inputs):
                references[batch_index].copy_(
                    _layer_output(source, sample[None].to(device).float())[0].cpu()
                )
        path = output / f"layer_{index}.pt"
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
            metrics.append(record["metrics"])
        else:
            target = copy.deepcopy(source).eval()
            for parameter in target.parameters():
                parameter.requires_grad_(False)
            # Projection inputs are post input-layernorm, not residual states.
            normalized = torch.empty_like(calibration, dtype=torch.float32)
            with torch.no_grad():
                for j, sample in enumerate(calibration):
                    normalized[j].copy_(source.input_layernorm(sample.to(device).float()).cpu())
            attention = target.self_attn
            attention.tail_k = initialize_bottleneck(attention.k_proj, normalized)
            attention.tail_v = initialize_bottleneck(attention.v_proj, normalized)
            del normalized
            attention.composition_policy = CompositionPolicy()
            attention.tail_training = True
            attention.forward = MethodType(composition_forward, attention)
            parameters = list(attention.tail_k.parameters()) + list(attention.tail_v.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
            generator = torch.Generator().manual_seed(seed + index)
            order = torch.randint(len(inputs), (steps,), generator=generator).tolist()

            def validation_loss(target=target, inputs=inputs, references=references):
                losses = []
                with torch.no_grad():
                    for j in range(len(inputs)):
                        prediction = _layer_output(target, inputs[j : j + 1].to(device).float())
                        losses.append(float(reconstruction_loss(
                            references[j : j + 1].to(device), prediction, "layer_normalized",
                        )))
                return sum(losses) / len(losses)

            initial = validation_loss()
            initial_state = [p.detach().clone() for p in parameters]
            gradient_norm = 0.0
            for j in order:
                prediction = _layer_output(target, inputs[j : j + 1].to(device).float())
                loss = reconstruction_loss(references[j : j + 1].to(device), prediction, "layer_normalized")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite tail loss, layer {index}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                optimizer.step()
            candidate = validation_loss()
            accepted = candidate < initial
            if not accepted:
                with torch.no_grad():
                    for parameter, original in zip(parameters, initial_state, strict=True):
                        parameter.copy_(original)
            metric = {"layer": index, "initial_loss": initial, "candidate_loss": candidate,
                      "accepted": accepted, "gradient_norm": gradient_norm, "steps": steps}
            record = {"metrics": metric, **{
                key: {name: tensor.detach().cpu() for name, tensor in getattr(attention, f"tail_{key}").state_dict().items()}
                for key in ("k", "v")
            }}
            temporary = path.with_suffix(".tmp")
            torch.save(record, temporary)
            temporary.replace(path)
            metrics.append(metric)
            del target, optimizer, parameters, initial_state, prediction, loss, attention, validation_loss
        source.cpu().to(storage_dtype)
        calibration, inputs = calibration_next, references
        if device.type == "cuda":
            torch.cuda.empty_cache()
    (output / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def load_tail(model: torch.nn.Module, root: Path) -> None:
    for index, layer in enumerate(model.model.layers):
        attach_tail(layer.self_attn, torch.load(root / f"layer_{index}.pt", map_location="cpu", weights_only=True))
