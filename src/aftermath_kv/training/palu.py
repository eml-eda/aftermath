"""Decoder-output fine-tuning for native PALU grouped latent factors."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import torch

from aftermath_kv.runtime.memory import log_host_memory
from aftermath_kv.training.learned_qr import _build_layer_kwargs, _extract_hidden_states
from aftermath_kv.training.losses import append_jsonl, reconstruction_loss


def palu_trainable_parameters(layer) -> list[torch.nn.Parameter]:
    """Return only tensors used by PALU's latent-cache forward path."""
    attention = layer.self_attn
    parameters = [
        attention.k_proj.down.weight,
        attention.k_proj.up,
        attention.v_proj.down.weight,
        attention.o_proj.weight,
    ]
    if attention.k_proj.bias is not None:
        parameters.append(attention.k_proj.bias)
    if attention.o_proj.bias is not None:
        parameters.append(attention.o_proj.bias)
    return parameters


def _capture_first_layer_inputs(
    model,
    loader,
    *,
    num_samples: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    captured: torch.Tensor | None = None
    captured_count = 0
    metadata: dict[str, torch.Tensor | None] = {}

    class CaptureComplete(Exception):
        pass

    class Catcher(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, hidden_states, **kwargs):
            nonlocal captured, captured_count
            sample = hidden_states.squeeze(0).detach()
            if captured is None:
                captured = torch.empty((num_samples, *sample.shape), dtype=sample.dtype, device="cpu")
            captured[captured_count].copy_(sample)
            captured_count += 1
            if not metadata:
                for key in ("attention_mask", "position_ids"):
                    value = kwargs.get(key)
                    metadata[key] = value.detach().cpu() if value is not None else None
            raise CaptureComplete

    layers = model.model.layers
    layers[0] = Catcher(layers[0].to(device))
    model.model.embed_tokens = model.model.embed_tokens.to(device)
    previous_use_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        with torch.no_grad():
            for batch in loader:
                if captured_count >= num_samples:
                    break
                try:
                    model(batch[0].to(device))
                except CaptureComplete:
                    pass
    finally:
        layers[0] = layers[0].module.cpu()
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.config.use_cache = previous_use_cache
    if captured_count != num_samples or captured is None:
        raise RuntimeError(f"Captured {captured_count} calibration inputs; expected {num_samples}")
    return captured, metadata.get("attention_mask"), metadata.get("position_ids")


def _target_forward(target, batch, attention_mask, position_ids):
    layer_position_ids = position_ids.to(batch.device) if position_ids is not None else None
    kwargs = {
        "attention_mask": attention_mask.to(batch.device) if attention_mask is not None else None,
        "position_ids": layer_position_ids,
    }
    if target.self_attn.config.model_type == "phi3":
        if layer_position_ids is None:
            layer_position_ids = torch.arange(batch.shape[1], device=batch.device).unsqueeze(0)
        kwargs["position_embeddings"] = target.self_attn.rotary_emb(batch, layer_position_ids)
    return _extract_hidden_states(target(batch, **kwargs))


def _mean_layer_loss(
    target,
    inputs,
    references,
    attention_mask,
    position_ids,
    *,
    device,
    batch_size,
) -> float:
    losses = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size].to(device=device, dtype=torch.float32)
            reference = references[start : start + batch_size].to(device=device)
            prediction = _target_forward(target, batch, attention_mask, position_ids)
            losses.append(reconstruction_loss(reference, prediction, "layer_normalized").item())
    return sum(losses) / len(losses)


def refine_layer(
    target, inputs, references, attention_mask, position_ids, *, device,
    layer_index: int, seed: int, steps: int, learning_rate: float,
    batch_size: int, weight_decay: float, gradient_clip: float,
    loss_kind: str = "layer_normalized", output_lr_scale: float = 1.0,
    train_value_factors: bool = False, anchor_strength: float = 0.0,
    train_scope: str = "all",
    training_target: str = "decoder",
    attention_references: torch.Tensor | None = None,
    candidate_callback=None,
    batch_order: list[int] | None = None,
) -> dict[str, Any]:
    """Optimize one FP32 decoder layer, retaining the existing rollback metric."""
    if loss_kind not in {"layer_normalized", "relative", "per_token"}:
        raise ValueError(f"Unsupported PALU refinement loss {loss_kind!r}")
    if training_target not in {"decoder", "attention"}:
        raise ValueError("Training target must be decoder or attention")
    if training_target == "attention" and attention_references is None:
        raise ValueError("Attention refinement requires independent teacher attention references")
    if min(steps, batch_size, learning_rate, gradient_clip, output_lr_scale) <= 0:
        raise ValueError("PALU optimizer steps, batch size, rates and clipping must be positive")
    device = torch.device(device)
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    target.requires_grad_(False)
    if train_value_factors:
        if getattr(target.self_attn, "unfolded_value_output", None) is None:
            raise ValueError("Training V-up requires an unfolded value-output path")
        parameters = [target.self_attn.k_proj.down.weight, target.self_attn.k_proj.up,
                      target.self_attn.v_proj.down.weight, target.self_attn.v_proj.up]
    else:
        parameters = palu_trainable_parameters(target)
    if train_scope not in {"all", "key", "encoders"}:
        raise ValueError(f"Unsupported trainable scope {train_scope!r}")
    if train_value_factors and train_scope != "all":
        raise ValueError("Constrained-value and restricted-scope ablations must be separate")
    if train_scope == "key":
        parameters = [target.self_attn.k_proj.down.weight, target.self_attn.k_proj.up]
    elif train_scope == "encoders":
        parameters = [target.self_attn.k_proj.down.weight, target.self_attn.v_proj.down.weight]
    if anchor_strength < 0:
        raise ValueError("Anchor regularization must be nonnegative")
    for parameter in parameters:
        parameter.requires_grad_(True)
    output_ids = ({id(target.self_attn.v_proj.up)} if train_value_factors else
                  {id(parameter) for parameter in target.self_attn.o_proj.parameters()})
    groups = [
        {"params": [p for p in parameters if id(p) not in output_ids], "lr": learning_rate},
        {"params": [p for p in parameters if id(p) in output_ids],
         "lr": learning_rate * output_lr_scale},
    ]
    def mean_loss():
        return _mean_layer_loss(target, inputs, references, attention_mask, position_ids,
                                device=device, batch_size=batch_size)
    initial_loss = mean_loss()
    initial_state = [parameter.detach().clone() for parameter in parameters]
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    generator = torch.Generator().manual_seed(seed + layer_index)
    # A fixed shuffled sequence stream works for any batch size, without
    # dropping the tail or repeating only the first permutation every epoch.
    order = []
    while len(order) < steps * batch_size:
        order.extend(torch.randperm(len(inputs), generator=generator).tolist())
    if batch_order is not None:
        if len(batch_order) != steps * batch_size or any(not 0 <= i < len(inputs) for i in batch_order):
            raise ValueError("Explicit minibatch order has invalid length or sample indices")
        order = list(batch_order)
    gradient_norm = 0.0
    step_metrics = []
    for step in range(steps):
        indices = order[step * batch_size : (step + 1) * batch_size]
        batch = inputs[indices].to(device=device, dtype=torch.float32)
        reference = references[indices].to(device=device, dtype=torch.float32)
        if training_target == "attention":
            # Keep the projected self_attn tensor attached to autograd; never
            # propagate it as the next decoder layer's input.
            captured = []
            handle = target.self_attn.register_forward_hook(
                lambda _module, _args, output, captured=captured: captured.append(
                    output[0] if isinstance(output, tuple) else output))
            try:
                _target_forward(target, batch, attention_mask, position_ids)
            finally:
                handle.remove()
            if len(captured) != 1:
                raise RuntimeError("Expected exactly one attention-output tap")
            prediction = captured[0]
            reference = attention_references[indices].to(device=device, dtype=torch.float32)
        else:
            prediction = _target_forward(target, batch, attention_mask, position_ids)
        loss = reconstruction_loss(reference, prediction, loss_kind)
        if anchor_strength:
            numerator = sum((p - value).square().sum()
                            for p, value in zip(parameters, initial_state, strict=True))
            denominator = sum(value.square().sum() for value in initial_state).clamp_min(1e-8)
            loss = loss + anchor_strength * numerator / denominator
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite PALU fine-tuning loss at layer {layer_index}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(
            parameters, gradient_clip, error_if_nonfinite=True,
        ))
        optimizer.step()
        scheduler.step()
        step_metrics.append({"step": step + 1, "indices": indices,
                             "loss": float(loss.detach()), "gradient_norm": gradient_norm})
    candidate_loss = mean_loss()
    if not torch.isfinite(torch.tensor([initial_loss, candidate_loss])).all():
        raise RuntimeError("Non-finite PALU acceptance loss")
    delta = sum((p.detach() - value).square().sum().item()
                for p, value in zip(parameters, initial_state, strict=True)) ** 0.5
    accepted = candidate_loss < initial_loss
    if candidate_callback is not None:
        candidate_callback(target)
    if not accepted:
        with torch.no_grad():
            for parameter, value in zip(parameters, initial_state, strict=True):
                parameter.copy_(value)
    optimizer.zero_grad(set_to_none=True)
    return {
        "event": "palu_decoder_finetune", "layer": layer_index,
        "initial_loss": initial_loss, "candidate_loss": candidate_loss,
        "final_loss": candidate_loss if accepted else initial_loss,
        "relative_candidate_improvement": (initial_loss - candidate_loss) / max(initial_loss, 1e-12),
        "parameter_delta_norm": delta, "accepted": accepted, "steps": steps,
        "learning_rate": learning_rate, "output_lr_scale": output_lr_scale,
        "loss_kind": loss_kind, "acceptance_loss": "layer_normalized",
        "train_value_factors": train_value_factors, "anchor_strength": anchor_strength,
        "train_scope": train_scope,
        "training_target": training_target, "step_metrics": step_metrics,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "optimizer_peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
        "gradient_norm": gradient_norm, "elapsed_seconds": time.monotonic() - started,
    }


def finetune_decoder_outputs(
    original,
    compressed,
    loader,
    *,
    state_dir: str | Path,
    target_ratio: float,
    num_samples: int,
    seed: int,
    device: torch.device,
    steps: int = 50,
    learning_rate: float = 3e-4,
    batch_size: int = 1,
    weight_decay: float = 0.0,
    gradient_clip: float = 1.0,
    start_layer: int = 0,
    end_layer: int | None = None,
    loss_kind: str = "layer_normalized",
    output_lr_scale: float = 1.0,
) -> dict[str, Any]:
    """Fine-tune native PALU factors on teacher decoder-layer reconstruction."""
    if steps <= 0 or batch_size <= 0:
        raise ValueError("PALU fine-tuning steps and batch size must be positive")
    torch.manual_seed(seed)
    random.seed(seed)
    original.eval()
    compressed.eval()
    inputs, attention_mask, position_ids = _capture_first_layer_inputs(
        original, loader, num_samples=num_samples, device=device
    )
    log_host_memory("palu_inputs_captured")
    family = {"qwen3": "qwen", "phi3": "phi3"}.get(original.config.model_type, "llama")
    metrics_path = Path(state_dir) / f"finetune_{target_ratio}.jsonl"
    accepted_layers = 0
    initial_losses = []
    final_losses = []

    stop_layer = len(original.model.layers) if end_layer is None else end_layer
    if not 0 <= start_layer < stop_layer <= len(original.model.layers):
        raise ValueError(
            f"Invalid PALU fine-tuning layer range [{start_layer}, {stop_layer}) for "
            f"{len(original.model.layers)} layers"
        )

    for layer_index, (source, target) in enumerate(
        zip(original.model.layers, compressed.model.layers, strict=True)
    ):
        log_host_memory("palu_refinement_layer_start", layer=layer_index)
        started = time.monotonic()
        source_storage_dtype = next(source.parameters()).dtype
        target_storage_dtype = next(target.parameters()).dtype
        source = source.to(device=device, dtype=torch.float32).eval()
        target = target.to(device=device, dtype=torch.float32).eval()
        for parameter in target.parameters():
            parameter.requires_grad_(False)
        parameters = palu_trainable_parameters(target)
        for parameter in parameters:
            parameter.requires_grad_(True)

        references = torch.empty(inputs.shape, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            for sample_index, sample in enumerate(inputs):
                batch = sample.unsqueeze(0).to(device=device, dtype=torch.float32)
                kwargs = _build_layer_kwargs(
                    source,
                    batch,
                    attention_mask,
                    position_ids,
                    layer_index,
                    family,
                    original.config,
                )
                references[sample_index].copy_(
                    _extract_hidden_states(source(batch, **kwargs)).squeeze(0)
                )
        log_host_memory("palu_teacher_outputs_ready", layer=layer_index)
        if not start_layer <= layer_index < stop_layer:
            inputs = references
            original.model.layers[layer_index] = source.to(dtype=source_storage_dtype).cpu()
            compressed.model.layers[layer_index] = target.to(dtype=target_storage_dtype).cpu()
            del sample, batch, kwargs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        initial_loss = _mean_layer_loss(
            target,
            inputs,
            references,
            attention_mask,
            position_ids,
            device=device,
            batch_size=batch_size,
        )
        initial_state = [parameter.detach().clone() for parameter in parameters]
        output_ids = {id(parameter) for parameter in target.self_attn.o_proj.parameters()}
        optimizer = torch.optim.AdamW([
            {"params": [p for p in parameters if id(p) not in output_ids], "lr": learning_rate},
            {"params": [p for p in parameters if id(p) in output_ids],
             "lr": learning_rate * output_lr_scale},
        ], weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
        generator = torch.Generator().manual_seed(seed + layer_index)
        order = torch.randperm(len(inputs), generator=generator).tolist()
        gradient_norm = 0.0
        for step in range(steps):
            start = (step * batch_size) % len(order)
            indices = order[start : start + batch_size]
            if len(indices) < batch_size:
                order = torch.randperm(len(inputs), generator=generator).tolist()
                indices += order[: batch_size - len(indices)]
            batch = inputs[indices].to(device=device, dtype=torch.float32)
            reference = references[indices].to(device=device)
            prediction = _target_forward(target, batch, attention_mask, position_ids)
            loss = reconstruction_loss(reference, prediction, loss_kind)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite PALU fine-tuning loss at layer {layer_index}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, gradient_clip))
            optimizer.step()
            scheduler.step()

        candidate_loss = _mean_layer_loss(
            target,
            inputs,
            references,
            attention_mask,
            position_ids,
            device=device,
            batch_size=batch_size,
        )
        parameter_delta_norm = sum(
            (parameter.detach() - value).float().square().sum().item()
            for parameter, value in zip(parameters, initial_state, strict=True)
        ) ** 0.5
        accepted = candidate_loss < initial_loss
        final_loss = candidate_loss
        if not accepted:
            with torch.no_grad():
                for parameter, value in zip(parameters, initial_state, strict=True):
                    parameter.copy_(value)
            final_loss = initial_loss
        else:
            accepted_layers += 1
        initial_losses.append(initial_loss)
        final_losses.append(final_loss)
        append_jsonl(
            metrics_path,
            {
                "event": "palu_decoder_finetune",
                "layer": layer_index,
                "initial_loss": initial_loss,
                "candidate_loss": candidate_loss,
                "final_loss": final_loss,
                "relative_candidate_improvement": (initial_loss - candidate_loss)
                / max(initial_loss, 1e-12),
                "parameter_delta_norm": parameter_delta_norm,
                "accepted": accepted,
                "steps": steps,
                "learning_rate": learning_rate,
                "gradient_norm": gradient_norm,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        inputs = references
        original.model.layers[layer_index] = source.to(dtype=source_storage_dtype).cpu()
        compressed.model.layers[layer_index] = target.to(dtype=target_storage_dtype).cpu()
        optimizer.zero_grad(set_to_none=True)
        del sample, batch, reference, prediction, loss, kwargs, optimizer, scheduler, initial_state
        log_host_memory("palu_refinement_layer_done", layer=layer_index)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "objective": f"{loss_kind}_decoder_output",
        "output_lr_scale": output_lr_scale,
        "steps_per_layer": steps,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "accepted_layers": accepted_layers,
        "num_layers": len(initial_losses),
        "start_layer": start_layer,
        "end_layer": stop_layer,
        "mean_initial_loss": sum(initial_losses) / len(initial_losses),
        "mean_final_loss": sum(final_losses) / len(final_losses),
    }
