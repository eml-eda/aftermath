"""Memory-bounded Phi Fisher calibration and PALU checkpoint construction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.models.modeling_phi3_compressed import (
    Phi3Float32RotaryEmbedding,
    attention_states,
)
from aftermath_kv.research.phi_hparam_screen import _attention, _forward
from aftermath_kv.training.losses import append_jsonl
from aftermath_kv.training.palu import _capture_first_layer_inputs, refine_layer


def streaming_sample(model, tokens, covariances, fisher_squares, device, rotary) -> float:
    """Recompute each layer in reverse to recover actual CE K/V weight gradients.

    All frozen weights live on CPU between calls. Only a single decoder layer
    resides on CUDA. Intermediate activations and Fisher sums remain on CPU.
    """
    hidden_inputs = []
    with torch.no_grad():
        hidden = model.model.embed_tokens(tokens.cpu())
        for index, layer in enumerate(model.model.layers):
            hidden_inputs.append(hidden.detach().cpu())
            layer.to(device)
            batch = hidden.to(device)
            normalized = layer.input_layernorm(batch).reshape(-1, model.config.hidden_size).float()
            covariances[index].add_((normalized.T @ normalized).cpu())
            hidden = _forward(layer, batch, rotary).detach().cpu()
            layer.cpu()
            del batch, normalized
    model.model.norm.to(device)
    model.lm_head.to(device)
    leaf = hidden.to(device).detach().requires_grad_(True)
    logits = model.lm_head(model.model.norm(leaf))[:, :-1].float()
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].to(device).reshape(-1),
    )
    loss.backward()
    gradient = leaf.grad.detach().cpu()
    loss_value = float(loss.detach())
    model.model.norm.cpu()
    model.lm_head.cpu()
    del leaf, logits, loss, hidden
    for index in reversed(range(len(model.model.layers))):
        layer = model.model.layers[index].to(device)
        layer.self_attn.qkv_proj.weight.requires_grad_(True)
        batch = hidden_inputs[index].to(device).detach().requires_grad_(True)
        output = _forward(layer, batch, rotary)
        output.backward(gradient.to(device))
        gradient = batch.grad.detach().cpu()
        q_size = model.config.num_attention_heads * (model.config.hidden_size // model.config.num_attention_heads)
        kv_size = model.config.num_key_value_heads * (model.config.hidden_size // model.config.num_attention_heads)
        weight_gradient = layer.self_attn.qkv_proj.weight.grad
        fisher_squares[index]["k"].add_(weight_gradient[q_size : q_size + kv_size].float().square().cpu())
        fisher_squares[index]["v"].add_(weight_gradient[q_size + kv_size :].float().square().cpu())
        layer.zero_grad(set_to_none=True)
        layer.requires_grad_(False).cpu()
        del batch, output, weight_gradient
    return loss_value


def _load(args):
    torch.set_num_threads(8)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir, attn_implementation="sdpa",
    )
    if config.model_type != "phi3" or config.sliding_window is not None:
        raise ValueError("Streaming PALU supports full-causal Phi3/Phi4 only")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir, config=config,
        dtype=torch.bfloat16, device_map="cpu",
    ).eval().requires_grad_(False)
    model.config.use_cache = False
    return model, config, device, Phi3Float32RotaryEmbedding(config=config).to(device)


def fit(args) -> None:
    from aftermath_kv.commands.palu_pipeline import _load_calibration

    model, config, device, rotary = _load(args)
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    identity = {key: getattr(args, key) for key in (
        "model", "revision", "calib_dataset", "nsamples", "seqlen", "seed",
    )}
    progress = state / "fit_progress.pt"
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Partial Fisher calibration belongs to a different experiment")
        covariances, squares, completed = saved["covariances"], saved["squares"], saved["completed"]
    else:
        covariances = [torch.zeros(config.hidden_size, config.hidden_size) for _ in model.model.layers]
        kv_width = config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        squares = [{kind: torch.zeros(kv_width, config.hidden_size) for kind in ("k", "v")}
                   for _ in model.model.layers]
        completed = 0
    for index, batch in enumerate(_load_calibration(args)):
        if index >= args.nsamples:
            break
        if index < completed:
            continue
        loss = streaming_sample(model, batch[0], covariances, squares, device, rotary)
        completed = index + 1
        print(f"Fisher calibration {completed}/{args.nsamples}; CE={loss:.6f}", flush=True)
        if completed % 32 == 0:
            temporary = progress.with_suffix(".tmp")
            torch.save({"identity": identity, "covariances": covariances,
                        "squares": squares, "completed": completed}, temporary)
            temporary.replace(progress)
    if completed != args.nsamples:
        raise RuntimeError(f"Only calibrated {completed}/{args.nsamples} samples")
    covariance_dir = state / "covariance"
    covariance_dir.mkdir(exist_ok=True)
    for index, covariance in enumerate(covariances):
        torch.save(covariance / (completed * args.seqlen), covariance_dir / f"layer_{index}.pt")
    fisher = [{kind: float((layer[kind] / completed).sqrt().mean()) for kind in ("k", "v")}
              for layer in squares]
    (state / "fisher.json").write_text(json.dumps({
        "schema_version": 1, **identity, "num_samples": completed, "sequence_length": args.seqlen,
        "calibration_mode": "layerwise_exact_ce_gradient", "layers": fisher,
    }, indent=2) + "\n")
    progress.unlink(missing_ok=True)


def build(args) -> None:
    from aftermath_kv.commands.palu_pipeline import _load_update

    model, config, device, rotary = _load(args)
    payload = load_palu_config(args.palu_config)
    if len(payload["layers"]) != config.num_hidden_layers:
        raise ValueError("PALU rank manifest does not match the Phi layer count")
    state = Path(args.state_dir)
    inputs, mask, positions = _capture_first_layer_inputs(
        model, _load_update(args), num_samples=args.update_nsamples or args.nsamples, device=device,
    )
    metrics = []
    for index in range(config.num_hidden_layers):
        source = model.model.layers[index]
        references = torch.empty(inputs.shape, dtype=torch.float32)
        source.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for sample_index, sample in enumerate(inputs):
                references[sample_index].copy_(_forward(source, sample[None].to(device).float(), rotary)[0])
        source.to(device="cpu", dtype=torch.bfloat16)
        covariance = torch.load(state / "covariance" / f"layer_{index}.pt", weights_only=True)
        target = copy.deepcopy(source)
        target.self_attn = _attention(source, config, index, payload["layers"][index], covariance, device)
        target.to(device=device, dtype=torch.float32).eval()
        if args.decoder_finetune and args.finetune_start_layer <= index < args.finetune_end_layer:
            row = refine_layer(
                target, inputs, references, mask, positions, device=device,
                layer_index=index, seed=args.seed, steps=args.finetune_steps,
                learning_rate=args.finetune_learning_rate, batch_size=args.finetune_batch_size,
                weight_decay=args.finetune_weight_decay, gradient_clip=args.gradient_clip,
                loss_kind=args.finetune_loss, output_lr_scale=args.finetune_output_lr_scale,
            )
            metrics.append(row)
            append_jsonl(state / f"finetune_{payload['requested_ratio']}.jsonl", row)
            print(f"Refined layer {index}: {row['initial_loss']:.6g} -> "
                  f"{row['final_loss']:.6g}; accepted={row['accepted']}", flush=True)
        inputs = references
        model.model.layers[index] = target.to(device="cpu", dtype=torch.bfloat16).requires_grad_(False)
        del source, covariance, target
        torch.cuda.empty_cache() if device.type == "cuda" else None
    if (args.decoder_finetune and not any(row["accepted"] for row in metrics)
            and not args.allow_no_finetune_improvement):
        raise RuntimeError("No Phi layers accepted refinement; inspect diagnostics")
    payload["decoder_finetune"] = {
        "objective": f"{args.finetune_loss}_decoder_output", "steps_per_layer": args.finetune_steps,
        "learning_rate": args.finetune_learning_rate, "batch_size": args.finetune_batch_size,
        "output_lr_scale": args.finetune_output_lr_scale, "gradient_clip": args.gradient_clip,
        "weight_decay": args.finetune_weight_decay, "accepted_layers": sum(row["accepted"] for row in metrics),
        "num_layers": len(metrics), "mean_initial_loss": sum(row["initial_loss"] for row in metrics) / max(len(metrics), 1),
        "mean_final_loss": sum(row["final_loss"] for row in metrics) / max(len(metrics), 1),
    }
    payload["build_mode"] = "layerwise_phi_sdpa"
    output = Path(args.save_dir)
    output.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output)
    torch.save(attention_states(model), output / "phi3_attention_state.pt")
    AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir,
                                  revision=args.revision).save_pretrained(output)
    (output / "palu_config.json").write_text(json.dumps(payload, indent=2) + "\n")
