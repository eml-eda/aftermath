"""Memory-bounded two-layer Phi reconstruction and paired tail-logit KL pilot."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from aftermath_kv.artifacts import sha256_file, write_artifact_manifest
from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.models.modeling_phi3_compressed import Phi3PaluAttention, attention_states
from aftermath_kv.research.common import _save
from aftermath_kv.research.phi_hparam_screen import _forward
from aftermath_kv.research.phi_preservation import MODEL, REVISION
from aftermath_kv.research.phi_streaming import _load
from aftermath_kv.training.losses import append_jsonl, reconstruction_loss
from aftermath_kv.training.palu import _capture_first_layer_inputs, palu_trainable_parameters


def block_forward(layers, hidden, rotary, *, recompute=False):
    for layer in layers:
        if recompute:
            hidden = checkpoint(lambda value, layer=layer: _forward(layer, value, rotary), hidden,
                                use_reentrant=False)
        else:
            hidden = _forward(layer, hidden, rotary)
    return hidden


def logit_kl(prediction, reference, norm, head, *, chunk_size=128):
    """Exact full-vocabulary teacher KL through frozen norm/head, chunked in tokens."""
    prediction, reference = prediction.flatten(0, 1), reference.flatten(0, 1)
    result = prediction.new_zeros(())
    for start in range(0, len(prediction), chunk_size):
        student, teacher = prediction[start:start+chunk_size], reference[start:start+chunk_size]
        def term(student, teacher):
            with torch.no_grad():
                teacher_log = head(norm(teacher)).float().log_softmax(-1)
            student_log = head(norm(student)).float().log_softmax(-1)
            return torch.nn.functional.kl_div(student_log, teacher_log, log_target=True, reduction="batchmean")
        loss = checkpoint(term, student, teacher, use_reentrant=False) if torch.is_grad_enabled() else term(student, teacher)
        result = result + loss * len(student) / len(prediction)
    return result


def refine_block(layers, inputs, references, rotary, *, device, seed, steps=64,
                 effective_batch=4, kl_weight=0.0, norm=None, head=None):
    device = torch.device(device)
    if kl_weight < 0 or (kl_weight and (norm is None or head is None)):
        raise ValueError("Nonnegative KL weight and frozen output modules are required")
    start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    layers.requires_grad_(False)
    parameters = [parameter for layer in layers for parameter in palu_trainable_parameters(layer)]
    for parameter in parameters:
        parameter.requires_grad_(True)
    initial = [parameter.detach().clone() for parameter in parameters]
    def mean_loss():
        with torch.no_grad():
            losses = [float(reconstruction_loss(reference[None].to(device).float(),
                       block_forward(layers, hidden[None].to(device).float(), rotary), "layer_normalized"))
                      for hidden, reference in zip(inputs, references, strict=True)]
        return sum(losses) / len(losses)
    initial_loss = mean_loss()
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    generator = torch.Generator().manual_seed(seed)
    order = []
    while len(order) < steps * effective_batch:
        order.extend(torch.randperm(len(inputs), generator=generator).tolist())
    gradient_norm = 0.0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for index in order[step*effective_batch:(step+1)*effective_batch]:
            reference = references[index:index+1].to(device).float()
            output = block_forward(layers, inputs[index:index+1].to(device).float(), rotary, recompute=True)
            loss = reconstruction_loss(reference, output, "layer_normalized")
            if kl_weight:
                loss = loss + kl_weight * logit_kl(output, reference, norm, head)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite block refinement loss")
            (loss / effective_batch).backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
        optimizer.step()
        scheduler.step()
    candidate_loss = mean_loss()
    if not torch.isfinite(torch.tensor([initial_loss, candidate_loss])).all():
        raise FloatingPointError("Non-finite block acceptance metric")
    accepted = candidate_loss < initial_loss
    delta = sum(float((p.detach() - old).square().sum()) for p, old in zip(parameters, initial, strict=True)) ** 0.5
    if not accepted:
        with torch.no_grad():
            for parameter, old in zip(parameters, initial, strict=True):
                parameter.copy_(old)
    optimizer.zero_grad(set_to_none=True)
    return {"initial_loss": initial_loss, "candidate_loss": candidate_loss,
            "accepted": accepted, "steps": steps, "effective_batch": effective_batch,
            "microbatch": 1, "kl_weight": kl_weight, "gradient_norm": gradient_norm,
            "parameter_delta_norm": delta, "acceptance_loss": "layer_normalized_decoder_output",
            "trainable_parameters": sum(parameter.numel() for parameter in parameters),
            "optimizer_peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
            "elapsed_seconds": time.monotonic() - start}


def build(args):
    model, config, device, rotary = _load(args)
    payload = load_palu_config(args.rank_config)
    base_config = load_palu_config(args.base_artifact)
    if base_config["layers"] != payload["layers"]:
        raise ValueError("Base factors must have the same ranks as the block experiment")
    base = torch.load(args.base_artifact / "phi3_attention_state.pt", map_location="cpu", weights_only=True, mmap=True)
    prefix = None
    if args.prefix_artifact:
        prefix_config = load_palu_config(args.prefix_artifact)
        if (prefix_config["layers"] != payload["layers"]
                or prefix_config["decoder_finetune"]["variant"] != "block2" or args.kl_weight <= 0):
            raise ValueError("Reused block prefix has incompatible ranks")
        prefix = torch.load(args.prefix_artifact / "phi3_attention_state.pt", map_location="cpu", weights_only=True, mmap=True)
    tokens = torch.load(args.update_tokens, map_location="cpu", weights_only=True)
    if tokens.ndim != 2 or tokens.dtype != torch.long:
        raise ValueError("Expected packed update token matrix")
    inputs, _, _ = _capture_first_layer_inputs(model, [(row[None], None) for row in tokens],
                                               num_samples=len(tokens), device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for first in range(0, config.num_hidden_layers, 2):
        sources = [model.model.layers[first+offset] for offset in range(2)]
        references = torch.empty(inputs.shape, dtype=torch.float32)
        for source in sources:
            source.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for j, hidden in enumerate(inputs):
                references[j].copy_(block_forward(sources, hidden[None].to(device).float(), rotary)[0])
        for source in sources:
            source.to(device="cpu", dtype=torch.bfloat16)
        targets = torch.nn.ModuleList([copy.deepcopy(source) for source in sources])
        reused = prefix is not None and first < config.num_hidden_layers - 2
        for offset, target in enumerate(targets):
            index = first + offset
            target.self_attn = Phi3PaluAttention(config, index, payload["layers"][index]).to(torch.bfloat16)
            target.self_attn.load_state_dict((prefix if reused else base)[index])
        if not reused:
            initial = [{key: value.detach().clone() for key, value in target.self_attn.state_dict().items()}
                       for target in targets]
            targets.to(device=device, dtype=torch.float32).eval()
            last = first == config.num_hidden_layers - 2
            if args.kl_weight and last:
                model.model.norm.to(device=device, dtype=torch.float32).requires_grad_(False)
                model.lm_head.to(device=device, dtype=torch.float32).requires_grad_(False)
            row = refine_block(targets, inputs, references, rotary, device=device, seed=args.seed+first,
                               steps=2 if args.smoke else 64, kl_weight=args.kl_weight if last else 0,
                               norm=model.model.norm, head=model.lm_head)
            if not row["accepted"]:
                for offset, target in enumerate(targets):
                    index = first + offset
                    target.self_attn = Phi3PaluAttention(config, index, payload["layers"][index]).to(torch.bfloat16)
                    target.self_attn.load_state_dict(initial[offset])
            row["first_layer"], row["last_layer"] = first, first+1
            append_jsonl(args.output_dir / "refinement.jsonl", row)
            rows.append(row)
            print(f"Block {first}-{first+1}: {row['initial_loss']:.6g} -> {row['candidate_loss']:.6g}; accepted={row['accepted']}", flush=True)
            del initial
        else:
            print(f"Reused decoder-only block {first}-{first+1} for paired tail-KL control", flush=True)
        for offset, target in enumerate(targets):
            model.model.layers[first+offset] = target.to(device="cpu", dtype=torch.bfloat16).requires_grad_(False)
        inputs = references
        del sources, targets, target, hidden
        if device.type == "cuda":
            torch.cuda.empty_cache()
    model.model.norm.to(device="cpu", dtype=torch.bfloat16)
    model.lm_head.to(device="cpu", dtype=torch.bfloat16)
    payload["decoder_finetune"] = {"variant": "block2_tail_kl" if args.kl_weight else "block2",
          "block_size": 2, "steps": 2 if args.smoke else 64, "kl_weight": args.kl_weight,
          "kl_scope": "last_two_decoder_layers_only", "acceptance": "decoder_LN_MSE",
          "reused_prefix_blocks": (config.num_hidden_layers - 2) // 2 if prefix is not None else 0,
          "update_samples": len(tokens), "update_length": int(tokens.shape[1]),
          "update_tokens_sha256": sha256_file(args.update_tokens),
          "prefix_artifact": str(args.prefix_artifact), "accepted_blocks": sum(row["accepted"] for row in rows)}
    config.save_pretrained(args.output_dir)
    torch.save(attention_states(model), args.output_dir / "phi3_attention_state.pt")
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir).save_pretrained(args.output_dir)
    _save(args.output_dir / "palu_config.json", payload)
    write_artifact_manifest(args.output_dir, artifact_type="compressed_model", method_id="palu",
                            model_id=MODEL, model_revision=REVISION, method_config=payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rank-config", type=Path, required=True)
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--prefix-artifact", type=Path)
    parser.add_argument("--update-tokens", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kl-weight", type=float, default=0)
    parser.add_argument("--smoke", action="store_true")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
