"""Exact first-order, all-layer Phi factor distillation with CPU/disk offload.

No truncated gradient: recompute every decoder layer in reverse and propagate
its input gradient to the preceding layer. Optimizer updates happen only after
all microbatches and the entire reverse pass have finished.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from aftermath_kv.artifacts import sha256_file, write_artifact_manifest
from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.models.modeling_phi3_compressed import Phi3PaluAttention, attention_states
from aftermath_kv.research.common import _save
from aftermath_kv.research.phi_hparam_screen import _forward
from aftermath_kv.research.phi_preservation import MODEL, REVISION
from aftermath_kv.research.phi_streaming import _load
from aftermath_kv.training.losses import append_jsonl, reconstruction_loss
from aftermath_kv.training.palu import palu_trainable_parameters


def amp(device):
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.device(device).type == "cuda" else contextlib.nullcontext())


def layer_parameters(layer: torch.nn.Module) -> list[torch.nn.Parameter]:
    layer.requires_grad_(False)
    parameters = palu_trainable_parameters(layer)
    for parameter in parameters:
        parameter.data = parameter.data.float()
        parameter.requires_grad_(True)
    return parameters


@torch.no_grad()
def streamed_forward(layers, hidden, forward, device):
    """Keep only layer inputs on CPU; one layer at a time on the accelerator."""
    inputs = []
    for layer in layers:
        inputs.append(hidden.detach().cpu())
        layer.to(device)
        with amp(device):
            hidden = forward(layer, hidden.to(device)).detach().cpu()
        layer.cpu()
    return hidden, inputs


def streamed_reverse(layers, inputs, gradient, forward, device):
    """Exact chain rule, accumulating CPU parameter gradients over microbatches."""
    for layer, hidden in zip(reversed(layers), reversed(inputs), strict=True):
        layer.to(device)
        leaf = hidden.to(device).detach().requires_grad_(True)
        with amp(device):
            output = forward(layer, leaf)
        output.backward(gradient.to(device))
        gradient = leaf.grad.detach().cpu()
        layer.cpu()
        del output, leaf
    return gradient


def final_kl_gradient(hidden, teacher, norm, head, *, device, scale=1., chunk=64, start=0):
    """Exact full-vocabulary KL, token-chunked, through frozen final norm/head."""
    norm.to(device).requires_grad_(False)
    head.to(device).requires_grad_(False)
    leaf = hidden.to(device).detach().requires_grad_(True)
    count = hidden.shape[1] - 1 - start
    if count <= 0:
        raise ValueError("No prediction positions in distillation record")
    total = 0.
    for offset in range(start, hidden.shape[1] - 1, chunk):
        stop = min(offset + chunk, hidden.shape[1] - 1)
        with torch.no_grad(), amp(device):
            reference = head(norm(teacher[:, offset:stop].to(device))).float().log_softmax(-1)
        with amp(device):
            prediction = head(norm(leaf[:, offset:stop])).float().log_softmax(-1)
        loss = torch.nn.functional.kl_div(prediction, reference, log_target=True,
                                           reduction="sum") / count
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite full-vocabulary KL")
        total += float(loss.detach())
        (loss * scale).backward()
    gradient = leaf.grad.detach().cpu()
    norm.cpu()
    head.cpu()
    return total, gradient


def training_order(records: list[dict], steps: int, batch: int, seed: int) -> list[list[int]]:
    """Three train-text records and one authored instruction per effective batch."""
    if batch != 4:
        raise ValueError("The matched pilot fixes effective batch size to four")
    pools = [[i for i, row in enumerate(records) if row["kind"] == kind]
             for kind in ("text", "instruction")]
    if any(not pool for pool in pools):
        raise ValueError("Both training domains are required")
    generator = torch.Generator().manual_seed(seed)
    orders = []
    for _ in range(steps):
        orders.append([pools[0][int(torch.randint(len(pools[0]), (), generator=generator))]
                       for _ in range(3)] +
                      [pools[1][int(torch.randint(len(pools[1]), (), generator=generator))]])
    return orders


def instruction_pairs() -> list[tuple[str, str]]:
    """Independent authored training examples; no benchmark or dev-probe text."""
    rows = []
    for i in range(32):
        a, b = 37 + 3 * i, 14 + 2 * i
        rows.append((f"Compute {a} + {b}. Answer with the integer only.", str(a + b)))
        rows.append((f"Convert this list into ascending order: {a}, {b}, {a+b}.",
                     f"{b}, {a}, {a+b}"))
    facts = [
        ("Why does ice melt when heated?", "Heat supplies the energy needed to change solid water into liquid water."),
        ("What does a Python dictionary store?", "A dictionary maps keys to values."),
        ("Why are experimental controls useful?", "They help distinguish the effect being tested from other influences."),
        ("What is an adjective?", "An adjective describes or modifies a noun."),
        ("Return JSON with a boolean field named enabled set to true.", '{"enabled": true}'),
        ("What is the role of a battery in a circuit?", "It provides a potential difference that can drive electric current."),
        ("Explain what a function returns.", "A function returns a result to its caller."),
        ("Describe evaporation in one sentence.", "Evaporation is the transition of a liquid into gas at its surface."),
    ]
    rows.extend(facts)
    return rows


def prepare(args: argparse.Namespace) -> None:
    output = args.root / "data"
    output.mkdir(parents=True, exist_ok=True)
    model, _, device, rotary = _load(args)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir)
    tokens = torch.load(args.tokens, weights_only=True, map_location="cpu")
    records = [{"kind": "text", "tokens": row[None], "start": 0} for row in tokens]
    for prompt, answer in instruction_pairs():
        prefix = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                     add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        ids = tokenizer(prefix + answer + tokenizer.eos_token, add_special_tokens=False).input_ids
        if ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Instruction prefix retokenized; cannot apply an exact answer-only mask")
        records.append({"kind": "instruction", "tokens": torch.tensor([ids]),
                        "start": len(prompt_ids)-1})
    if args.smoke:
        records = [dict(records[0], tokens=records[0]["tokens"][:, :128]), records[-1]]
    torch.save(records, output / "records.pt")
    with torch.no_grad():
        hidden = [model.model.embed_tokens(row["tokens"]) for row in records]
        for index, layer in enumerate(model.model.layers):
            layer.to(device)
            for i in range(len(hidden)):
                with amp(device):
                    hidden[i] = _forward(layer, hidden[i].to(device), rotary).cpu()
            layer.cpu()
            print(f"Teacher targets layer {index+1}/{len(model.model.layers)}", flush=True)
        # Raw final decoder states: final norm and head are applied during KL.
        torch.save(hidden, output / "teacher_hidden.pt")
    _save(output / "manifest.json", {"model": MODEL, "revision": REVISION,
          "tokens_sha256": sha256_file(args.tokens), "records_sha256": sha256_file(output / "records.pt"),
          "teacher_sha256": sha256_file(output / "teacher_hidden.pt"), "smoke": args.smoke,
          "training_instructions": instruction_pairs(), "text_source": "WikiText and C4 train only",
          "instruction_targets": "authored continuations, teacher soft distributions; not teacher-generated answers"})


def install(model: torch.nn.Module, payload: dict, states: list[dict]) -> None:
    for index, layer in enumerate(model.model.layers):
        layer.self_attn = Phi3PaluAttention(model.config, index, payload["layers"][index]).to(torch.bfloat16)
        layer.self_attn.load_state_dict(states[index])
        layer_parameters(layer)
        layer.eval()


def export(model, payload, output, cache_dir, metadata):
    output.mkdir(parents=True, exist_ok=True)
    state = [{key: value.to(torch.bfloat16) for key, value in layer.items()}
             for layer in attention_states(model)]
    temporary = output / "phi3_attention_state.tmp"
    torch.save(state, temporary)
    temporary.replace(output / "phi3_attention_state.pt")
    model.config.save_pretrained(output)
    AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir).save_pretrained(output)
    payload = {**payload, "decoder_finetune": metadata}
    _save(output / "palu_config.json", payload)
    write_artifact_manifest(output, artifact_type="compressed_model", method_id="palu",
                            model_id=MODEL, model_revision=REVISION, method_config=payload)


def disk_adam_step(layers, directory, step, lr, *, max_norm=1.):
    """FP32 AdamW, global clipping; only one layer's moments occupy RAM.

    Commit all parameters/moments as one generation. An interrupted generation
    is ignored, so resume never mixes old parameters with new optimizer states.
    """
    previous = directory / f"step_{step-1}"
    pending = directory / f"pending_{step}"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir(parents=True)
    parameters = [p for layer in layers for p in layer.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    diagnostics = []
    for index, layer in enumerate(layers):
        params = [p for p in layer.parameters() if p.requires_grad]
        if any(p.grad is None for p in params):
            raise RuntimeError(f"Missing end-to-end factor gradient in layer {index}")
        diagnostics.append({"layer": index, "trainable_parameters": sum(p.numel() for p in params),
             "clipped_gradient_norm": sum(float(torch.linalg.vector_norm(p.grad))**2 for p in params)**.5})
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0, foreach=False)
        if step > 1:
            saved = torch.load(previous / f"layer_{index}.pt", weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            del saved
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.save({"parameters": [p.detach() for p in params], "optimizer": optimizer.state_dict()},
                   pending / f"layer_{index}.pt")
        del optimizer
    _save(pending / "diagnostics.json", {"global_gradient_norm": float(norm), "layers": diagnostics})
    pending.rename(directory / f"step_{step}")
    _save(directory / "progress.json", {"step": step})
    if previous.exists():
        shutil.rmtree(previous)
    return float(norm)


def restore(layers: torch.nn.ModuleList, directory: Path) -> int:
    # A renamed generation is complete even if power was lost immediately
    # before progress.json was updated.
    generations = sorted(int(path.name.split("_")[1]) for path in directory.glob("step_*")
                         if path.is_dir())
    if generations:
        latest = generations[-1]
        if all((directory / f"step_{latest}" / f"layer_{i}.pt").is_file()
               for i in range(len(layers))):
            _save(directory / "progress.json", {"step": latest})
            for old in generations[:-1]:
                shutil.rmtree(directory / f"step_{old}")
    if not (directory / "progress.json").exists():
        return 0
    step = json.loads((directory / "progress.json").read_text())["step"]
    with torch.no_grad():
        for index, layer in enumerate(layers):
            saved = torch.load(directory / f"step_{step}" / f"layer_{index}.pt", weights_only=True)
            params = [p for p in layer.parameters() if p.requires_grad]
            for parameter, value in zip(params, saved["parameters"], strict=True):
                parameter.copy_(value)
    return step


def train(args: argparse.Namespace) -> None:
    metadata = json.loads((args.root / "data/manifest.json").read_text())
    if metadata["model"] != MODEL or metadata["revision"] != REVISION:
        raise ValueError("Teacher targets belong to a different model")
    for name, key in (("records.pt", "records_sha256"), ("teacher_hidden.pt", "teacher_sha256")):
        if sha256_file(args.root / "data" / name) != metadata[key]:
            raise ValueError(f"Cached training data changed: {name}")
    identity = {"total_steps": args.total_steps, "learning_rate": args.learning_rate,
                "seed": args.seed, "kind": args.kind, "model": MODEL, "revision": REVISION,
                "base_sha256": sha256_file(args.base / "phi3_attention_state.pt"),
                "data": metadata, "source_sha256": sha256_file(Path(__file__))}
    case_name = args.case_name or args.kind
    if Path(case_name).name != case_name or case_name in {".", ".."}:
        raise ValueError("Case name must be a single path component")
    identity_path = args.root / "models" / case_name / "training_manifest.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Training identity changed; do not mix parameters/optimizer generations")
    _save(identity_path, identity)
    model, _, device, rotary = _load(args)
    payload = load_palu_config(args.base)
    states = torch.load(args.base / "phi3_attention_state.pt", weights_only=True, mmap=True)
    records = torch.load(args.root / "data/records.pt", weights_only=True)
    order = training_order(records, args.total_steps, 4, args.seed)
    output = args.root / "models" / case_name
    def forward(layer, hidden):
        return _forward(layer, hidden, rotary)
    start_time = time.monotonic()
    if args.kind == "local":
        # Native prefix, same records and sample order as the joint arm.
        with torch.no_grad():
            hidden = [model.model.embed_tokens(row["tokens"]) for row in records]
        completed = output / "local_progress.json"
        last = json.loads(completed.read_text())["layer"] if completed.exists() else -1
        for index in range(len(model.model.layers)):
            source = model.model.layers[index].to(device)
            with torch.no_grad(), amp(device):
                references = [forward(source, h.to(device)).cpu() for h in hidden]
            source.cpu()
            layer = model.model.layers[index]
            layer.self_attn = Phi3PaluAttention(model.config, index, payload["layers"][index]).to(torch.bfloat16)
            layer.self_attn.load_state_dict(states[index])
            parameters = layer_parameters(layer)
            layer.eval()
            layer_file = output / f"layer_{index}.pt"
            if index <= last:
                layer.self_attn.load_state_dict(torch.load(layer_file, weights_only=True))
            else:
                layer.to(device)
                optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0)
                for step, batch in enumerate(order):
                    optimizer.zero_grad(set_to_none=True)
                    for j in batch:
                        with amp(device):
                            prediction = forward(layer, hidden[j].to(device))
                        start = records[j]["start"]
                        loss = reconstruction_loss(references[j][:, start:-1].to(device).float(),
                                                   prediction[:, start:-1].float(), "layer_normalized")
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite matched local loss")
                        (loss / 4).backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                    for group in optimizer.param_groups:
                        group["lr"] = args.learning_rate * .5 * (1 + math.cos(math.pi * step / args.total_steps))
                    optimizer.step()
                layer.cpu()
                del optimizer
                output.mkdir(parents=True, exist_ok=True)
                torch.save(layer.self_attn.state_dict(), layer_file)
                _save(completed, {"layer": index})
            layer.requires_grad_(False)
            layer.zero_grad(set_to_none=True)
            hidden = references
            print(f"Matched local layer {index+1}/40 complete", flush=True)
        steps = args.total_steps
    else:
        install(model, payload, states)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # Two atomic FP32 parameter+moment generations plus one exported BF16
        # artifact. Existing files are already excluded by disk_usage().free.
        required = count * 26 + 5 * 2**30
        if not (args.root / "optimizer/progress.json").exists() and shutil.disk_usage(args.root).free < required:
            raise RuntimeError(f"Need approximately {required / 2**30:.1f} GiB free for transactional optimizer offload")
        teacher = torch.load(args.root / "data/teacher_hidden.pt", weights_only=True, mmap=True)
        checkpoint = args.root / "optimizer"
        checkpoint.mkdir(exist_ok=True)
        initial_step = restore(model.model.layers, checkpoint)
        steps = args.until_step
        if steps > args.total_steps:
            raise ValueError("Checkpoint exceeds the fixed training schedule")
        for step in range(initial_step, steps):
            losses = []
            for index in order[step]:
                print(f"Joint step {step+1}/{steps}, record {index}: forward/reverse", flush=True)
                with torch.no_grad():
                    hidden = model.model.embed_tokens(records[index]["tokens"])
                output_hidden, inputs = streamed_forward(model.model.layers, hidden, forward, device)
                loss, gradient = final_kl_gradient(output_hidden, teacher[index], model.model.norm, model.lm_head,
                            device=device, scale=.25, start=records[index]["start"])
                streamed_reverse(model.model.layers, inputs, gradient, forward, device)
                losses.append(loss)
                print(f"Joint record {index}: KL={loss:.6g}", flush=True)
                del inputs, output_hidden, gradient
            lr = args.learning_rate * .5 * (1 + math.cos(math.pi * step / args.total_steps))
            grad = disk_adam_step(model.model.layers, checkpoint, step+1, lr)
            row = {"step": step+1, "full_vocabulary_kl": sum(losses)/4, "gradient_norm": grad,
                   "lr": lr, "elapsed_seconds": time.monotonic()-start_time,
                   "peak_gpu_gib": torch.cuda.max_memory_allocated(device)/2**30 if device.type == "cuda" else None}
            append_jsonl(args.root / "training.jsonl", row)
            print(json.dumps(row), flush=True)
    export(model, payload, output, args.cache_dir, {"variant": args.kind, "steps": steps,
          "total_steps": args.total_steps, "learning_rate": args.learning_rate, "seed": args.seed,
          "effective_batch": 4, "precision": "FP32 factors/AdamW, BF16 autocast forward",
          "scope": "all layers K down/up, V down, folded O; native weights frozen",
          "objective": "full-vocabulary teacher KL" if args.kind == "joint" else "layer-normalized decoder reconstruction",
          "records_sha256": sha256_file(args.root / "data/records.pt"),
          "elapsed_seconds": time.monotonic()-start_time})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--cache-dir", default=str(Path.home()/".cache/huggingface/hub"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--kind", choices=("local", "joint"), default="joint")
    parser.add_argument("--case-name")
    parser.add_argument("--total-steps", type=int, default=64)
    parser.add_argument("--until-step", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else train)(args)


if __name__ == "__main__":
    main()
