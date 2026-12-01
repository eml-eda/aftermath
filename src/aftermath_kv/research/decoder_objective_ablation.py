"""Paired attention/decoder fitting and forward-only selection controls.

One runner serves Qwen3-8B/14B and Llama-3-8B. All inputs, ranks, seeds,
initial tensors, candidate states and evaluation protocols are recorded locally.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import platform
import sys
import tomllib
from pathlib import Path

import torch

from aftermath_kv.artifacts import write_artifact_manifest
from aftermath_kv.campaign.cache_composition import atomic_json, checkpoint_signature
from aftermath_kv.data.evaluation import c4_window_spec
from aftermath_kv.evaluation.layer_preservation import evaluate_layer_pair
from aftermath_kv.paths import config_path, python_command
from aftermath_kv.reproduce import _plan_one, _source_identity
from aftermath_kv.training.learned_qr import _build_layer_kwargs, _forward_with_attention
from aftermath_kv.training.palu import (
    _capture_first_layer_inputs,
    palu_trainable_parameters,
    refine_layer,
)

METRICS = ("attention_relative_frobenius", "decoder_relative_frobenius", "decoder_cosine")
REPRODUCTION = {"palu": (.507521, .042155, .996044),
                "archived_decoder": (.306155, .024877, .998240)}


def read(path):
    return json.loads(path.read_text())


def tensor_hash(tensor):
    return hashlib.sha256(memoryview(tensor.detach().contiguous().cpu().numpy()).cast("B")).hexdigest()


def atomic_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def parameter_signature(layer):
    return {name: {"shape": list(value.shape), "sha256": tensor_hash(value.float())}
            for name, value in trainable_state(layer).items()}


def trainable_state(layer):
    wanted = {id(p) for p in palu_trainable_parameters(layer)}
    return {name: p.detach().cpu().clone() for name, p in layer.named_parameters() if id(p) in wanted}


def apply_state(layer, state):
    if set(state) != set(trainable_state(layer)):
        raise ValueError("Candidate must contain exactly the trainable tensors")
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            if name in state:
                parameter.copy_(state[name])


def order_for_layer(layer, *, seed=1, steps=50, batch_size=1, samples=256):
    generator = torch.Generator().manual_seed(seed + layer)
    order = []
    while len(order) < steps * batch_size:
        order.extend(torch.randperm(samples, generator=generator).tolist())
    return order[:steps * batch_size]


def verify_parent(path, expected):
    observed = checkpoint_signature(path)
    if observed["sha256"] != expected["sha256"]:
        raise ValueError(f"Parent checkpoint hash mismatch: {path}")
    return observed


def metadata_hashes(parent):
    return {name: hashlib.sha256((parent / name).read_bytes()).hexdigest()
            for name in ("config.json", "palu_config.json", "artifact.json")}


def parent_calibration(parent, seed):
    """Verify provenance before claiming fresh windows exclude the parent's data."""
    for path in (parent / "weekend_build.json", parent.parents[1] / "run_manifest.json"):
        if not path.exists():
            continue
        config = read(path)["config"]
        if (config["experiment"]["seed"] != seed or config["calibration"] != {
                "dataset": "wikitext2", "num_samples": 256, "sequence_length": 1024}):
            raise ValueError("Parent calibration seed or budget differs from the paired protocol")
        return {"verified": True, "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"verified": False, "reason": "External parent has no calibration provenance"}


def layer_records(root, arm, count):
    """Read metadata one layer at a time, not every factor tensor into RAM."""
    records = []
    for i in range(count):
        state = torch.load(root / "arms" / arm / "layers" / f"layer_{i}.pt",
                           map_location="cpu", weights_only=True)
        records.append({key: state[key] for key in ("initial_signature", "teacher_hashes", "event")})
    return records


def verify_reproduction(result, name):
    observed = [result["means"][key] for key in METRICS]
    if any(abs(a - b) > tol for a, b, tol in zip(
            observed, REPRODUCTION[name], (2e-4, 2e-5, 2e-6), strict=True)):
        raise ValueError(f"Reproduction outside documented tolerances: {name}, {observed}")


def write_table(path, rows):
    from aftermath_kv.reporting.paper import _csv, _latex
    if not rows:
        raise ValueError("Cannot write an empty table")
    path.parent.mkdir(parents=True, exist_ok=True)
    _csv(path.with_suffix(".csv"), rows, list(rows[0]))
    _latex(path.with_suffix(".tex"), rows, list(rows[0]))


def prepare(args):
    """Build PALU if necessary and materialize one shared, immutable token bundle."""
    from transformers import AutoConfig, AutoTokenizer

    from aftermath_kv.data.calibration import get_loaders, load_wikitext_dataset
    from aftermath_kv.data.evaluation import get_eval_loaders
    from aftermath_kv.pipeline import run_pipeline

    profile = config_path(args.profile)
    raw = tomllib.loads(profile.read_text())
    jobs = _plan_one(profile, args.root / "initialization", ("palu",),
                     seed=args.parent_seed, ratios=(args.ratio,))
    config = jobs[0].config
    if config.model.family not in {"qwen3", "llama"}:
        raise ValueError("The paper objective diagnostic supports Qwen3 and Llama")
    description = {"model": config.model.model_id, "revision": config.model.revision,
                   "requested_ratio": args.ratio, "seed": args.seed,
                   "parent_seed": args.parent_seed, "update_seed": args.seed + 10000,
                   "steps": raw["refinement"]["finetune_steps"],
                   "batch_size": raw["refinement"]["finetune_batch_size"],
                   "learning_rate": raw["refinement"]["finetune_learning_rate"],
                   "training_dtype": "float32", "evaluation_dtype": "float16",
                   "loss": "tokenwise LN-MSE, epsilon=1e-5", "gate": "strict decoder LN-MSE decrease",
                   "source_sha256": _source_identity(), "cache_dir": args.cache_dir}
    if args.dry_run:
        print(json.dumps(description, indent=2))
        return
    if (args.root / "resolved.json").exists():
        raise FileExistsError("Study already prepared; resume its worker, or choose a new root")
    parent = args.parent
    if parent is None:
        for job in jobs:
            if job.stage != "evaluate":
                run_pipeline(job.config, selected_stage=job.stage)
        parent = config.output_root / config.name / "palu/models" / f"target_kv_ratio_{args.ratio}"
    parent = parent.resolve(strict=True)
    calibration_provenance = parent_calibration(parent, args.parent_seed)
    metadata = read(parent / "palu_config.json")
    artifact = read(parent / "artifact.json")
    if artifact["model"] != {"id": description["model"], "revision": description["revision"]}:
        raise ValueError("Parent model/revision differs from the selected profile")
    if metadata.get("decoder_finetune"):
        raise ValueError("Start from unrefined PALU, not an already refined checkpoint")
    if metadata["head_group_size"] != raw["paper"]["head_group_size"]:
        raise ValueError("Parent head grouping differs from the profile")
    architecture = AutoConfig.from_pretrained(parent)
    width = getattr(architecture, "head_dim", architecture.hidden_size // architecture.num_attention_heads)
    achieved = sum(sum(layer[p]) for layer in metadata["layers"] for p in ("k", "v")) / (
        2 * architecture.num_hidden_layers * architecture.num_key_value_heads * width)
    if not math.isclose(achieved, metadata["actual_ratio"], abs_tol=1e-12):
        raise ValueError("Parent ranks disagree with achieved ratio")
    if abs(achieved - args.ratio) > .01:
        raise ValueError("Parent does not satisfy the requested retained budget")
    tokenizer = AutoTokenizer.from_pretrained(parent)
    tokens = {}
    for label, count, length, seed in (("calibration", 256, 1024, args.parent_seed),
                                       ("update", 256, 2048, args.seed + 10000)):
        loader, _ = get_loaders("wikitext2", nsamples=count, seed=seed, seqlen=length,
                                model=description["model"], revision=description["revision"],
                                cache_dir=args.cache_dir)
        tokens[label] = torch.cat([item[0] for item in loader])
    validation = load_wikitext_dataset("wikitext-2-raw-v1", split="validation")
    ids = tokenizer("\n\n".join(validation["text"]), return_tensors="pt").input_ids
    blocks = torch.randperm(ids.shape[1] // 2048, generator=torch.Generator().manual_seed(2))[:64]
    if len(blocks) != 64:
        raise ValueError("Need 64 held-out diagnostic windows")
    tokens["diagnostic"] = torch.cat([ids[:, int(i)*2048:(int(i)+1)*2048] for i in blocks])
    for task in ("wikitext2", "c4"):
        value = get_eval_loaders(task, tokenizer, seqlen=2048).input_ids
        tokens[task] = value[:, :value.shape[1] // 2048 * 2048].clone()
    if args.evaluation_from:
        previous = read(args.evaluation_from / "resolved.json")
        if any(previous[k] != description[k] for k in ("model", "revision")):
            raise ValueError("Shared evaluation inputs require the same tokenizer/model revision")
        fixed = load_tokens(args.evaluation_from)
        for key in ("diagnostic", "wikitext2", "c4"):
            tokens[key] = fixed[key]
        blocks = torch.tensor(read(args.evaluation_from / "data_manifest.json")["sample_blocks"])
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "parents").mkdir(exist_ok=True)
    (args.root / "parents/palu").symlink_to(parent, target_is_directory=True)
    atomic_torch(args.root / "tokens.pt", tokens)
    atomic_torch(args.root / "ppl_inputs.pt", {k: tokens[k] for k in ("wikitext2", "c4")})
    atomic_json(args.root / "data_manifest.json", {
        "tokens": {k: {"shape": list(v.shape), "sha256": tensor_hash(v)} for k, v in tokens.items()},
        "sample_blocks": blocks.tolist(), "diagnostic_seed": 2, "diagnostic_split": "validation",
        "c4_windows": c4_window_spec(), "tokenizer_revision": description["revision"]})
    atomic_json(args.root / "resolved.json", {**description, "layers": len(metadata["layers"]),
        "achieved_ratio": achieved, "parent": checkpoint_signature(parent),
        "parent_metadata": metadata_hashes(parent), "parent_calibration": calibration_provenance,
        "archived_summary": str(args.summary.resolve()) if args.summary else None,
        "archived_summary_sha256": hashlib.sha256(args.summary.read_bytes()).hexdigest() if args.summary else None,
        "archived_refined": str(args.archived_refined.resolve()) if args.archived_refined else None})


def load_tokens(root):
    tokens = torch.load(root / "tokens.pt", map_location="cpu", weights_only=True)
    expected = read(root / "data_manifest.json")["tokens"]
    if set(tokens) != set(expected) or any(tensor_hash(v) != expected[k]["sha256"] for k, v in tokens.items()):
        raise ValueError("Study token identity changed")
    fixed = torch.load(root / "ppl_inputs.pt", map_location="cpu", weights_only=True)
    if any(tensor_hash(fixed[k]) != expected[k]["sha256"] for k in ("wikitext2", "c4")):
        raise ValueError("Downstream inputs changed")
    return tokens


def load_native(recipe):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(recipe["model"], revision=recipe["revision"],
        cache_dir=recipe["cache_dir"], dtype=torch.float16, device_map="cpu",
        attn_implementation="sdpa").eval().requires_grad_(False)


def load_compressed(path):
    from transformers import AutoConfig

    from aftermath_kv.runtime.loading import load_palu_model
    config = AutoConfig.from_pretrained(path, attn_implementation="sdpa")
    config.use_cache = False
    return load_palu_model(str(path), config=config, palu_config=read(path / "palu_config.json"),
                           dtype=torch.float16, device_map="cpu").eval().requires_grad_(False)


def family(native):
    return "qwen" if native.config.model_type == "qwen3" else "llama"


def diagnostic(root, name, path, native, tokens, device):
    output = root / "diagnostics" / name / "results.json"
    if output.exists():
        return read(output)
    model = load_compressed(path)
    inputs, mask, positions = _capture_first_layer_inputs(native, [(t[None], t[None]) for t in tokens],
                                                          num_samples=len(tokens), device=device)
    rows = []
    for i, (source, target) in enumerate(zip(native.model.layers, model.model.layers, strict=True)):
        values, inputs = evaluate_layer_pair(source, target, inputs, config=native.config,
            family=family(native), layer_index=i, device=device, attention_mask=mask, position_ids=positions)
        rows.append({"checkpoint": name, "layer": i, "samples": len(tokens), **values})
    result = {"rows": rows, "means": {k: sum(r[k] for r in rows) / len(rows) for k in METRICS},
              "tokens_sha256": tensor_hash(tokens), "checkpoint": checkpoint_signature(path)}
    atomic_json(output, result)
    del model, inputs
    gc.collect()
    torch.cuda.empty_cache()
    return result


def export(model, path, root, selection):
    from transformers import AutoTokenizer
    recipe = read(root / "resolved.json")
    metadata = read(root / "parents/palu/palu_config.json")
    metadata["objective_ablation"] = {"selection": selection, "recipe": recipe}
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    AutoTokenizer.from_pretrained(root / "parents/palu").save_pretrained(path)
    atomic_json(path / "palu_config.json", metadata)
    write_artifact_manifest(path, artifact_type="compressed_model", method_id="palu",
        model_id=recipe["model"], model_revision=recipe["revision"], method_config=metadata)


def train(root, arm, native, tokens, device):
    recipe = read(root / "resolved.json")
    destination = root / "arms" / arm
    if (destination / "training_complete.json").exists():
        return
    model = load_compressed(root / "parents/palu")
    native.config._attn_implementation = model.config._attn_implementation = "eager"
    inputs, mask, positions = _capture_first_layer_inputs(native, [(t[None], t[None]) for t in tokens],
                                                          num_samples=len(tokens), device=device)
    events = []
    for i, (source, target) in enumerate(zip(native.model.layers, model.model.layers, strict=True)):
        source.to(device=device, dtype=torch.float32)
        target.to(device=device, dtype=torch.float32)
        signature = parameter_signature(target)
        references = torch.empty_like(inputs, dtype=torch.float32)
        attention_refs = torch.empty_like(references) if arm == "attention" else None
        with torch.no_grad():
            for j, sample in enumerate(inputs):
                batch = sample[None].to(device=device, dtype=torch.float32)
                kwargs = _build_layer_kwargs(source, batch, mask, positions, i, family(native), native.config)
                decoder, attention = _forward_with_attention(source, batch, kwargs)
                references[j].copy_(decoder[0])
                if attention_refs is not None:
                    attention_refs[j].copy_(attention[0])
        hashes = {"inputs": tensor_hash(inputs), "decoder_output": tensor_hash(references)}
        state_path = destination / "layers" / f"layer_{i}.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["initial_signature"] != signature or state["teacher_hashes"] != hashes:
                raise ValueError("Resumed initialization or teacher-prefix inputs changed")
            apply_state(target, state["selected"])
        else:
            candidate = {}
            event = refine_layer(target, inputs, references, mask, positions, device=device,
                layer_index=i, seed=recipe["seed"], steps=recipe["steps"],
                learning_rate=recipe["learning_rate"], batch_size=recipe["batch_size"],
                weight_decay=0., gradient_clip=1., training_target=arm, attention_references=attention_refs,
                candidate_callback=lambda layer, candidate=candidate: candidate.update(trainable_state(layer)),
                batch_order=order_for_layer(i, seed=recipe["seed"], steps=recipe["steps"],
                                           batch_size=recipe["batch_size"], samples=len(tokens)))
            state = {"initial_signature": signature, "teacher_hashes": hashes, "candidate": candidate,
                     "selected": trainable_state(target), "event": event}
            atomic_torch(state_path, state)
        events.append(state["event"])
        atomic_json(destination / "progress.json", {"completed_layers": i+1, "layers": recipe["layers"]})
        inputs = references  # Always the complete teacher decoder output.
        source.to(device="cpu", dtype=torch.float16)
        target.to(device="cpu", dtype=torch.float16)
        del batch, decoder, attention, attention_refs, kwargs, state
        gc.collect()
        torch.cuda.empty_cache()
    native.config._attn_implementation = model.config._attn_implementation = "sdpa"
    export(model, destination / "selected", root, "decoder_gate")
    for i, layer in enumerate(model.model.layers):
        state = torch.load(destination / "layers" / f"layer_{i}.pt", map_location="cpu", weights_only=True)
        apply_state(layer, state["candidate"])
    export(model, destination / "all_candidate", root, "ungated")
    atomic_json(destination / "training_complete.json", {"events": events,
        "elapsed_refinement_seconds": sum(r["elapsed_seconds"] for r in events),
        "peak_optimizer_gpu_gib": max(r["optimizer_peak_gpu_gib"] for r in events)})
    del model
    gc.collect()


def downstream(root, name, path):
    import subprocess
    output = root / "downstream" / name
    if (output / "complete.json").exists():
        return read(output / "complete.json")
    recipe = read(root / "resolved.json")
    output.mkdir(parents=True, exist_ok=True)
    ppl, statuses, commands = {}, {}, {}
    for task in ("wikitext2", "c4"):
        command = python_command("aftermath_kv.evaluation.evaluate", "--model_path", path,
            "--model_type", "palu", "--tasks", task, "--max_length", 2048,
            "--batch_size", 1, "--device", 0, "--dtype", "float16", "--seed", recipe["seed"],
            "--cache_dir", recipe["cache_dir"], "--ppl_inputs", root / "ppl_inputs.pt", "--output_path", output)
        commands[task] = command
        atomic_json(output / "command.json", commands)
        with (output / f"{task}.log").open("a") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        file = output / f"results_{task}.json"
        value = read(file).get("ppl", {}).get(task) if file.exists() else None
        valid = completed.returncode == 0 and value is not None and math.isfinite(value)
        statuses[task] = {"returncode": completed.returncode, "status": "succeeded" if valid else "failed"}
        if valid:
            ppl[task] = value
    result = {"status": "succeeded" if len(ppl) == 2 else "failed", "ppl": ppl, "datasets": statuses}
    atomic_json(output / ("complete.json" if len(ppl) == 2 else "failed.json"), result)
    return result


def preflight(root):
    recipe = read(root / "resolved.json")
    if recipe["source_sha256"] != _source_identity():
        raise ValueError("Study source changed; use a new root")
    verify_parent(root / "parents/palu", recipe["parent"])
    if metadata_hashes(root / "parents/palu") != recipe["parent_metadata"]:
        raise ValueError("Parent architecture or rank metadata changed")
    return recipe, load_tokens(root)


def worker(root, arm):
    recipe, tokens = preflight(root)
    torch.set_num_threads(4)
    torch.manual_seed(recipe["seed"])
    native, device = load_native(recipe), torch.device("cuda:0")
    destination = root / "arms" / arm
    atomic_json(destination / "hardware.json", {"gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "host": platform.node(), "command": sys.argv})
    parent_result = diagnostic(root, f"palu_{arm}_reference", root / "parents/palu", native, tokens["diagnostic"], device)
    if recipe["archived_summary"]:
        archived = Path(recipe["archived_summary"])
        if hashlib.sha256(archived.read_bytes()).hexdigest() != recipe["archived_summary_sha256"]:
            raise ValueError("Archived summary changed")
        protocol = read(archived)["protocol"]
        verify_parent(root / "parents/palu", protocol["checkpoints"]["palu"])
        if tensor_hash(tokens["diagnostic"]) != protocol["tokens_sha256"]:
            raise ValueError("Archived diagnostic tokens differ")
        verify_reproduction(parent_result, "palu")
        if recipe["archived_refined"]:
            refined = diagnostic(root, f"archived_decoder_{arm}", Path(recipe["archived_refined"]), native, tokens["diagnostic"], device)
            verify_reproduction(refined, "archived_decoder")
    train(root, arm, native, tokens["update"], device)
    for selection in ("selected", "all_candidate"):
        diagnostic(root, f"{arm}_{selection}", destination / selection, native, tokens["diagnostic"], device)
    del native
    gc.collect()
    torch.cuda.empty_cache()
    downstream(root, f"palu_{arm}_reference", root / "parents/palu")
    for selection in ("selected", "all_candidate"):
        downstream(root, f"{arm}_{selection}", destination / selection)
    atomic_json(destination / "complete.json", {"status": "completed", "failures_recorded_separately": True})


def summarize(root):
    recipe = read(root / "resolved.json")
    states = {arm: layer_records(root, arm, recipe["layers"]) for arm in ("attention", "decoder")}
    if any(a["initial_signature"] != b["initial_signature"] or a["teacher_hashes"] != b["teacher_hashes"]
           for a, b in zip(states["attention"], states["decoder"], strict=True)):
        raise ValueError("Paired initial tensors or teacher inputs differ")
    rows, local, decisions = [], [], []
    for name in ("palu_attention_reference", "attention_selected", "decoder_selected", "attention_all_candidate", "decoder_all_candidate"):
        metrics = read(root / "diagnostics" / name / "results.json")
        output = root / "downstream" / name
        result = read(output / ("complete.json" if (output / "complete.json").exists() else "failed.json"))
        arm = name.split("_")[0]
        rows.append({"method": "PALU" if arm == "palu" else arm, "selection": name.split("_", 1)[1],
            "accepted_layers": sum(s["event"]["accepted"] for s in states[arm]) if name.endswith("_selected") else None,
            **metrics["means"], "wikitext2_ppl": result["ppl"].get("wikitext2"),
            "c4_ppl": result["ppl"].get("c4"), "status": result["status"]})
        local.extend(metrics["rows"])
    for arm, values in states.items():
        for i, state in enumerate(values):
            decisions.append({"arm": arm, "layer": i, **{k: v for k, v in state["event"].items() if not isinstance(v, list | dict)}})
    write_table(root / "reports/summary", rows)
    write_table(root / "reports/per_layer", local)
    write_table(root / "reports/acceptance", decisions)
    differences = {}
    for selection in ("selected", "all_candidate"):
        pair = [next(r for r in rows if r["method"] == arm and r["selection"] == selection) for arm in ("attention", "decoder")]
        differences[selection] = {task: pair[1][task] - pair[0][task] if all(r[task] is not None for r in pair) else None
                                  for task in ("wikitext2_ppl", "c4_ppl")}
    atomic_json(root / "reports/decoder_minus_attention.json", {"differences": differences,
        "scope": {k: recipe[k] for k in ("model", "requested_ratio", "seed", "parent_seed")},
        "interpretation": "Negative favors decoder; report datasets and ungated failures separately."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "worker", "summarize", "controls"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", default="paper/short/qwen3_8b.toml")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--parent-seed", type=int, default=1)
    parser.add_argument("--ratio", type=float, default=.7)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--evaluation-from", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--archived-refined", type=Path)
    parser.add_argument("--arm", choices=("attention", "decoder"))
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.root = args.root.expanduser().resolve()
    if args.stage == "prepare":
        prepare(args)
        return
    if args.dry_run:
        parser.error("--dry-run applies to prepare")
    if args.stage == "worker" and not args.arm:
        parser.error("worker requires --arm")
    args.root.mkdir(parents=True, exist_ok=True)
    lock = args.root / (f"arms/{args.arm}/.worker.lock" if args.stage == "worker" else f".{args.stage}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "worker":
            worker(args.root, args.arm)
        elif args.stage == "controls":
            from aftermath_kv.research.objective_controls import controls
            controls(args.root)
        else:
            summarize(args.root)


if __name__ == "__main__":
    main()
