"""Paired attention/decoder-target refinement from a hash-pinned PALU parent.

This experiment never updates the AfterMath handoff. The stored summary
is an immutable input, and all new checkpoints, tokens and reports live below
the explicitly supplied experiment root.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from aftermath_kv.campaign.cache_composition import atomic_json, checkpoint_signature
from aftermath_kv.evaluation.layer_preservation import evaluate_layer_pair, validate_pair
from aftermath_kv.paths import module_file
from aftermath_kv.training.learned_qr import _build_layer_kwargs, _forward_with_attention
from aftermath_kv.training.palu import (
    _capture_first_layer_inputs,
    palu_trainable_parameters,
    refine_layer,
)

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
EXPECTED_RATIO = 0.7000868055555556
REPRODUCTION = {"palu": (.507521, .042155, .996044),
                "archived_decoder": (.306155, .024877, .998240)}
METRICS = ("attention_relative_frobenius", "decoder_relative_frobenius", "decoder_cosine")
RECIPE = {"model": MODEL, "revision": REVISION, "requested_ratio": .7,
          "achieved_ratio": EXPECTED_RATIO, "seed": 1, "update_seed": 10001,
          "update_samples": 256, "update_length": 2048, "steps": 50, "batch_size": 1,
          "learning_rate": 3e-4, "output_lr_scale": 1., "weight_decay": 0.,
          "gradient_clip": 1., "scheduler": "cosine", "optimizer": "AdamW",
          "training_dtype": "float32", "evaluation_dtype": "float16",
          "loss": "tokenwise nonaffine layer_norm MSE, epsilon=1e-5",
          "gate": "strict decrease of decoder LN-MSE over all 256 update samples",
          "prefix": "native teacher, including for the attention-target arm"}


def tensor_hash(tensor):
    # Hash large FP32 teacher buffers without allocating an equally large byte copy.
    array = tensor.detach().contiguous().cpu().numpy()
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def parameter_signature(layer):
    selected = {id(p) for p in palu_trainable_parameters(layer)}
    return {name: {"shape": list(p.shape), "sha256": tensor_hash(p.float())}
            for name, p in layer.named_parameters() if id(p) in selected}


def atomic_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def order_for_layer(layer):
    return torch.randperm(256, generator=torch.Generator().manual_seed(1 + layer))[:50].tolist()


def _read(path):
    return json.loads(path.read_text())


def verify_parent(path, expected):
    signature = checkpoint_signature(path)
    if signature["sha256"] != expected["sha256"]:
        raise ValueError(f"Archived checkpoint hash mismatch: {path}")
    metadata = _read(path / "palu_config.json")
    if metadata["actual_ratio"] != EXPECTED_RATIO or metadata["head_group_size"] != 4:
        raise ValueError("Parent cache ratio or head grouping changed")
    artifact = _read(path / "artifact.json")
    if artifact["model"] != {"id": MODEL, "revision": REVISION}:
        raise ValueError("Parent model identity mismatch")
    build = _read(path / "weekend_build.json")["config"]
    if build["experiment"]["seed"] != 1 or build["calibration"] != {
        "dataset": "wikitext2", "num_samples": 256, "sequence_length": 1024,
    }:
        raise ValueError("Parent initialization calibration provenance changed")
    ranks = metadata["layers"]
    if len(ranks) != 36:
        raise ValueError("Expected 36 decoder layers")
    # Qwen3-8B: 8 KV heads, d_h=128. Ranks here are per 4-head group.
    actual = sum(sum(layer[p]) for layer in ranks for p in ("k", "v")) / (36 * 2 * 8 * 128)
    if abs(actual - EXPECTED_RATIO) > 1e-12:
        raise ValueError("Rank-derived activation ratio disagrees with metadata")
    return signature


def prepare(root, summary, cache_dir):
    """Materialize all datasets once; no GPU, optimization or model changes."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from aftermath_kv.data.calibration import get_loaders
    from aftermath_kv.data.evaluation import get_eval_loaders

    if (root / "resolved.json").exists():
        raise FileExistsError("Prepared experiment already exists; use it without regenerating inputs")
    archived = _read(summary)
    protocol = archived["protocol"]
    if protocol["model"] != MODEL or protocol["revision"] != REVISION or protocol["dtype"] != "float16":
        raise ValueError("Unexpected archived diagnostic protocol")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(summary, root / "archived_summary.json")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir)
    datasets = {}
    for label, samples, length, seed in (("calibration", 256, 1024, 1), ("update", 256, 2048, 10001)):
        loader, _ = get_loaders("wikitext2", nsamples=samples, seed=seed, seqlen=length,
                                model=MODEL, revision=REVISION, cache_dir=cache_dir)
        datasets[label] = torch.cat([item[0] for item in loader])
    validation = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    ids = tokenizer("\n\n".join(validation["text"]), return_tensors="pt").input_ids
    selected = torch.randperm(ids.shape[1] // 2048, generator=torch.Generator().manual_seed(2))[:64]
    if selected.tolist() != protocol["sample_blocks"]:
        raise ValueError("Diagnostic sample blocks changed")
    datasets["diagnostic"] = torch.cat([ids[:, int(i)*2048:(int(i)+1)*2048] for i in selected])
    if tensor_hash(datasets["diagnostic"]) != protocol["tokens_sha256"]:
        raise ValueError("Held-out diagnostic token hash mismatch")
    for task in ("wikitext2", "c4"):
        values = get_eval_loaders(task, tokenizer, seqlen=2048).input_ids
        datasets[task] = values[:, :values.shape[1] // 2048 * 2048].clone()
    atomic_torch(root / "tokens.pt", datasets)
    atomic_torch(root / "ppl_inputs.pt", {key: datasets[key] for key in ("wikitext2", "c4")})
    manifest = {key: {"shape": list(value.shape), "sha256": tensor_hash(value)} for key, value in datasets.items()}
    atomic_json(root / "data_manifest.json", {"tokens": manifest, "diagnostic_seed": 2,
                "diagnostic_split": "validation", "ppl_splits": {"wikitext2": "test", "c4": "validation"},
                "c4_selection": "eval/datautils.py fixed c4_seed_index.pth and c4_seed_tmp.pth",
                "minibatch_order": {str(i): order_for_layer(i) for i in range(36)}})
    atomic_json(root / "resolved.json", {**RECIPE, "cache_dir": str(Path(cache_dir).expanduser()),
                "summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest()})


def _load_native(cache_dir):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir,
        dtype=torch.float16, attn_implementation="sdpa", device_map="cpu").eval().requires_grad_(False)


def _load_compressed(path):
    from transformers import AutoConfig

    from aftermath_kv.runtime.loading import load_palu_model

    config = AutoConfig.from_pretrained(path, attn_implementation="sdpa")
    config.use_cache = False
    return load_palu_model(str(path), config=config, palu_config=_read(path / "palu_config.json"),
                           dtype=torch.float16, device_map="cpu").eval().requires_grad_(False)


def diagnostic(root, name, path, native, tokens, device):
    """Reuse the existing evaluator and exact FP16 teacher-prefix accumulation."""
    destination = root / "diagnostics" / name
    result_path = destination / "results.json"
    if result_path.exists():
        return _read(result_path)
    destination.mkdir(parents=True, exist_ok=True)
    model = _load_compressed(path)
    initial, mask, positions = _capture_first_layer_inputs(native, [(t[None], t[None]) for t in tokens],
                                                          num_samples=64, device=device)
    rows = []
    inputs = initial
    for index, (source, target) in enumerate(zip(native.model.layers, model.model.layers, strict=True)):
        values, inputs = evaluate_layer_pair(source, target, inputs, config=native.config, family="qwen",
            layer_index=index, device=device, attention_mask=mask, position_ids=positions)
        rows.append({"checkpoint": name, "layer": index, "samples": 64, **values})
        print(json.dumps({"event": "diagnostic", **rows[-1]}), flush=True)
    result = {"status": "succeeded", "rows": rows,
              "means": {key: sum(row[key] for row in rows) / 36 for key in METRICS},
              "tokens_sha256": tensor_hash(tokens), "checkpoint": checkpoint_signature(path)}
    atomic_json(result_path, result)
    del model, inputs, initial
    gc.collect()
    torch.cuda.empty_cache()
    return result


def verify_reproduction(result, name):
    observed = [result["means"][key] for key in METRICS]
    tolerances = (2e-4, 2e-5, 2e-6)
    if any(abs(a-b) > tol for a, b, tol in zip(observed, REPRODUCTION[name], tolerances, strict=True)):
        raise ValueError(f"Reproduction outside documented tolerances: {name}, {observed}")


def _trainable_state(layer):
    wanted = {id(p) for p in palu_trainable_parameters(layer)}
    return {name: p.detach().cpu().clone() for name, p in layer.named_parameters() if id(p) in wanted}


def _apply_state(layer, state):
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            if name in state:
                parameter.copy_(state[name])


def train(root, arm, native, tokens, device):
    destination = root / "arms" / arm
    destination.mkdir(parents=True, exist_ok=True)
    selected_path = destination / "selected"
    candidate_path = destination / "all_candidate"
    if (destination / "training_complete.json").exists():
        return selected_path, candidate_path
    model = _load_compressed(root / "parents" / "palu")
    inputs, mask, positions = _capture_first_layer_inputs(native, [(t[None], t[None]) for t in tokens],
                                                          num_samples=256, device=device)
    started = time.monotonic()
    events = []
    for index, (source, target) in enumerate(zip(native.model.layers, model.model.layers, strict=True)):
        source.to(device=device, dtype=torch.float32)
        target.to(device=device, dtype=torch.float32)
        initial_signature = parameter_signature(target)
        references = torch.empty_like(inputs, dtype=torch.float32, device="cpu")
        attention_references = torch.empty_like(references) if arm == "attention" else None
        with torch.no_grad():
            for j, sample in enumerate(inputs):
                batch = sample[None].to(device=device, dtype=torch.float32)
                kwargs = _build_layer_kwargs(source, batch, mask, positions, index, "qwen", native.config)
                decoder, attention = _forward_with_attention(source, batch, kwargs)
                references[j].copy_(decoder[0])
                if attention_references is not None:
                    attention_references[j].copy_(attention[0])
        state_path = destination / "layers" / f"layer_{index}.pt"
        teacher_hashes = {"inputs": tensor_hash(inputs), "decoder_output": tensor_hash(references)}
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["initial_signature"] != initial_signature:
                raise ValueError("Resumed layer initialization changed")
            if state["teacher_hashes"] != teacher_hashes:
                raise ValueError("Resumed teacher-prefix inputs or references changed")
            _apply_state(target, state["selected"])
            event = state["event"]
        else:
            candidate = {}
            def capture_candidate(layer, candidate=candidate):
                candidate.update(_trainable_state(layer))
            event = refine_layer(target, inputs, references, mask, positions,
                device=device, layer_index=index, seed=1, steps=50, learning_rate=3e-4,
                batch_size=1, weight_decay=0., gradient_clip=1., loss_kind="layer_normalized",
                output_lr_scale=1., training_target=arm, attention_references=attention_references,
                candidate_callback=capture_candidate, batch_order=order_for_layer(index))
            state = {"initial_signature": initial_signature, "teacher_hashes": teacher_hashes, "candidate": candidate,
                     "selected": _trainable_state(target), "event": event}
            atomic_torch(state_path, state)
        events.append(event)
        atomic_json(destination / "progress.json", {"status": "training", "completed_layers": index+1,
                    "total_layers": 36, "last_event": event})
        print(json.dumps({"arm": arm, **event}), flush=True)
        # Always propagate the full native decoder output, never the attention tap.
        inputs = references
        source.to(dtype=torch.float16, device="cpu")
        target.to(dtype=torch.float16, device="cpu")
        del attention_references, batch, decoder, attention, kwargs, state
        gc.collect()
        torch.cuda.empty_cache()
    metadata = _read(root / "parents" / "palu" / "palu_config.json")
    for selection, path in (("selected", selected_path), ("all_candidate", candidate_path)):
        if selection == "all_candidate":
            for index, target in enumerate(model.model.layers):
                state = torch.load(destination / "layers" / f"layer_{index}.pt", map_location="cpu", weights_only=True)
                _apply_state(target, state["candidate"])
        from transformers import AutoTokenizer

        from aftermath_kv.artifacts import write_artifact_manifest

        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path)
        AutoTokenizer.from_pretrained(root / "parents" / "palu").save_pretrained(path)
        config = {**metadata, "objective_ablation": {"target": arm, "selection": selection, **RECIPE}}
        atomic_json(path / "palu_config.json", config)
        write_artifact_manifest(path, artifact_type="compressed_model", method_id="palu",
            model_id=MODEL, model_revision=REVISION, method_config=config)
        atomic_json(path / "checkpoint_signature.json", checkpoint_signature(path))
    info = {"events": events, "accepted_layers": sum(row["accepted"] for row in events),
            "elapsed_refinement_seconds": sum(row["elapsed_seconds"] for row in events),
            "elapsed_including_teacher_and_export_seconds": time.monotonic()-started,
            "peak_optimizer_gpu_gib": max(row["optimizer_peak_gpu_gib"] for row in events)}
    atomic_json(destination / "training_complete.json", info)
    del model, inputs, references
    gc.collect()
    torch.cuda.empty_cache()
    return selected_path, candidate_path


def downstream(root, name, path):
    output = root / "downstream" / name
    if (output / "complete.json").exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "aftermath_kv.evaluation.evaluate", "--model_path", str(path),
               "--model_type", "palu", "--tasks", "wikitext2,c4", "--max_length", "2048",
               "--batch_size", "1", "--device", "0", "--dtype", "float16", "--seed", "1",
               "--cache_dir", str(Path.home()/".cache/huggingface/hub"),
               "--ppl_inputs", str(root / "ppl_inputs.pt"), "--output_path", str(output)]
    atomic_json(output / "command.json", {"command": command})
    with (output / "evaluate.log").open("a") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    files = list(output.glob("results_*.json"))
    merged = {}
    for file in files:
        merged.update(_read(file).get("ppl", {}))
    if set(merged) != {"wikitext2", "c4"}:
        raise ValueError(f"Incomplete perplexity results: {output}")
    atomic_json(output / "complete.json", {"ppl": merged, "command": command})


def worker(root, arm, cache_dir=None):
    import platform

    torch.set_num_threads(4)
    torch.manual_seed(1)
    device = torch.device("cuda:0")
    destination = root / "arms" / arm
    destination.mkdir(parents=True, exist_ok=True)
    recipe = _read(root / "resolved.json")
    if any(recipe.get(key) != value for key, value in RECIPE.items()):
        raise ValueError("Resolved recipe changed")
    archived = _read(root / "archived_summary.json")["protocol"]
    for name, key in (("palu", "palu"), ("archived_decoder", "aftermath")):
        verify_parent(root / "parents" / name, archived["checkpoints"][key])
    validate_pair(_read(root / "parents/palu/palu_config.json"), _read(root / "parents/archived_decoder/palu_config.json"))
    data = torch.load(root / "tokens.pt", weights_only=True)
    manifest = _read(root / "data_manifest.json")
    for name, tensor in data.items():
        if tensor_hash(tensor) != manifest["tokens"][name]["sha256"]:
            raise ValueError(f"Token identity mismatch: {name}")
    if tensor_hash(data["diagnostic"]) != archived["tokens_sha256"]:
        raise ValueError("Archived diagnostic token hash mismatch")
    fixed_ppl = torch.load(root / "ppl_inputs.pt", weights_only=True)
    if any(tensor_hash(fixed_ppl[key]) != manifest["tokens"][key]["sha256"] for key in ("wikitext2", "c4")):
        raise ValueError("Fixed downstream inputs differ from the materialized tokens")
    offsets = torch.load("eval/c4_seed_index.pth", map_location="cpu", weights_only=True)
    documents = torch.load("eval/c4_seed_tmp.pth", map_location="cpu", weights_only=True)
    atomic_json(destination / "evaluation_sample_ids.json", {
        "diagnostic_validation_blocks": archived["sample_blocks"],
        "wikitext2_test_offsets": list(range(0, fixed_ppl["wikitext2"].shape[1], 2048)),
        "c4_windows": [{"document": int(doc), "offset": int(offset), "length": 2048}
                       for doc, offset in zip(documents, offsets, strict=True)],
        "token_hashes": {key: manifest["tokens"][key]["sha256"] for key in ("diagnostic", "wikitext2", "c4")}})
    atomic_json(destination / "hardware.json", {"gpu": torch.cuda.get_device_name(device),
        "gpu_memory": torch.cuda.get_device_properties(device).total_memory,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "host": platform.node(), "pid": os.getpid(), "command": sys.argv, "cache_dir": cache_dir,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_hashes": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (Path(__file__), module_file("aftermath_kv.training.palu"),
                                       module_file("aftermath_kv.evaluation.layer_preservation"),
                                       Path("aftermath_kv.evaluation.evaluate"), Path("aftermath_kv.data.evaluation"),
                                       Path("eval/c4_seed_index.pth"), Path("eval/c4_seed_tmp.pth"),
                                       Path("aftermath_kv.training.losses"), Path("aftermath_kv.training.learned_qr"),
                                       Path("aftermath_kv.models.modeling_qwen3_palu"), Path("aftermath_kv.models.attention"))}})
    native = _load_native(cache_dir or recipe["cache_dir"])
    name = "palu" if arm == "attention" else "archived_decoder"
    result = diagnostic(root, name, root / "parents" / name, native, data["diagnostic"], device)
    verify_reproduction(result, name)
    atomic_json(destination / "reproduction_passed.json", {"checkpoint": name, "means": result["means"]})
    other = "decoder" if arm == "attention" else "attention"
    deadline = time.monotonic() + 6*3600
    while not (root / "arms" / other / "reproduction_passed.json").exists():
        if (root / "arms" / other / "failed.json").exists() or time.monotonic() > deadline:
            raise RuntimeError("Paired reproduction did not pass; refusing to train")
        time.sleep(10)
    paths = train(root, arm, native, data["update"], device)
    for selection, path in zip(("selected", "all_candidate"), paths, strict=True):
        diagnostic(root, f"{arm}_{selection}", path, native, data["diagnostic"], device)
    del native
    gc.collect()
    torch.cuda.empty_cache()
    if arm == "attention":
        downstream(root, "palu", root / "parents" / "palu")
    for selection, path in zip(("selected", "all_candidate"), paths, strict=True):
        downstream(root, f"{arm}_{selection}", path)
    atomic_json(destination / "complete.json", {"status": "succeeded"})
    if (root / "arms" / other / "complete.json").exists():
        summarize(root)


def summarize(root):
    """Serialize final report generation if both workers finish together."""
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    with (reports / ".summary.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _summarize(root)


def _summarize(root):
    """Never infer a winner from local metrics or omit reversals in PPL."""
    for arm in ("attention", "decoder"):
        if not (root / "arms" / arm / "complete.json").exists():
            raise ValueError("Both arms must complete before paper summary")
    states = [[torch.load(root / "arms" / arm / "layers" / f"layer_{i}.pt", weights_only=True)
               for i in range(36)] for arm in ("attention", "decoder")]
    if any(a["initial_signature"] != b["initial_signature"] for a, b in zip(*states, strict=True)):
        raise ValueError("The paired initial trainable tensors differ")
    if any(a["teacher_hashes"] != b["teacher_hashes"] for a, b in zip(*states, strict=True)):
        raise ValueError("The paired native-prefix inputs or decoder references differ")
    rows = []
    for name in ("palu", "attention_all_candidate", "attention_selected", "decoder_all_candidate", "decoder_selected"):
        metrics = _read(root / "diagnostics" / name / "results.json")["means"]
        ppl = _read(root / "downstream" / name / "complete.json")["ppl"]
        arm = name.split("_")[0]
        accepted = (sum(s["event"]["accepted"] for s in states[0 if arm == "attention" else 1])
                    if name.endswith("_selected") else "N/A")
        rows.append({"method": "PALU" if name == "palu" else arm + "-output refinement",
                     "selection": "initialization" if name == "palu" else name.split("_", 1)[1],
                     "accepted_layers": accepted, **metrics,
                     "wikitext2_ppl": ppl["wikitext2"], "c4_ppl": ppl["c4"]})
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    local_rows = []
    for name in ("palu", "archived_decoder", "attention_all_candidate", "attention_selected", "decoder_all_candidate", "decoder_selected"):
        local_rows.extend(_read(root / "diagnostics" / name / "results.json")["rows"])
    with (reports / "per_layer_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(local_rows[0]))
        writer.writeheader()
        writer.writerows(local_rows)
    gate_rows = [{"arm": arm, "layer": index,
                  **{key: state["event"][key] for key in ("initial_loss", "candidate_loss", "final_loss", "accepted",
                      "gradient_norm", "trainable_parameters", "elapsed_seconds", "optimizer_peak_gpu_gib")}}
                 for arm, arm_states in zip(("attention", "decoder"), states, strict=True)
                 for index, state in enumerate(arm_states)]
    with (reports / "acceptance.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(gate_rows[0]))
        writer.writeheader()
        writer.writerows(gate_rows)
    atomic_json(reports / "initial_parameters.json", {
        "paired_identical": True, "layers": [state["initial_signature"] for state in states[0]],
        "teacher_hashes": [state["teacher_hashes"] for state in states[0]]})
    archived_means = _read(root / "diagnostics/archived_decoder/results.json")["means"]
    atomic_json(reports / "fresh_vs_archived_decoder.json", {
        selection: {key: _read(root / "diagnostics" / f"decoder_{selection}" / "results.json")["means"][key]
                    - archived_means[key] for key in METRICS} for selection in ("selected", "all_candidate")})
    with (reports / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = "Method & Selection & Accepted / 36 & Attention error & Decoder error & Cosine & WT2 PPL & C4 PPL"
    latex = [r"\begin{tabular}{lllrrrrr}", r"\toprule", header + r" \\", r"\midrule"]
    for row in rows:
        values = [str(v).replace("_", r"\_") if not isinstance(v, float) else f"{v:.6f}" for v in row.values()]
        latex.append(" & ".join(values) + r" \\")
    latex += [r"\bottomrule", r"\end{tabular}"]
    (reports / "summary.tex").write_text("\n".join(latex)+"\n")
    differences = {selection: {task: _read(root / "downstream" / f"decoder_{selection}" / "complete.json")["ppl"][task]
                              - _read(root / "downstream" / f"attention_{selection}" / "complete.json")["ppl"][task]
                              for task in ("wikitext2", "c4")} for selection in ("selected", "all_candidate")}
    atomic_json(reports / "decoder_minus_attention_ppl.json", differences)
    (reports / "README.md").write_text(
        "# Paired decoder-objective ablation\n\nOne model (Qwen3-8B), one retained ratio (0.7), one training seed (1).\n\n"
        "Primary comparison: selected decoder versus selected attention, separately on WT2 and C4. "
        "decoder_minus_attention_ppl.json reports signed differences; negative favors decoder, positive favors attention. "
        "All-candidate results remove the common decoder-based selection gate. Do not hide ties or reversals. "
        "Local native-prefix preservation and fully compressed-prefix perplexity answer separate questions. "
        "Matched optimization steps, tokens and trainable parameters do not imply equal FLOPs or GPU time.\n")
    atomic_json(reports / "complete.json", {"status": "succeeded", "rows": rows, "differences": differences})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "worker", "summarize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--arm", choices=("attention", "decoder"))
    parser.add_argument("--cache-dir", default=str(Path.home()/".cache/huggingface/hub"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        prepare(root, args.summary, args.cache_dir)
    elif args.stage == "summarize":
        summarize(root)
    else:
        if args.arm is None:
            parser.error("worker requires --arm")
        destination = root / "arms" / args.arm
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / ".worker.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            failure = destination / "failed.json"
            if failure.exists():
                failure.replace(destination / f"failed_{time.time_ns()}.json")
            try:
                worker(root, args.arm, args.cache_dir)
            except Exception as exc:
                atomic_json(failure, {"error": repr(exc)})
                raise


if __name__ == "__main__":
    main()
