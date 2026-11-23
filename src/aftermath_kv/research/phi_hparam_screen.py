"""Resumable, layerwise Phi AfterMath optimizer screen on a single small GPU.

This is a local reconstruction screen, not an end-to-end benchmark. WikiText
validation is reserved for selection; benchmark test data is never read.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.data.calibration import get_cache_dirs, load_wikitext_dataset
from aftermath_kv.decomposition.palu import (
    GroupedLowRankProjection,
    allocate_uniform_ranks,
    fuse_value_projection,
    load_palu_config,
)
from aftermath_kv.models.modeling_phi3_compressed import (
    Phi3Float32RotaryEmbedding,
    Phi3PaluAttention,
    initialize_q_from_source,
)
from aftermath_kv.paths import module_file
from aftermath_kv.research.phi_fullrank_precision import full_rank_factors
from aftermath_kv.training.losses import reconstruction_loss


@dataclass(frozen=True)
class Trial:
    learning_rate: float = 1e-5
    steps: int = 64
    batch_size: int = 4
    scope: str = "all"
    output_lr_scale: float = 1.0
    loss: str = "layer_normalized"
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    seed: int = 2

    @property
    def id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def nonoverlapping_windows(
    tokens: torch.Tensor, count: int, length: int, seed: int,
) -> torch.Tensor:
    """Sample aligned blocks without replacement or overlapping token positions."""
    if length <= 0 or count <= 0:
        raise ValueError("Window length and count must be positive")
    tokens = tokens.flatten()
    blocks = len(tokens) // length
    if count <= 0 or length <= 0 or count > blocks:
        raise ValueError(f"Requested {count} x {length} tokens; only {blocks} blocks available")
    indices = torch.randperm(blocks, generator=torch.Generator().manual_seed(seed))[:count]
    return torch.stack([tokens[int(index) * length : (int(index) + 1) * length] for index in indices])


def parameter_groups(layer: torch.nn.Module, trial: Trial) -> list[dict]:
    """Keep Q, MLP, norms, and the unused V reconstruction factor frozen."""
    layer.requires_grad_(False)
    attention = layer.self_attn
    key = [attention.k_proj.down.weight]
    value = [attention.v_proj.down.weight]
    if trial.scope != "encoders":
        key.append(attention.k_proj.up)
    if trial.scope not in {"all", "key", "encoders"}:
        raise ValueError(f"Unknown trainable scope: {trial.scope}")
    groups = [{"params": key, "lr": trial.learning_rate}]
    if trial.scope != "key":
        groups.append({"params": value, "lr": trial.learning_rate})
    if trial.scope == "all":
        groups.append({"params": [attention.o_proj.weight],
                       "lr": trial.learning_rate * trial.output_lr_scale})
    for group in groups:
        for parameter in group["params"]:
            parameter.requires_grad_(True)
    return groups


def _json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _forward(layer, inputs: torch.Tensor, rotary):
    positions = torch.arange(inputs.shape[1], device=inputs.device).unsqueeze(0)
    result = layer(
        inputs, attention_mask=None, position_ids=positions,
        position_embeddings=rotary(inputs, positions), use_cache=False,
    )
    return result if isinstance(result, torch.Tensor) else result[0]


@torch.no_grad()
def measure(layer, inputs, references, rotary, device, dtype, batch_size=1) -> dict[str, float]:
    layer.to(device=device, dtype=dtype).eval()
    sums = dict(loss=0.0, relative_l2=0.0, cosine=0.0)
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size].to(device=device, dtype=dtype)
        reference = references[start : start + batch_size].to(device=device, dtype=torch.float32)
        prediction = _forward(layer, batch, rotary).float()
        values = {
            "loss": reconstruction_loss(reference, prediction, "layer_normalized"),
            "relative_l2": reconstruction_loss(reference, prediction, "relative"),
            "cosine": torch.nn.functional.cosine_similarity(
                reference.flatten(1), prediction.flatten(1), dim=1,
            ).mean(),
        }
        for key, value in values.items():
            if not torch.isfinite(value):
                raise FloatingPointError(f"Non-finite validation {key}")
            sums[key] += float(value) * len(batch)
    return {key: value / len(inputs) for key, value in sums.items()}


def _attention(source, config, index, ranks, covariance, device):
    attention = Phi3PaluAttention(config, index, ranks).to(dtype=torch.bfloat16)
    _, key, value = initialize_q_from_source(attention, source.self_attn)
    group_dim = config.num_key_value_heads // len(ranks["k"]) * attention.head_dim
    for name, linear in (("k", key), ("v", value)):
        up, down = full_rank_factors(linear.weight, covariance, group_dim, device=device)
        rank = ranks[name][0]
        projection = GroupedLowRankProjection(
            config.hidden_size, group_dim, ranks[name],
        ).to(dtype=torch.bfloat16)
        with torch.no_grad():
            projection.up.copy_(up[:, :, :rank])
            projection.down.weight.copy_(down[:, :rank].reshape(-1, config.hidden_size))
        setattr(attention, f"{name}_proj", projection)
    fuse_value_projection(attention, source.self_attn.o_proj, attention.v_proj)
    return attention


def prepare(
    model: torch.nn.Module, args: argparse.Namespace, ranks: list[dict],
    rotary: torch.nn.Module, device: torch.device,
) -> None:
    """Cache native-prefix inputs and identical initialization once per layer."""
    root = args.output_dir / "cache"
    if all((root / f"layer_{index}.pt").exists() for index in args.layers):
        return
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
    )
    datasets_cache, _ = get_cache_dirs(str(args.cache_dir))
    windows = []
    for split, count in (("train", args.calibration_samples + args.train_samples),
                         ("validation", args.validation_samples)):
        dataset = load_wikitext_dataset(
            "wikitext-2-raw-v1", split=split, cache_dir=datasets_cache,
        )
        tokens = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids
        windows.append(nonoverlapping_windows(tokens, count, args.sequence_length, args.seed))
    tokens = torch.cat(windows)
    with torch.no_grad():
        hidden = model.model.embed_tokens(tokens).detach()
    c, t = args.calibration_samples, args.train_samples
    for index, source in enumerate(model.model.layers[: max(args.layers) + 1]):
        started = time.monotonic()
        source.to(device=device).eval()
        output = torch.empty_like(hidden)
        with torch.no_grad():
            for j in range(len(hidden)):
                output[j].copy_(_forward(source, hidden[j : j + 1].to(device), rotary)[0])
        path = root / f"layer_{index}.pt"
        if index in args.layers and not path.exists():
            covariance = torch.zeros(config_size := model.config.hidden_size, config_size,
                                     device=device, dtype=torch.float32)
            with torch.no_grad():
                for sample in hidden[:c]:
                    normalized = source.input_layernorm(
                        sample[: args.calibration_length].to(device),
                    ).float()
                    covariance.add_(normalized.T @ normalized)
                covariance.div_(c * args.calibration_length)
            source.to(dtype=torch.float32)
            references = torch.empty(hidden[c:].shape, dtype=torch.float32)
            with torch.no_grad():
                for j, sample in enumerate(hidden[c:]):
                    references[j].copy_(_forward(source, sample[None].to(device).float(), rotary)[0])
            source.to(device="cpu", dtype=torch.bfloat16)
            attention = _attention(source, model.config, index, ranks[index], covariance, device)
            data = {
                "train_inputs": hidden[c : c + t].clone(),
                "train_references": references[:t].clone(),
                "validation_inputs": hidden[c + t :].clone(),
                "validation_references_fp32": references[t:].clone(),
                "validation_references_bf16": output[c + t :].clone(),
                "attention": attention.state_dict(), "ranks": ranks[index],
            }
            root.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            torch.save(data, temporary)
            temporary.replace(path)
            del references, attention, covariance, data
        source.to(device="cpu", dtype=torch.bfloat16)
        hidden = output
        torch.cuda.empty_cache()
        print(f"Prepared native layer {index}/{max(args.layers)} in "
              f"{time.monotonic() - started:.1f}s", flush=True)


def train_trial(
    target: torch.nn.Module, data: dict, trial: Trial, rotary: torch.nn.Module,
    device: torch.device,
) -> dict:
    started = time.monotonic()
    torch.manual_seed(trial.seed)
    target.to(device=device, dtype=torch.float32).eval()
    groups = parameter_groups(target, trial)
    parameters = [parameter for group in groups for parameter in group["params"]]
    train_inputs, train_refs = data["train_inputs"], data["train_references"]
    val_inputs = data["validation_inputs"]
    # Measure BF16 with a copy: casting the live optimizer parameters to BF16
    # and back would irreversibly round their FP32 values.
    def bf16_metrics():
        deployed = copy.deepcopy(target).to(dtype=torch.bfloat16).requires_grad_(False)
        try:
            return measure(deployed, val_inputs, data["validation_references_bf16"],
                           rotary, device, torch.bfloat16)
        finally:
            del deployed

    before_bf16 = bf16_metrics()
    before_fp32 = measure(target, val_inputs, data["validation_references_fp32"],
                          rotary, device, torch.float32)
    initial_train = measure(target, train_inputs, train_refs, rotary, device, torch.float32)["loss"]
    optimizer = torch.optim.AdamW(groups, weight_decay=trial.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=trial.steps)
    generator = torch.Generator().manual_seed(trial.seed)
    # Materialize a sequence stream so a partial final batch never drops data
    # and each epoch is shuffled identically across trials with the same seed.
    needed = trial.steps * trial.batch_size
    indices = []
    while len(indices) < needed:
        indices.extend(torch.randperm(len(train_inputs), generator=generator).tolist())
    max_gradient = 0.0
    trace = []
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    for step in range(trial.steps):
        ids = indices[step * trial.batch_size : (step + 1) * trial.batch_size]
        batch = train_inputs[ids].to(device=device, dtype=torch.float32)
        reference = train_refs[ids].to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss = reconstruction_loss(reference, _forward(target, batch, rotary), trial.loss)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, trial.gradient_clip, error_if_nonfinite=True)
        max_gradient = max(max_gradient, float(norm))
        optimizer.step()
        scheduler.step()
        if step == 0 or (step + 1) % 16 == 0 or step + 1 == trial.steps:
            trace.append({"step": step + 1, "loss": float(loss.detach()), "gradient_norm": float(norm)})
    final_train = measure(target, train_inputs, train_refs, rotary, device, torch.float32)["loss"]
    after_bf16 = bf16_metrics()
    after_fp32 = measure(target, val_inputs, data["validation_references_fp32"],
                         rotary, device, torch.float32)
    # Record the raw candidate as well as the existing production rollback rule.
    accepted = final_train < initial_train
    deployed_loss = after_bf16["loss"] if accepted else before_bf16["loss"]
    return {
        "status": "succeeded", "trial_id": trial.id, **asdict(trial),
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "sequences_seen": needed, "training_tokens": needed * train_inputs.shape[1],
        "initial_train_loss": initial_train, "final_train_loss": final_train,
        "production_accepted": accepted,
        "initial_validation_bf16": before_bf16, "candidate_validation_bf16": after_bf16,
        "initial_validation_fp32": before_fp32, "candidate_validation_fp32": after_fp32,
        "deployed_validation_loss_ratio": deployed_loss / max(before_bf16["loss"], 1e-12),
        "max_gradient_norm": max_gradient, "trace": trace,
        "elapsed_seconds": time.monotonic() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
    }


def aggregate(trials: list[Trial], root: Path, layers: list[int]) -> list[dict]:
    rows = []
    for trial in dict.fromkeys(trials):
        results = []
        for index in layers:
            path = root / "trials" / trial.id / f"layer_{index}.json"
            if path.exists():
                results.append(json.loads(path.read_text()))
        valid = len(results) == len(layers) and all(row["status"] == "succeeded" for row in results)
        rows.append({
            "trial_id": trial.id, **asdict(trial), "complete_layers": len(results),
            "status": "succeeded" if valid else "incomplete_or_failed",
            "mean_validation_loss_ratio": sum(
                row.get("deployed_validation_loss_ratio", 1) for row in results
            ) / len(layers) if valid else None,
            "accepted_layers": sum(row.get("production_accepted", False) for row in results),
            "elapsed_seconds": sum(row.get("elapsed_seconds", 0) for row in results),
        })
    return rows


def winners(trials: list[Trial], root: Path, layers: list[int], count: int = 1) -> list[Trial]:
    rows = aggregate(trials, root, layers)
    valid = [row for row in rows if row["status"] == "succeeded"]
    if not valid:
        raise RuntimeError("No complete candidate; inspect per-trial failure reports")
    valid.sort(key=lambda row: (row["mean_validation_loss_ratio"], row["steps"], row["trial_id"]))
    by_id = {trial.id: trial for trial in trials}
    return [by_id[row["trial_id"]] for row in valid[:count]]


def run(args: argparse.Namespace) -> None:
    if not 0 < args.ratio <= 1 or min(args.sequence_length, args.calibration_length,
                                    args.calibration_samples, args.train_samples,
                                    args.validation_samples) <= 0:
        raise ValueError("Ratio must be in (0, 1]; lengths and sample counts must be positive")
    if args.calibration_length > args.sequence_length:
        raise ValueError("Calibration length cannot exceed update sequence length")
    plan = {
        "learning_rates": [1e-6, 3e-6, 1e-5, 3e-5],
        "steps": [16, 64, 256], "batch_sizes": [1, 4, 8],
        "scopes": ["all", "key", "encoders"], "output_lr_scales": [1.0, 0.1],
        "losses": ["layer_normalized", "relative", "per_token"],
        "ranking": "mean held-out BF16 loss / initial PALU loss across all selected layers",
        "warning": "Local screen only; validate finalists end-to-end before adoption",
    }
    if args.dry_run:
        print(json.dumps({**vars(args), "plan": plan}, default=str, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Real Phi screening requires CUDA; CPU unit tests use tiny Phi fixtures")
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = {key: value for key, value in vars(args).items()
                if key not in {"dry_run", "cpu_threads", "device"}}
    identity = json.loads(json.dumps(identity, default=str))
    if args.rank_config:
        identity["rank_config_sha256"] = hashlib.sha256(args.rank_config.read_bytes()).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dependencies = {
        name: hashlib.sha256((module_file(name)).read_bytes()).hexdigest()
        for name in (
            "aftermath_kv.decomposition.palu", "aftermath_kv.models.modeling_phi3_compressed",
            "aftermath_kv.models.attention", "aftermath_kv.models.attention_layout",
            "aftermath_kv.research.phi_fullrank_precision", "aftermath_kv.training.losses",
            "aftermath_kv.data.calibration",
        )
    }
    manifest = args.output_dir / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if (previous["identity"] != identity or previous["script_sha256"] != script_hash
                or previous.get("dependency_sha256") != dependencies):
            raise ValueError("Screen config/code changed; use a new --output-dir to preserve provenance")
    else:
        _json(manifest, {
            "identity": identity, "plan": plan, "script_sha256": script_hash,
            "dependency_sha256": dependencies,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
            "initialization": "GPU FP32 covariance SVD, BF16 factors and value folding",
            "rank_source": "provided_manifest" if args.rank_config else "uniform_screen_only",
            "splits": {"initialization": "train disjoint blocks", "update": "train disjoint blocks",
                       "selection": "validation", "test": "never loaded"},
        })
    _json(args.output_dir / "status.json", {"status": "preparing", "output_dir": str(args.output_dir)})
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, cache_dir=args.cache_dir,
                                       attn_implementation="sdpa")
    if config.model_type != "phi3" or config.sliding_window is not None:
        raise ValueError("This screen supports Phi3/Phi4 full causal attention only")
    if not args.layers or min(args.layers) < 0 or max(args.layers) >= config.num_hidden_layers:
        raise ValueError("Invalid representative layers")
    if args.sequence_length > config.max_position_embeddings:
        raise ValueError("Update length exceeds the model context limit")
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    if args.rank_config:
        payload = load_palu_config(args.rank_config)
        ranks = payload["layers"]
        if (payload["method"] != "palu" or len(ranks) != config.num_hidden_layers
                or payload["head_group_size"] != args.head_group_size
                or not math.isclose(payload["requested_ratio"], args.ratio, abs_tol=1e-6)):
            raise ValueError("Rank manifest layer count, head grouping, or ratio differs")
    else:
        ranks, actual = allocate_uniform_ranks(
            config.num_hidden_layers, target_ratio=args.ratio, num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim, group_size=args.head_group_size, block_size=8,
        )
        ranks = [layer.to_dict() for layer in ranks]
        print(f"Uniform screening cache ratio: {actual:.4f}; not Fisher allocation", flush=True)
    groups = config.num_key_value_heads // args.head_group_size
    width = args.head_group_size * head_dim
    for layer in ranks:
        for kind in ("k", "v"):
            if (len(layer[kind]) != groups or len(set(layer[kind])) != 1
                    or min(layer[kind]) <= 0 or max(layer[kind]) > width):
                raise ValueError("Expected uniform ranks within each PALU head group")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=config, revision=args.revision, cache_dir=args.cache_dir,
        dtype=torch.bfloat16, device_map="cpu",
    ).eval().requires_grad_(False)
    model.config.use_cache = False
    rotary = Phi3Float32RotaryEmbedding(config=config).to(device)
    prepare(model, args, ranks, rotary, device)
    tried = []

    def evaluate(stage, candidates):
        for trial in dict.fromkeys(candidates):
            if trial not in tried:
                tried.append(trial)
            for index in args.layers:
                path = args.output_dir / "trials" / trial.id / f"layer_{index}.json"
                if path.exists():
                    continue
                _json(args.output_dir / "status.json", {
                    "status": "running", "stage": stage, "trial": asdict(trial), "layer": index,
                })
                print(f"[{stage}] layer={index} trial={trial.id} {asdict(trial)}", flush=True)
                target = data = None
                try:
                    data = torch.load(args.output_dir / "cache" / f"layer_{index}.pt",
                                      map_location="cpu", weights_only=True)
                    target = copy.deepcopy(model.model.layers[index])
                    target.self_attn = Phi3PaluAttention(config, index, data["ranks"])
                    target.self_attn.load_state_dict(data["attention"])
                    result = train_trial(target, data, trial, rotary, device)
                except (RuntimeError, FloatingPointError) as error:
                    result = {"status": "failed", "error": str(error),
                              "traceback": traceback.format_exc(), "trial_id": trial.id, **asdict(trial)}
                    print(f"FAILED layer={index}: {error}", flush=True)
                finally:
                    del target, data
                    torch.cuda.empty_cache()
                _json(path, {**result, "layer": index, "stage": stage})
            rows = aggregate(tried, args.output_dir, args.layers)
            with (args.output_dir / "summary.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        best = winners(tried, args.output_dir, args.layers)[0]
        _json(args.output_dir / "best_local_recipe.json", {
            "trial": asdict(best), "trial_id": best.id, "stage": stage,
            "scope": "local validation only; requires full-model held-out and benchmark validation",
        })

    baseline = Trial(seed=args.seed)
    if args.smoke:
        evaluate("smoke", [replace(baseline, learning_rate=lr, steps=2, batch_size=1)
                           for lr in (1e-5, 3e-5)])
    else:
        rates = [replace(baseline, learning_rate=lr) for lr in plan["learning_rates"]]
        evaluate("learning_rate", rates)
        best_rates = winners(rates, args.output_dir, args.layers, 2)
        evaluate("duration", [replace(trial, steps=steps) for trial in best_rates for steps in (16, 256)])
        lr_winner = best_rates[0]
        evaluate("batch_matched_256_sequences", [
            replace(lr_winner, batch_size=batch, steps=256 // batch) for batch in (1, 8)
        ])
        current = winners(tried, args.output_dir, args.layers)[0]
        evaluate("trainable_factors", [replace(current, scope=scope) for scope in ("key", "encoders")]
                 + [replace(current, output_lr_scale=0.1)])
        current = winners(tried, args.output_dir, args.layers)[0]
        evaluate("objective", [replace(current, loss=loss) for loss in ("relative", "per_token")])
        current = winners(tried, args.output_dir, args.layers)[0]
        evaluate("stability", [replace(current, gradient_clip=0.1),
                               replace(current, weight_decay=1e-4)])
    rows = aggregate(tried, args.output_dir, args.layers)
    _json(args.output_dir / "status.json", {
        "status": "complete" if all(row["status"] == "succeeded" for row in rows)
        else "complete_with_failures", "trials": len(rows), "layers_per_trial": len(args.layers),
        "failed_trials": sum(row["status"] != "succeeded" for row in rows),
    })
    print(f"Reports: {args.output_dir}/summary.csv", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", default="932b33c0ec9ca189badeb22480721a8de9d0e006")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phi4-palu-hparam-screen-v2"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ratio", type=float, default=0.7)
    parser.add_argument("--rank-config", type=Path)
    parser.add_argument("--head-group-size", type=int, default=5)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 10, 20, 30, 39])
    parser.add_argument("--calibration-samples", type=int, default=32)
    parser.add_argument("--calibration-length", type=int, default=1024)
    parser.add_argument("--train-samples", type=int, default=32)
    parser.add_argument("--validation-samples", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Two 2-step trials; set small data/layers too")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
