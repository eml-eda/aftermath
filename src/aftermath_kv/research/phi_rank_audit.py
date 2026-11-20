"""Audit Phi PALU rank allocation and pre-export versus reloaded inference."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.models.modeling_phi3_compressed import Phi3PaluAttention
from aftermath_kv.research.phi_equivalence import _metrics, build_saved_attention
from aftermath_kv.research.phi_fullrank_precision import _run


def rank_profile(payload: dict, *, head_dim: int) -> list[dict[str, int | float]]:
    group_dim = int(payload["head_group_size"]) * head_dim
    rows = []
    for layer_index, layer in enumerate(payload["layers"]):
        for pathway in ("k", "v"):
            ranks = [int(rank) for rank in layer[pathway]]
            rows.append({
                "layer": layer_index, "pathway": pathway,
                "minimum_rank": min(ranks), "maximum_rank": max(ranks),
                "mean_rank": sum(ranks) / len(ranks),
                "minimum_group_ratio": min(ranks) / group_dim,
                "mean_group_ratio": sum(ranks) / (len(ranks) * group_dim),
            })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_pre_export_snapshot(
    model, *, model_id: str, revision: str | None, cache_dir: str, path: Path,
) -> None:
    """Evaluate the actual in-memory built model immediately before serialization."""
    loader, _ = get_loaders(
        "wikitext2", nsamples=2, seed=11, seqlen=2048,
        model=model_id, cache_dir=cache_dir, revision=revision,
    )
    batches = [entry[0].cpu() for entry in loader[:2]]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    previous_use_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        nll, layers, _ = _run(model, batches)
    finally:
        model.config.use_cache = previous_use_cache
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "batches": batches, "nll": nll, "layers": layers,
        "model_id": model_id, "revision": revision,
    }, path)
    print(f"Pre-export Phi NLL={nll:.6f}, PPL={math.exp(nll):.4f}", flush=True)
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()


def audit(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        attn_implementation="eager",
    )
    if config.model_type != "phi3":
        raise ValueError("Expected Phi3-family model")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        config=config, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    model.config.use_cache = False
    original_attentions = [layer.self_attn for layer in model.model.layers]
    snapshots = {}
    for name in ("fisher", "uniform"):
        snapshot = torch.load(
            Path(args.snapshot_dir) / f"{name}_pre_export.pt",
            map_location="cpu", weights_only=True,
        )
        if snapshot["model_id"] != args.model or snapshot["revision"] != args.revision:
            raise ValueError(f"{name} snapshot model identity differs from the audit model")
        snapshots[name] = snapshot
    batches = snapshots["fisher"]["batches"]
    if any(not torch.equal(a, b) for a, b in zip(batches, snapshots["uniform"]["batches"], strict=True)):
        raise ValueError("Fisher and uniform snapshots used different evaluation tokens")
    native_nll, native_layers, _ = _run(model, batches)
    results = [{
        "allocation": "native", "mode": "native", "nll": native_nll,
        "perplexity": math.exp(native_nll), "pre_export_nll_delta": "",
        "max_layer_error_vs_native": 0.0, "max_layer_error_vs_pre_export": "",
        "first_layer_over_1pct_vs_native": "",
    }]
    for name, directory in (("fisher", args.fisher_dir), ("uniform", args.uniform_dir)):
        artifact = Path(directory)
        payload = load_palu_config(artifact)
        states = torch.load(
            artifact / "phi3_attention_state.pt", map_location="cpu", weights_only=True
        )
        if len(states) != len(original_attentions):
            raise ValueError(f"{name} artifact has the wrong layer count")
        head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        _write_csv(output / f"rank_profile_{name}.csv", rank_profile(payload, head_dim=head_dim))
        pre_export = snapshots[name]
        results.append({
            "allocation": name, "mode": "pre_export", "nll": pre_export["nll"],
            "perplexity": math.exp(pre_export["nll"]), "pre_export_nll_delta": 0.0,
            "max_layer_error_vs_native": max(
                _metrics(native_layers[index], layer)["relative_l2"]
                for index, layer in pre_export["layers"].items()
            ),
            "max_layer_error_vs_pre_export": 0.0,
            "first_layer_over_1pct_vs_native": "",
        })
        for mode in ("reloaded_unfused", "reloaded_fused"):
            print(f"evaluating {name} {mode}", flush=True)
            try:
                for index, layer in enumerate(model.model.layers):
                    target: Phi3PaluAttention = build_saved_attention(
                        original_attentions[index], config, index, payload["layers"][index],
                        states[index],
                    )
                    if mode == "reloaded_fused":
                        target.fuse_compact_projection()
                    layer.self_attn = target
                nll, layers, native_errors = _run(model, batches, native_layers)
                pre_errors = {
                    index: _metrics(pre_export["layers"][index], layer)["relative_l2"]
                    for index, layer in layers.items()
                }
                row = {
                    "allocation": name, "mode": mode, "nll": nll,
                    "perplexity": math.exp(nll),
                    "pre_export_nll_delta": nll - pre_export["nll"],
                    "max_layer_error_vs_native": max(native_errors.values()),
                    "max_layer_error_vs_pre_export": max(pre_errors.values()),
                    "first_layer_over_1pct_vs_native": next(
                        (index for index, error in native_errors.items() if error > 0.01), ""
                    ),
                }
                results.append(row)
                (output / f"layer_errors_{name}_{mode}.json").write_text(
                    json.dumps({
                        "vs_native": native_errors, "vs_pre_export": pre_errors,
                    }, indent=2) + "\n"
                )
                print(json.dumps(row), flush=True)
            finally:
                for layer, source in zip(model.model.layers, original_attentions, strict=True):
                    layer.self_attn = source
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            _write_csv(output / "rank_audit.csv", results)
    print(f"Reports: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--fisher_dir", required=True)
    parser.add_argument("--uniform_dir", required=True)
    parser.add_argument("--snapshot_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    audit(parse_args())
