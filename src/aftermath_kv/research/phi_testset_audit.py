"""Matched Phi-4 WikiText test-set audit for saved PALU artifacts."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.data.evaluation import get_eval_loaders
from aftermath_kv.decomposition.palu import load_palu_config
from aftermath_kv.research.phi_equivalence import _metrics, build_saved_attention
from aftermath_kv.research.phi_fullrank_precision import _run


def chunk_losses(model: nn.Module, ids: torch.Tensor) -> tuple[float, float]:
    """Return campaign BF16-logit CE and an FP32-logit CE on identical logits."""
    with torch.inference_mode():
        hidden = model.model(ids)[0]
        logits = model.lm_head(hidden)[:, :-1].contiguous()
        labels = ids[:, 1:].contiguous()
        campaign = nn.functional.cross_entropy(
            logits.view(-1, logits.shape[-1]), labels.view(-1)
        )
        fp32 = nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1)
        )
    return float(campaign.float()), float(fp32)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(args: argparse.Namespace) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        attn_implementation="sdpa",
    )
    if config.model_type != "phi3":
        raise ValueError("Expected a Phi3-family checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir
    )
    testenc = get_eval_loaders("wikitext2", tokenizer, seqlen=args.sequence_length)
    all_ids = testenc.input_ids
    total_chunks = all_ids.numel() // args.sequence_length
    chunk_count = min(total_chunks, args.limit) if args.limit else total_chunks
    if chunk_count <= 0:
        raise ValueError("WikiText test set contains no full evaluation chunks")
    print(f"Testing {chunk_count}/{total_chunks} WikiText chunks", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
        config=config, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    model.config.use_cache = False
    original_attentions = [layer.self_attn for layer in model.model.layers]
    chunks = [
        all_ids[:, index * args.sequence_length : (index + 1) * args.sequence_length]
        for index in range(chunk_count)
    ]
    rows: list[dict] = []
    losses: dict[str, list[float]] = {}
    artifact_dirs = {"fisher": Path(args.fisher_dir), "uniform": Path(args.uniform_dir)}
    for name in ("native", "fisher", "uniform"):
        print(f"evaluating {name}", flush=True)
        try:
            if name != "native":
                artifact = artifact_dirs[name]
                payload = load_palu_config(artifact)
                states = torch.load(
                    artifact / "phi3_attention_state.pt", map_location="cpu", weights_only=True
                )
                if len(states) != len(original_attentions):
                    raise ValueError(f"{name} artifact has the wrong layer count")
                for index, layer in enumerate(model.model.layers):
                    target = build_saved_attention(
                        original_attentions[index], config, index,
                        payload["layers"][index], states[index],
                    )
                    target.fuse_compact_projection()
                    layer.self_attn = target
            losses[name] = []
            for index, chunk in enumerate(chunks):
                campaign, fp32 = chunk_losses(model, chunk.to(device))
                losses[name].append(campaign)
                rows.append({
                    "model": name, "chunk": index,
                    "campaign_nll": campaign, "fp32_nll": fp32,
                    "campaign_vs_fp32_nll": campaign - fp32,
                    "first_token": int(chunk[0, 0]), "last_token": int(chunk[0, -1]),
                })
                if (index + 1) % 10 == 0 or index + 1 == chunk_count:
                    print(f"{name}: {index + 1}/{chunk_count}", flush=True)
                    _write_csv(output / "test_chunks.csv", rows)
        finally:
            for layer, source in zip(model.model.layers, original_attentions, strict=True):
                layer.self_attn = source
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summary = []
    for name in ("native", "fisher", "uniform"):
        mean_nll = sum(losses[name]) / len(losses[name])
        summary.append({
            "model": name, "chunks": chunk_count, "campaign_nll": mean_nll,
            "campaign_ppl": math.exp(mean_nll),
            "delta_nll_vs_native": mean_nll - sum(losses["native"]) / chunk_count,
        })
    _write_csv(output / "test_summary.csv", summary)
    print(json.dumps(summary, indent=2), flush=True)
    worst = max(
        range(chunk_count),
        key=lambda index: losses["fisher"][index] - losses["native"][index],
    )
    print(f"Worst Fisher-native NLL gap is chunk {worst}", flush=True)
    native_nll, native_layers, _ = _run(model, [chunks[worst]])
    layer_rows = []
    for name in ("fisher", "uniform"):
        artifact = artifact_dirs[name]
        payload = load_palu_config(artifact)
        states = torch.load(
            artifact / "phi3_attention_state.pt", map_location="cpu", weights_only=True
        )
        try:
            for index, layer in enumerate(model.model.layers):
                target = build_saved_attention(
                    original_attentions[index], config, index,
                    payload["layers"][index], states[index],
                )
                target.fuse_compact_projection()
                layer.self_attn = target
            _, layers, _ = _run(model, [chunks[worst]])
            for layer_index in range(len(original_attentions)):
                metrics = _metrics(native_layers[layer_index], layers[layer_index])
                layer_rows.append({
                    "model": name, "chunk": worst, "layer": layer_index,
                    "relative_l2": metrics["relative_l2"],
                    "cosine_similarity": metrics["cosine_similarity"],
                })
        finally:
            for layer, source in zip(model.model.layers, original_attentions, strict=True):
                layer.self_attn = source
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _write_csv(output / "worst_chunk_layers.csv", layer_rows)
    (output / "metadata.json").write_text(json.dumps({
        "model": args.model, "revision": args.revision,
        "sequence_length": args.sequence_length, "total_chunks": total_chunks,
        "evaluated_chunks": chunk_count, "worst_fisher_chunk": worst,
        "native_worst_chunk_nll": native_nll,
    }, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--fisher_dir", required=True)
    parser.add_argument("--uniform_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sequence_length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates every test chunk")
    return parser.parse_args()


if __name__ == "__main__":
    audit(parse_args())
