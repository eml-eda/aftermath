"""Held-out, teacher-prefix PALU/AfterMath layer-output diagnostics (no training)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from aftermath_kv.training.stief import _build_layer_kwargs, _forward_with_attention


class PreservationMetrics:
    """Global relative Frobenius errors and mean token-wise decoder cosine."""

    def __init__(self) -> None:
        self.sums = dict.fromkeys(("attention_error", "attention_norm", "decoder_error",
                                  "decoder_norm", "cosine", "tokens"), 0.)

    def update(self, reference, prediction, reference_attention, prediction_attention) -> None:
        for name, original, compressed in (("attention", reference_attention, prediction_attention),
                                            ("decoder", reference, prediction)):
            if original.shape != compressed.shape or not torch.isfinite(original).all() or not torch.isfinite(compressed).all():
                raise ValueError("Mismatched or non-finite diagnostic tensors")
            original, compressed = original.float(), compressed.float()
            self.sums[name + "_error"] += float((original.double() - compressed.double()).square().sum())
            self.sums[name + "_norm"] += float(original.double().square().sum())
        self.sums["cosine"] += float(F.cosine_similarity(reference.float(), prediction.float(), dim=-1, eps=1e-8).double().sum())
        self.sums["tokens"] += reference.numel() // reference.shape[-1]

    def result(self) -> dict:
        if not self.sums["tokens"] or min(self.sums["attention_norm"], self.sums["decoder_norm"]) <= 0:
            raise ValueError("Empty diagnostic or zero reference norm")
        return {"attention_relative_frobenius": math.sqrt(self.sums["attention_error"] / self.sums["attention_norm"]),
                "decoder_relative_frobenius": math.sqrt(self.sums["decoder_error"] / self.sums["decoder_norm"]),
                "decoder_cosine": self.sums["cosine"] / self.sums["tokens"],
                "tokens": int(self.sums["tokens"])}


@torch.no_grad()
def evaluate_layer_pair(source, target, inputs, *, config, family: str, layer_index: int,
                        device: torch.device, attention_mask=None, position_ids=None):
    """Both layers receive identical uncompressed-prefix inputs, all samples."""
    metrics = PreservationMetrics()
    propagated = torch.empty_like(inputs, device="cpu")
    source.to(device).eval()
    target.to(device).eval()
    try:
        for index, sample in enumerate(inputs):
            batch = sample[None].to(device)
            positions = position_ids if position_ids is not None else torch.arange(batch.shape[1], device=device)[None]
            kwargs = _build_layer_kwargs(source, batch, attention_mask, positions, layer_index, family, config)
            reference, ref_attention = _forward_with_attention(source, batch, kwargs)
            kwargs = _build_layer_kwargs(target, batch, attention_mask, positions, layer_index, family, config)
            prediction, pred_attention = _forward_with_attention(target, batch, kwargs)
            metrics.update(reference, prediction, ref_attention, pred_attention)
            propagated[index].copy_(reference[0].cpu())
    finally:
        source.cpu()
        target.cpu()
    return metrics.result(), propagated


def checkpoint_protocol(path: Path) -> tuple[dict, Path]:
    metadata = path / "palu_config.json"
    if not metadata.exists():
        metadata = path / "recalkv_config.json"
    payload = json.loads(metadata.read_text())
    if not payload.get("layers"):
        raise ValueError(f"Missing rank profile in {metadata}")
    return payload, metadata


def validate_pair(palu: dict, ours: dict) -> None:
    if palu["layers"] != ours["layers"]:
        raise ValueError("PALU/AfterMath must have identical per-layer K/V ranks and grouping")


def run(args) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from aftermath_kv.campaign.cache_composition import atomic_json, checkpoint_signature
    from aftermath_kv.runtime.loading import load_palu_model
    from aftermath_kv.training.palu import _capture_first_layer_inputs

    checkpoints = {"palu": args.palu.resolve(), "palu_decoder_refined": args.ours.resolve()}
    if args.recalkv:
        checkpoints["recalkv"] = args.recalkv.resolve()
    metadata = {key: checkpoint_protocol(path)[0] for key, path in checkpoints.items()}
    validate_pair(metadata["palu"], metadata["palu_decoder_refined"])
    if min(args.nsamples, args.seqlen) <= 0:
        raise ValueError("Sample count and sequence length must be positive")
    if args.dry_run:
        print(json.dumps({"model": args.model, "revision": args.revision,
                          "checkpoints": {key: str(path) for key, path in checkpoints.items()},
                          "nsamples": args.nsamples, "seqlen": args.seqlen,
                          "dataset": "wikitext-2-raw-v1 validation", "prefix": "uncompressed teacher",
                          "training": False}, indent=2))
        return
    if args.output.exists():
        raise FileExistsError("Choose a fresh diagnostic output directory; never overwrite evidence")
    for path in checkpoints.values():
        artifact = json.loads((path / "artifact.json").read_text())
        if artifact.get("model") != {"id": args.model, "revision": args.revision}:
            raise ValueError("Checkpoint and native model identity/revision must match")
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    loading = {"cache_dir": args.cache_dir, "local_files_only": args.offline,
               "dtype": dtype, "attn_implementation": "sdpa"}
    original = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, **loading).cpu().eval()
    if original.config.model_type not in {"llama", "qwen3"}:
        raise ValueError("This diagnostic currently supports Llama and Qwen3")
    original.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                              cache_dir=args.cache_dir, local_files_only=args.offline)
    from datasets import DownloadConfig, load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation",
                           cache_dir=args.dataset_cache_dir,
                           download_config=DownloadConfig(local_files_only=args.offline),
                           **({"revision": args.dataset_revision} if args.dataset_revision else {}))
    ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt", truncation=False).input_ids
    blocks = ids.shape[-1] // args.seqlen
    if blocks < args.nsamples:
        raise ValueError(f"Validation split has {blocks} nonoverlapping blocks, need {args.nsamples}")
    selected = torch.randperm(blocks, generator=torch.Generator().manual_seed(args.seed))[:args.nsamples]
    tokens = torch.cat([ids[:, int(i) * args.seqlen:(int(i) + 1) * args.seqlen] for i in selected])
    loader = [(sample[None], sample[None]) for sample in tokens]
    initial, mask, positions = _capture_first_layer_inputs(original, loader, num_samples=args.nsamples, device=device)
    protocol = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
                "num_layers": original.config.num_hidden_layers,
                "dataset": "wikitext-2-raw-v1", "split": "validation", "dataset_revision": args.dataset_revision,
                "dataset_fingerprint": dataset._fingerprint, "seed": args.seed,
                "sample_blocks": selected.tolist(), "nsamples": args.nsamples, "seqlen": args.seqlen,
                "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                "prefix": "uncompressed teacher; identical inputs for all methods",
                "attention_target": "self_attn output after output projection, before residual",
                "decoder_target": "complete decoder output, including residual and MLP",
                "attention_implementation": "sdpa", "use_cache": False,
                "checkpoints": {key: checkpoint_signature(path) for key, path in checkpoints.items()},
                "rank_profiles": {key: {"layers": value["layers"], "actual_ratio": value.get("actual_ratio")}
                                  for key, value in metadata.items()},
                "software": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic_json(args.output / "protocol.json", protocol)
    rows = []
    family = "qwen" if original.config.model_type == "qwen3" else "llama"
    for method, path in checkpoints.items():
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        for field in ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads"):
            if getattr(config, field) != getattr(original.config, field):
                raise ValueError(f"Native/checkpoint architecture mismatch: {field}")
        config.use_cache = False
        compressed = load_palu_model(str(path), config=config, palu_config=metadata[method], **loading).cpu().eval()
        inputs = initial
        for index, (source, target) in enumerate(zip(original.model.layers, compressed.model.layers, strict=True)):
            measured, inputs = evaluate_layer_pair(source, target, inputs, config=original.config,
                family=family, layer_index=index, device=device, attention_mask=mask, position_ids=positions)
            row = {"method": method, "layer": index, "samples": args.nsamples, **measured}
            rows.append(row)
            with (args.output / "layers.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)
        del compressed, inputs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    atomic_json(args.output / "results.json", {"status": "succeeded", "protocol": protocol, "rows": rows})
    from aftermath_kv.reporting.plot_layer_preservation import build

    build(args.output / "results.json", args.output / "figures")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--palu", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--recalkv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir")
    parser.add_argument("--dataset-cache-dir")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
