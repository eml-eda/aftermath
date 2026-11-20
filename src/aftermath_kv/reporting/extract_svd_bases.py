#!/usr/bin/env python3
"""
Extract and save full-rank SVD bases for all decoder layers.

Supports both Llama and Qwen3, with optional sharded multi-GPU loading.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.eigen_attn import _build_layer_kwargs, _extract_hidden_states
from aftermath_kv.decomposition.svd import (
    decompose_llama_layer,
    decompose_phi3_layer,
    decompose_qwen_layer,
)
from aftermath_kv.runtime.loading import attention_head_dim


def get_model_family(model_name_or_path: str, config) -> str:
    model_type = getattr(config, "model_type", "").lower()
    if "qwen" in model_type or "qwen" in model_name_or_path.lower():
        return "qwen"
    if model_type == "phi3" or "phi-4" in model_name_or_path.lower():
        return "phi3"
    return "llama"


def parse_device_ids(device_str: str) -> list[int]:
    device_ids = []
    for part in str(device_str).split(","):
        part = part.strip()
        if part:
            device_ids.append(int(part))
    return device_ids


def build_max_memory(device_ids: list[int]) -> dict[int, str]:
    max_memory = {}
    for dev_id in device_ids:
        props = torch.cuda.get_device_properties(dev_id)
        total_gib = max(1, int(props.total_memory * 0.9 / (1024 ** 3)))
        max_memory[dev_id] = f"{total_gib}GiB"
    return max_memory


def normalize_device_ref(device_ref):
    if device_ref in (None, "cpu", "disk"):
        return None
    if isinstance(device_ref, int):
        return torch.device(f"cuda:{device_ref}")
    if isinstance(device_ref, str):
        return torch.device(device_ref)
    if isinstance(device_ref, torch.device):
        return device_ref
    raise TypeError(f"Unsupported device map entry: {device_ref!r}")


def get_input_device(model, fallback_device: torch.device) -> torch.device:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for module_name in ("model.embed_tokens", "transformer.embed_tokens"):
            resolved = normalize_device_ref(hf_device_map.get(module_name))
            if resolved is not None:
                return resolved
        for device_name in hf_device_map.values():
            resolved = normalize_device_ref(device_name)
            if resolved is not None:
                return resolved
    return fallback_device


def get_layer_device(model, layer_idx: int) -> torch.device:
    return next(model.model.layers[layer_idx].parameters()).device


def load_model(args):
    config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir, revision=args.revision)
    model_family = get_model_family(args.model, config)

    if torch.cuda.is_available():
        if args.multigpu:
            device_ids = parse_device_ids(args.devices) if args.devices else list(range(torch.cuda.device_count()))
            if len(device_ids) < 2:
                raise ValueError("--multigpu requires at least two CUDA devices")
            fallback_device = torch.device(f"cuda:{device_ids[0]}")
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                config=config,
                torch_dtype=(torch.bfloat16 if model_family == "phi3" else torch.float16),
                device_map="balanced",
                max_memory=build_max_memory(device_ids),
                cache_dir=args.cache_dir,
                revision=args.revision,
            )
        else:
            fallback_device = torch.device(f"cuda:{args.device}")
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                config=config,
                torch_dtype=(torch.bfloat16 if model_family == "phi3" else torch.float16),
                device_map=str(fallback_device),
                cache_dir=args.cache_dir,
                revision=args.revision,
            )
    else:
        fallback_device = torch.device("cpu")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            config=config,
            torch_dtype=torch.float32,
            device_map="cpu",
            cache_dir=args.cache_dir,
            revision=args.revision,
        )

    model.eval()
    input_device = get_input_device(model, fallback_device)
    return model, config, model_family, input_device


def extract_svd_bases(args):
    model, config, model_family, input_device = load_model(args)
    decompose_layer = {
        "llama": decompose_llama_layer,
        "qwen": decompose_qwen_layer,
        "phi3": decompose_phi3_layer,
    }[model_family]

    print("=" * 70)
    print("Extracting SVD bases")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Model family: {model_family}")
    print(f"Calibration: {args.calib_dataset}, nsamples={args.nsamples}, seqlen={args.seqlen}, seed={args.seed}")
    print(f"Output: {args.output_dir}")
    print(f"Input device: {input_device}")
    if getattr(model, "hf_device_map", None) is not None:
        print(f"Resolved HF device map: {model.hf_device_map}")
    print("=" * 70)

    num_kv_heads = config.num_key_value_heads
    head_dim = attention_head_dim(config)
    layers = model.model.layers
    num_layers = len(layers)
    dtype = next(model.parameters()).dtype

    cache_dataloader = None
    if args.cache_dir:
        identity = json.dumps(
            {
                "model": args.model,
                "revision": args.revision,
                "family": model_family,
                "dataset": args.calib_dataset,
                "samples": args.nsamples,
                "sequence_length": args.seqlen,
                "seed": args.seed,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
        cache_dataloader = f"{args.cache_dir}/dataloader_{digest}.cache"
    if cache_dataloader and os.path.exists(cache_dataloader):
        print(f"Loading cached dataloader from {cache_dataloader}")
        dataloader = torch.load(cache_dataloader, weights_only=True)
    else:
        print(f"Creating new dataloader for {args.calib_dataset}...")
        dataloader, _ = get_loaders(
            args.calib_dataset,
            nsamples=args.nsamples,
            seed=args.seed,
            seqlen=args.seqlen,
            model=args.model,
            cache_dir=args.cache_dir,
        )
        if cache_dataloader:
            os.makedirs(os.path.dirname(cache_dataloader), exist_ok=True)
            torch.save(dataloader, cache_dataloader)
            print(f"Saved dataloader to {cache_dataloader}")

    use_cache = model.config.use_cache
    model.config.use_cache = False

    inps = torch.zeros((args.nsamples, args.seqlen, config.hidden_size), dtype=dtype)
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp.squeeze(0).detach().cpu().to(dtype)
            cache["i"] += 1
            if cache["i"] == 1:
                attention_mask = kwargs.get("attention_mask")
                position_ids = kwargs.get("position_ids")
                cache["attention_mask"] = attention_mask.detach().cpu() if attention_mask is not None else None
                cache["position_ids"] = position_ids.detach().cpu() if position_ids is not None else None
            raise ValueError

    layers[0] = Catcher(layers[0])
    print("\nCapturing first-layer inputs...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Capturing inputs"):
            if cache["i"] >= args.nsamples:
                break
            try:
                model(batch[0].to(input_device))
            except ValueError:
                pass

    layers[0] = layers[0].module
    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]
    print(f"Captured {cache['i']} samples")

    os.makedirs(args.output_dir, exist_ok=True)
    decompose_args = SimpleNamespace(
        nsamples=args.nsamples,
        eigen_attn_params={"threshold": 1.0},
        model_config=config,
    )

    print(f"\nExtracting SVD bases for {num_layers} layers...")
    for i in tqdm(range(num_layers), desc="Processing layers"):
        layer = layers[i]
        layer_device = get_layer_device(model, i)

        basis_kq, eval_kq, basis_v, eval_v = decompose_layer(
            layer,
            inps,
            decompose_args,
            num_kv_heads,
            i,
            attention_mask,
            position_ids,
            model_family=model_family,
        )

        layer_dir = Path(args.output_dir) / f"layer_{i}"
        keys_dir = layer_dir / "KEYS"
        values_dir = layer_dir / "VALUES"
        os.makedirs(keys_dir, exist_ok=True)
        os.makedirs(values_dir, exist_ok=True)

        torch.save(basis_kq.cpu(), keys_dir / "basis_kq_full.pt")
        torch.save(eval_kq.cpu(), keys_dir / "singular_values.pt")
        torch.save(basis_v.cpu(), values_dir / "basis_v_full.pt")
        torch.save(eval_v.cpu(), values_dir / "singular_values.pt")

        next_inps = torch.empty_like(inps)
        with torch.no_grad():
            for j in range(args.nsamples):
                inp = inps[j].unsqueeze(0).to(layer_device, dtype=dtype)
                kwargs = _build_layer_kwargs(layer, inp, attention_mask, position_ids, i, model_family, config)
                out = _extract_hidden_states(layer(inp, **kwargs))
                next_inps[j] = out.squeeze(0).detach().cpu()
        inps = next_inps

        if i == 0:
            print("\n  Basis shapes:")
            print(f"    Keys:   {basis_kq.shape} (shared across heads)")
            print(f"    Values: {basis_v.shape} (per-head)")
            print(f"    Singular values K: {eval_kq.shape}")
            print(f"    Singular values V: {eval_v.shape}")

        del basis_kq, eval_kq, basis_v, eval_v
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    print("\n" + "=" * 70)
    print(f"SVD bases saved to {args.output_dir}/")
    print(f"  - Keys:   layer_*/KEYS/basis_kq_full.pt [{head_dim}, {head_dim}]")
    print(f"  - Values: layer_*/VALUES/basis_v_full.pt [{num_kv_heads}, {head_dim}, {head_dim}]")
    print("  - Singular values also saved for variance analysis")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Extract full-rank SVD bases for all layers")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B", help="Model name or path")
    parser.add_argument("--revision", default=None, help="Pinned Hugging Face revision")
    parser.add_argument("--output_dir", type=str, default="eigen_bases_512_2048", help="Output directory for bases")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Cache directory for models and datasets",
    )
    parser.add_argument("--device", type=int, default=0, help="Single-GPU device ID")
    parser.add_argument("--multigpu", action="store_true", help="Shard the model across multiple GPUs")
    parser.add_argument("--devices", type=str, default="", help="Comma-separated GPU ids for multi-GPU mode")
    parser.add_argument("--nsamples", type=int, default=512, help="Number of calibration samples")
    parser.add_argument("--seqlen", type=int, default=2048, help="Sequence length")
    parser.add_argument(
        "--calib_dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2", "c4", "ptb", "pile"],
        help="Calibration dataset",
    )
    parser.add_argument("--seed", type=int, default=2, help="Random seed")
    args = parser.parse_args()
    extract_svd_bases(args)


if __name__ == "__main__":
    main()
