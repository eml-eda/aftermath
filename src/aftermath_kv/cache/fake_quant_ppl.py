#!/usr/bin/env python3
"""Evaluate fake KV quantization on baseline, EigenAttention, and LearnedQR."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from tqdm import tqdm

from aftermath_kv.data.evaluation import get_eval_loaders
from aftermath_kv.evaluation.evaluate import compute_kv_compression_ratio, load_model

MODEL_SPECS = (
    ("standard", "Standard Attention", "baseline", "standard_model"),
    ("eigen", "EigenAttention", "eigen", "eigen_model"),
    ("learned_qr", "LearnedQR", "learned_qr", "learned_qr_model"),
)


def parse_csv_ints(value: str) -> list[int]:
    items = []
    for part in value.split(","):
        part = part.strip()
        if part:
            item = int(part)
            if item < 2:
                raise ValueError("Quantization bits must be >= 2")
            items.append(item)
    if not items:
        raise ValueError("Expected at least one integer value")
    return items


def _pad_last_dim(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int]:
    last_dim = x.shape[-1]
    pad = (group_size - last_dim % group_size) % group_size
    if pad:
        x = nn.functional.pad(x, (0, pad))
    return x, last_dim


def _fake_quant_symmetric(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    reduce_dims: tuple[int, ...],
) -> torch.Tensor:
    if bits >= 16:
        return x

    original_dtype = x.dtype
    x_float, original_last_dim = _pad_last_dim(x.float(), group_size)
    grouped = x_float.reshape(*x_float.shape[:-1], -1, group_size)

    qmax = float((1 << (bits - 1)) - 1)
    max_abs = grouped.abs().amax(dim=reduce_dims, keepdim=True)
    scale = (max_abs / qmax).clamp_min(torch.finfo(torch.float32).eps)
    quantized = torch.clamp(torch.round(grouped / scale), -qmax, qmax) * scale

    quantized = quantized.reshape(*x_float.shape)[..., :original_last_dim]
    return quantized.to(original_dtype)


def _fake_quant_asymmetric(
    grouped: torch.Tensor,
    bits: int,
    reduce_dims: tuple[int, ...],
) -> torch.Tensor:
    qmin = 0.0
    qmax = float((1 << bits) - 1)
    xmin = grouped.amin(dim=reduce_dims, keepdim=True)
    xmax = grouped.amax(dim=reduce_dims, keepdim=True)
    value_range = xmax - xmin
    scale = (value_range / (qmax - qmin)).clamp_min(torch.finfo(torch.float32).eps)
    zero_point = torch.clamp(torch.round(qmin - xmin / scale), qmin, qmax)
    quantized = torch.clamp(torch.round(grouped / scale + zero_point), qmin, qmax)
    dequantized = (quantized - zero_point) * scale
    return torch.where(value_range > torch.finfo(torch.float32).eps, dequantized, grouped)


def _fake_quant_asymmetric_per_head_group(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    num_kv_heads: int,
    reduce_dims: tuple[int, ...],
) -> torch.Tensor:
    if bits >= 16:
        return x
    if x.dim() != 3:
        raise ValueError(f"Expected projection output with shape [batch, seq, dim], got {tuple(x.shape)}")
    if x.shape[-1] % num_kv_heads != 0:
        raise ValueError(f"Projection dim {x.shape[-1]} is not divisible by num_kv_heads={num_kv_heads}")

    original_dtype = x.dtype
    batch, seq_len, dim = x.shape
    head_dim = dim // num_kv_heads
    x_heads = x.float().reshape(batch, seq_len, num_kv_heads, head_dim)
    x_heads, original_head_dim = _pad_last_dim(x_heads, group_size)
    grouped = x_heads.reshape(batch, seq_len, num_kv_heads, -1, group_size)
    dequantized = _fake_quant_asymmetric(grouped, bits, reduce_dims=reduce_dims)
    dequantized = dequantized.reshape(batch, seq_len, num_kv_heads, -1)[..., :original_head_dim]
    return dequantized.reshape(batch, seq_len, dim).to(original_dtype)


def fake_quant_key(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    quant_scheme: str,
    num_kv_heads: int,
) -> torch.Tensor:
    """Approximate key quantization with scales shared over tokens."""
    if quant_scheme == "asymmetric_per_head":
        return _fake_quant_asymmetric_per_head_group(
            x,
            bits,
            group_size,
            num_kv_heads,
            reduce_dims=(0, 1, 4),
        )
    if x.dim() >= 3:
        return _fake_quant_symmetric(x, bits, group_size, reduce_dims=(-3, -1))
    return _fake_quant_symmetric(x, bits, group_size, reduce_dims=(-1,))


def fake_quant_value(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    quant_scheme: str,
    num_kv_heads: int,
) -> torch.Tensor:
    """Approximate per-token value quantization with channel groups."""
    if quant_scheme == "asymmetric_per_head":
        return _fake_quant_asymmetric_per_head_group(
            x,
            bits,
            group_size,
            num_kv_heads,
            reduce_dims=(4,),
        )
    return _fake_quant_symmetric(x, bits, group_size, reduce_dims=(-1,))


def projection_kind(module_name: str, model_type: str) -> str | None:
    if model_type == "baseline":
        if module_name.endswith(".k_proj"):
            return "key"
        if module_name.endswith(".v_proj"):
            return "value"
        return None

    if module_name.endswith(".k_proj_low"):
        return "key"
    if module_name.endswith(".v_proj_low"):
        return "value"
    return None


def attach_fake_quant_hooks(
    model: torch.nn.Module,
    model_type: str,
    bits: int,
    group_size: int,
    quant_scheme: str,
) -> list[torch.utils.hooks.RemovableHandle]:
    if bits >= 16:
        return []

    hooks = []
    modules = dict(model.named_modules())
    config = getattr(model, "config", None)
    config_num_kv_heads = getattr(config, "num_key_value_heads", None)
    if config_num_kv_heads is None:
        config_num_kv_heads = getattr(config, "num_attention_heads", None)

    for name, module in model.named_modules():
        kind = projection_kind(name, model_type)
        if kind is None:
            continue

        parent = modules.get(name.rsplit(".", 1)[0])
        num_kv_heads = getattr(parent, "num_key_value_heads", config_num_kv_heads)
        if num_kv_heads is None:
            raise RuntimeError(f"Could not infer num_key_value_heads for {name}")

        def hook(_module, _inputs, output, *, quant_kind=kind, kv_heads=int(num_kv_heads)):
            if not torch.is_tensor(output):
                return output
            if quant_kind == "key":
                return fake_quant_key(output, bits, group_size, quant_scheme, kv_heads)
            return fake_quant_value(output, bits, group_size, quant_scheme, kv_heads)

        hooks.append(module.register_forward_hook(hook))

    if not hooks:
        raise RuntimeError(f"No projection hooks were attached for model_type={model_type}")
    return hooks


def remove_hooks(hooks: list[torch.utils.hooks.RemovableHandle]) -> None:
    for hook in hooks:
        hook.remove()


@torch.no_grad()
def evaluate_ppl(
    model: torch.nn.Module,
    tokenizer,
    dataset_name: str,
    device: str,
    seqlen: int,
    max_chunks: int | None,
) -> float:
    use_cache = model.config.use_cache
    model.config.use_cache = False
    model.eval()

    try:
        testloader = get_eval_loaders(dataset_name, tokenizer, seqlen=seqlen)
        nlls = []

        if isinstance(testloader, list):
            samples = testloader[:max_chunks] if max_chunks is not None else testloader
            for inp, target in tqdm(samples, desc=f"PPL [{dataset_name}]"):
                batch = inp.to(device)
                outputs = model.model(batch)
                logits = model.lm_head(outputs[0])
                shift_logits = logits[:, :-1, :]
                shift_labels = target[:, 1:].to(shift_logits.device)
                loss = nn.CrossEntropyLoss()(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
                nlls.append(loss.float() * seqlen)
            denom = len(samples) * seqlen
        else:
            testenc = testloader.input_ids
            nsamples = testenc.numel() // seqlen
            if max_chunks is not None:
                nsamples = min(nsamples, max_chunks)

            for idx in tqdm(range(nsamples), desc=f"PPL [{dataset_name}]"):
                batch = testenc[:, idx * seqlen : (idx + 1) * seqlen].to(device)
                outputs = model.model(batch)
                logits = model.lm_head(outputs[0])
                shift_logits = logits[:, :-1, :]
                shift_labels = testenc[:, idx * seqlen : (idx + 1) * seqlen][:, 1:].to(
                    shift_logits.device
                )
                loss = nn.CrossEntropyLoss()(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
                nlls.append(loss.float() * seqlen)
            denom = nsamples * seqlen

        if not nlls:
            raise ValueError("No PPL chunks were evaluated")
        return torch.exp(torch.stack(nlls).sum() / denom).item()
    finally:
        model.config.use_cache = use_cache


def make_loader_args(args, model_path: str, model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_path=model_path,
        model_type=model_type,
        cache_dir=args.cache_dir,
        revision=args.revision,
        device=args.device,
        multigpu=args.multigpu,
        devices=args.devices,
    )


def write_results(output_dir: Path, rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "quantization_results.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    append_results_csv(output_dir, rows)

    print(f"\nSaved JSON: {json_path}")


def append_results_csv(output_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "quantization_results.csv"
    existing_rows = []
    existing_fields = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames or []
            existing_rows = list(reader)

    new_fields = list(rows[0].keys())
    fieldnames = existing_fields + [field for field in new_fields if field not in existing_fields]
    if not fieldnames:
        fieldnames = new_fields

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerows(rows)

    print(f"{'Appended CSV' if existing_rows else 'Saved CSV'}: {csv_path}")


def run_model(args, spec: tuple[str, str, str, str], bits_list: list[int]) -> list[dict]:
    model_key, display_name, model_type, arg_name = spec
    model_path = getattr(args, arg_name)
    if not model_path:
        return []

    print("\n" + "=" * 70)
    print(f"Loading {display_name}: {model_path}")
    print("=" * 70)

    loader_args = make_loader_args(args, model_path, model_type)
    model, tokenizer, config, input_device = load_model(loader_args)
    compression = compute_kv_compression_ratio(model_path, model_type, config=config)

    rows = []
    try:
        for bits in bits_list:
            print(
                f"\nEvaluating {display_name} with fake KV quantization: "
                f"{bits} bits, scheme={args.quant_scheme}"
            )
            hooks = attach_fake_quant_hooks(model, model_type, bits, args.group_size, args.quant_scheme)
            try:
                ppl = evaluate_ppl(
                    model=model,
                    tokenizer=tokenizer,
                    dataset_name=args.dataset,
                    device=str(input_device),
                    seqlen=args.seqlen,
                    max_chunks=args.max_chunks,
                )
            finally:
                remove_hooks(hooks)

            base_ratio = float(compression["compression_ratio"])
            effective_ratio = base_ratio * (bits / 16.0)
            row = {
                "model": model_key,
                "label": display_name,
                "model_type": model_type,
                "model_path": model_path,
                "dataset": args.dataset,
                "bits": bits,
                "quant_scheme": args.quant_scheme,
                "group_size": args.group_size,
                "ppl": ppl,
                "base_kv_ratio": base_ratio,
                "effective_kv_ratio": effective_ratio,
                "memory_savings_percent": (1.0 - effective_ratio) * 100.0,
            }
            rows.append(row)
            print(
                f"{display_name} | bits={bits:>2} | "
                f"effective KV={effective_ratio:.4f} | PPL={ppl:.4f}"
            )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fake-quantize KV projection outputs and evaluate PPL for Standard, "
            "EigenAttention, and LearnedQR aftermath_kv.models."
        )
    )
    parser.add_argument("--standard_model", type=str, default="", help="Baseline HF model path")
    parser.add_argument("--eigen_model", type=str, default="", help="EigenAttention model path")
    parser.add_argument("--learned_qr_model", type=str, default="", help="LearnedQR model path")
    parser.add_argument("--cache_dir", type=str, default="./HF_cache")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="wikitext2", choices=["wikitext2", "c4"])
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--bits", type=str, default="16,8,4,3,2")
    parser.add_argument(
        "--quant_scheme",
        type=str,
        default="asymmetric_per_head",
        choices=["asymmetric_per_head", "symmetric"],
        help="Fake quantization scheme. asymmetric_per_head is per-head/group with zero-point.",
    )
    parser.add_argument("--group_size", type=int, default=64)
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional evaluation chunk limit")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--multigpu", action="store_true")
    parser.add_argument("--devices", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="results/quantization")
    return parser


def main() -> None:
    args = setup_parser().parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.group_size <= 0:
        raise ValueError("--group_size must be positive")
    if not any(getattr(args, spec[3]) for spec in MODEL_SPECS):
        raise ValueError("Provide at least one of --standard_model, --eigen_model, or --learned_qr_model")

    bits_list = parse_csv_ints(args.bits)
    rows = []
    for spec in MODEL_SPECS:
        model_rows = run_model(args, spec, bits_list)
        if not model_rows:
            continue
        rows.extend(model_rows)
        append_results_csv(Path(args.output_dir), model_rows)

    json_path = Path(args.output_dir) / "quantization_results.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved JSON: {json_path}")


if __name__ == "__main__":
    main()
