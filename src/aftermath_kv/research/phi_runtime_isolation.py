"""Isolate fused-QKV, grouping, and precision effects in the Phi PALU runtime."""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.models.attention_layout import materialize_qkv
from aftermath_kv.models.modeling_phi3_compressed import Phi3LowRankAttention
from aftermath_kv.research.phi_equivalence import _logits, _metrics, build_identity_attention


def build_split_identity_attention(source: torch.nn.Module, config: Any, layer_idx: int):
    """Split fused QKV while retaining full-rank per-head K/V and native-width O."""
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    full_rank = int(config.num_key_value_heads) * head_dim
    target = Phi3LowRankAttention(config, layer_idx, full_rank, full_rank)
    query, key, value = materialize_qkv(source)
    target.q_proj.load_state_dict(query.state_dict())
    target.k_proj_low.load_state_dict(key.state_dict())
    target.v_proj_low.load_state_dict(value.state_dict())
    target.k_proj_up.weight.data.copy_(torch.eye(head_dim, device=target.k_proj_up.weight.device))
    target.o_proj_up.load_state_dict(source.o_proj.state_dict())
    target.to(device=next(source.parameters()).device, dtype=next(source.parameters()).dtype)
    target.eval()
    return target


def _identity_ranks(config: Any, group_size: int) -> dict[str, list[int]]:
    num_kv_heads = int(config.num_key_value_heads)
    if group_size <= 0 or num_kv_heads % group_size:
        raise ValueError(f"group size {group_size} must divide {num_kv_heads}")
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    groups = num_kv_heads // group_size
    rank = group_size * head_dim
    return {"k": [rank] * groups, "v": [rank] * groups}


def _load_model(args, config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        config=config,
        dtype=dtype,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    return model, device


def _release(model) -> None:
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    del model
    gc.collect()


def _convert(value: Any, *, device: torch.device, dtype: torch.dtype):
    if isinstance(value, torch.Tensor):
        target_dtype = dtype if value.is_floating_point() else value.dtype
        return value.to(device=device, dtype=target_dtype)
    if isinstance(value, tuple):
        return tuple(_convert(item, device=device, dtype=dtype) for item in value)
    return value


@torch.inference_mode()
def _attention_output(module, hidden_states, kwargs):
    """Run a read-only attention probe, including on captured inference tensors."""
    output = module(hidden_states=hidden_states, **kwargs)
    return output[0] if isinstance(output, tuple) else output


@torch.inference_mode()
def _mean_nll(model, batches: list[torch.Tensor], device: torch.device) -> float:
    total = torch.zeros((), device=device, dtype=torch.float64)
    tokens = 0
    for batch in batches:
        input_ids = batch.to(device)
        logits = model(input_ids=input_ids, use_cache=False).logits.float()
        prediction = logits[:, :-1].reshape(-1, logits.shape[-1])
        labels = input_ids[:, 1:].reshape(-1)
        total += torch.nn.functional.cross_entropy(prediction, labels, reduction="sum").double()
        tokens += labels.numel()
    return float(total / max(tokens, 1))


def _make_target(mode: str, source: torch.nn.Module, config: Any, layer_idx: int):
    fused = mode.startswith("fused_")
    base_mode = mode.removeprefix("fused_") if fused else mode
    if base_mode == "split_per_head":
        target = build_split_identity_attention(source, config, layer_idx)
        if fused:
            target.fuse_compact_projection()
        return target
    prefix = "palu_group_"
    if not base_mode.startswith(prefix):
        raise ValueError(f"Unknown runtime isolation mode {mode!r}")
    group_size = int(base_mode.removeprefix(prefix))
    target = build_identity_attention(
        source, config, layer_idx, _identity_ranks(config, group_size)
    )
    if fused:
        target.fuse_compact_projection()
    return target


def _write_reports(output_dir: Path, rows: list[dict[str, Any]], summary: dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with (output_dir / "runtime_isolation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "runtime_isolation.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=2, sort_keys=True) + "\n"
    )


def _error_row(mode: str, scope: str, dtype: str, error: Exception) -> dict[str, Any]:
    return {
        "mode": mode,
        "scope": scope,
        "dtype": dtype,
        "layers_replaced": "",
        "nll": "",
        "status": "oom",
        "error": str(error),
    }


def diagnose(args) -> None:
    output_dir = Path(args.output_dir)
    config = AutoConfig.from_pretrained(
        args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        attn_implementation="eager",
    )
    if config.model_type != "phi3":
        raise ValueError(f"Expected a phi3-family checkpoint, got {config.model_type!r}")
    modes = (
        tuple(args.modes)
        if args.modes
        else (
            "split_per_head",
            *(f"palu_group_{size}" for size in args.group_sizes),
        )
    )
    num_layers = int(config.num_hidden_layers)
    prefixes = sorted({num_layers, *(min(max(value, 1), num_layers) for value in args.prefixes)})
    representative_layers = sorted(
        {min(max(value, 0), num_layers - 1) for value in args.representative_layers}
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir
    )
    prompt = (args.prompt.strip() + " ") * max(args.sequence_length, 1)
    input_ids_cpu = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=args.sequence_length,
    ).input_ids
    loader, _ = get_loaders(
        "wikitext2",
        nsamples=args.nll_samples,
        seed=args.seed,
        seqlen=args.nll_sequence_length,
        model=args.model,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    nll_batches = [batch[0].cpu() for batch in loader[: args.nll_samples]]

    print("Loading native Phi-4 baseline...", flush=True)
    baseline, device = _load_model(args, config)
    input_ids = input_ids_cpu.to(device)
    captured: dict[str, Any] = {}
    layer_zero = baseline.model.layers[0].self_attn

    def capture_input(_module, positional, keyword):
        call_kwargs = dict(keyword)
        hidden = positional[0] if positional else call_kwargs.pop("hidden_states")
        captured["hidden"] = hidden.detach()
        captured["kwargs"] = call_kwargs

    def capture_output(_module, _inputs, output):
        captured["output"] = (output[0] if isinstance(output, tuple) else output).detach()

    before = layer_zero.register_forward_pre_hook(capture_input, with_kwargs=True)
    after = layer_zero.register_forward_hook(capture_output)
    reference_logits = _logits(baseline, input_ids)
    before.remove()
    after.remove()
    baseline_nll = _mean_nll(baseline, nll_batches, device)
    rows: list[dict[str, Any]] = []

    hidden_bf16 = captured["hidden"]
    kwargs_bf16 = captured["kwargs"]
    native_output_bf16 = captured["output"]
    native_fp32 = copy.deepcopy(layer_zero).float().to(device).eval()
    hidden_fp32 = hidden_bf16.float()
    kwargs_fp32 = {
        key: _convert(value, device=device, dtype=torch.float32)
        for key, value in kwargs_bf16.items()
    }
    native_output_fp32 = _attention_output(native_fp32, hidden_fp32, kwargs_fp32)
    rows.append(
        {
            "mode": "native_precision_delta",
            "scope": "layer_0_attention",
            "dtype": "float32_vs_bfloat16",
            "layers_replaced": 0,
            "nll": "",
            "status": "succeeded",
            **_metrics(native_output_bf16, native_output_fp32),
        }
    )
    del native_fp32

    for mode in modes:
        print(f"Local layer-0 attention: {mode}", flush=True)
        specifications = (
            ("bfloat16", torch.bfloat16, layer_zero, hidden_bf16, kwargs_bf16, native_output_bf16),
            (
                "float32",
                torch.float32,
                copy.deepcopy(layer_zero).float().to(device).eval(),
                hidden_fp32,
                kwargs_fp32,
                native_output_fp32,
            ),
        )
        for dtype_name, dtype, source, hidden, kwargs, reference in specifications:
            try:
                target = _make_target(mode, source, config, 0).to(device=device, dtype=dtype)
                prediction = _attention_output(target, hidden, kwargs)
                rows.append(
                    {
                        "mode": mode,
                        "scope": "layer_0_attention",
                        "dtype": dtype_name,
                        "layers_replaced": 1,
                        "nll": "",
                        "status": "succeeded",
                        **_metrics(reference, prediction),
                    }
                )
                del target, prediction
            except torch.cuda.OutOfMemoryError as error:
                rows.append(_error_row(mode, "layer_0_attention", dtype_name, error))
                torch.cuda.empty_cache()
            finally:
                if dtype_name == "float32":
                    del source

    _write_reports(output_dir, rows, {"status": "running", "completed_stage": "local_attention"})
    _release(baseline)
    baseline = None

    completed_modes = []
    for mode in modes:
        print(f"Full-model isolation: {mode}", flush=True)
        model = None
        try:
            model, device = _load_model(args, config)
            input_ids = input_ids_cpu.to(device)
            native_reload = _logits(model, input_ids)
            rows.append(
                {
                    "mode": mode,
                    "scope": "native_reload",
                    "dtype": "bfloat16",
                    "layers_replaced": 0,
                    "nll": baseline_nll,
                    "status": "succeeded",
                    **_metrics(reference_logits, native_reload),
                }
            )
            for layer_idx in representative_layers:
                layer = model.model.layers[layer_idx]
                source = layer.self_attn
                layer.self_attn = _make_target(mode, source, config, layer_idx)
                prediction = _logits(model, input_ids)
                rows.append(
                    {
                        "mode": mode,
                        "scope": f"single_layer_{layer_idx}",
                        "dtype": "bfloat16",
                        "layers_replaced": 1,
                        "nll": "",
                        "status": "succeeded",
                        **_metrics(reference_logits, prediction),
                    }
                )
                layer.self_attn = source

            prefix_index = 0
            for layer_idx, layer in enumerate(model.model.layers):
                layer.self_attn = _make_target(mode, layer.self_attn, config, layer_idx)
                replaced = layer_idx + 1
                if prefix_index < len(prefixes) and replaced == prefixes[prefix_index]:
                    prediction = _logits(model, input_ids)
                    final = replaced == num_layers
                    metric_row = {
                        "mode": mode,
                        "scope": f"prefix_{replaced}",
                        "dtype": "bfloat16",
                        "layers_replaced": replaced,
                        "nll": _mean_nll(model, nll_batches, device) if final else "",
                        "status": "succeeded",
                        **_metrics(reference_logits, prediction),
                    }
                    rows.append(metric_row)
                    print(
                        f"  prefix {replaced}: relative_l2={metric_row['relative_l2']:.6f}",
                        flush=True,
                    )
                    prefix_index += 1
        except torch.cuda.OutOfMemoryError as error:
            rows.append(_error_row(mode, "full_model", "bfloat16", error))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            if model is not None:
                _release(model)
                model = None
        completed_modes.append(mode)
        _write_reports(
            output_dir,
            rows,
            {"status": "running", "completed_modes": completed_modes},
        )

    local_fp32 = {
        row["mode"]: row
        for row in rows
        if row["scope"] == "layer_0_attention"
        and row["dtype"] == "float32"
        and row["status"] == "succeeded"
    }
    full_rows = {
        row["mode"]: row
        for row in rows
        if row["scope"] == f"prefix_{num_layers}" and row["status"] == "succeeded"
    }
    algebra_failures = [
        mode for mode, row in local_fp32.items() if float(row["relative_l2"]) > args.fp32_tolerance
    ]
    summary = {
        "model": args.model,
        "revision": args.revision,
        "baseline_nll": baseline_nll,
        "modes": list(modes),
        "prefixes": prefixes,
        "representative_layers": representative_layers,
        "fp32_tolerance": args.fp32_tolerance,
        "fp32_algebra_failures": algebra_failures,
        "full_model": full_rows,
    }
    _write_reports(output_dir, rows, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Detailed results: {output_dir / 'runtime_isolation.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-4")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sequence_length", type=int, default=128)
    parser.add_argument("--prefixes", type=int, nargs="+", default=[1, 2, 4, 8, 20, 40])
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--representative_layers", type=int, nargs="+", default=[0, 20, 39])
    parser.add_argument("--group_sizes", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--nll_samples", type=int, default=4)
    parser.add_argument("--nll_sequence_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--fp32_tolerance", type=float, default=1e-5)
    parser.add_argument(
        "--prompt",
        default="Numerically equivalent attention implementations should produce the same output.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    diagnose(parse_args())
