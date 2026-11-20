"""CUDA-event attention timings, separate from end-to-end serving claims."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from palu_vllm.benchmark import atomic_json
from palu_vllm.benchmark import software_hardware
from palu_vllm.bundle import layer_geometry
from palu_vllm.bundle import verify_bundle


def _tensor(model: Path, name: str) -> torch.Tensor:
    for path in model.glob("model*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as handle:
            if name in handle.keys():
                return handle.get_tensor(name).cuda()
    raise KeyError(name)


def timing(function, repeats: int) -> dict:
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "milliseconds_median": float(np.median(samples)),
        "milliseconds_p95": float(np.percentile(samples, 95)),
        "raw_milliseconds": samples,
    }


@torch.inference_mode()
def benchmark(
    model: Path,
    output: Path,
    layer: int,
    lengths: list[int],
    batches: list[int],
    repeats: int = 100,
) -> dict:
    from palu_vllm import kernels

    manifest = verify_bundle(model)
    cfg = json.loads((model / "config.json").read_text())
    ranks = cfg["palu_engine"]["layers"][layer]
    geo = layer_geometry(cfg, ranks)
    prefix = f"model.layers.{layer}.self_attn."
    up = _tensor(model, prefix + "k_proj.up")
    frequency = torch.tensor(cfg["palu_engine"]["inv_freq"], device="cuda", dtype=torch.float32)
    norm = _tensor(model, prefix + "k_norm.weight") if cfg["model_type"] == "qwen3" else None
    bias = _tensor(model, prefix + "k_proj.bias") if ranks.get("projection_bias", False) else None
    report = {
        "bundle_id": manifest["bundle_id"],
        "layer": layer,
        "environment": software_hardware(),
        "cases": [],
        "scope": "synthetic attention-only shapes; excludes projections, scheduler, sampling",
    }
    for length in lengths:
        for batch in batches:
            case = {"context_length": length, "batch_size": batch}
            compressed = dense = cache = dense_k = dense_v = None
            try:
                torch.manual_seed(1373)
                pages = (length + 15) // 16
                table = torch.randperm(batch * pages, device="cuda").view(batch, pages).int()
                cache = (
                    torch.randn(
                        batch * pages,
                        1,
                        16,
                        geo["width_k"] + geo["width_v"],
                        device="cuda",
                        dtype=up.dtype,
                    )
                    * 0.1
                )
                q = torch.randn(batch, geo["heads"], geo["dim"], device="cuda", dtype=up.dtype)
                starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
                seqs = torch.full((batch,), length, device="cuda", dtype=torch.int32)

                compressed = partial(
                    kernels.paged_attention,
                    q,
                    cache,
                    table,
                    starts,
                    seqs,
                    up,
                    frequency,
                    kv_heads=geo["kv_heads"],
                    groups_v=geo["groups_v"],
                    rank_v=geo["rank_v"],
                    norm_weight=norm,
                    bias=bias,
                    eps=cfg["rms_norm_eps"],
                    rope_scaling=cfg["palu_engine"]["attention_scaling"],
                    max_query_len=1,
                )

                case["palu_paged_decode"] = timing(compressed, repeats)
                dense_k = torch.randn(
                    batch, geo["kv_heads"], length, geo["dim"], device="cuda", dtype=up.dtype
                )
                dense_v = torch.randn_like(dense_k)

                dense = partial(
                    torch.nn.functional.scaled_dot_product_attention,
                    q.unsqueeze(2),
                    dense_k,
                    dense_v,
                    is_causal=False,
                    enable_gqa=True,
                )

                case["dense_sdpa_decode"] = timing(dense, repeats)
                case.update(
                    status="succeeded",
                    latent_cache_bytes=cache.numel() * cache.element_size(),
                    dense_cache_bytes=(dense_k.numel() + dense_v.numel()) * dense_k.element_size(),
                )
            except Exception as exc:
                case.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                compressed = dense = cache = dense_k = dense_v = None
            report["cases"].append(case)
            atomic_json(output, report)
    return report
