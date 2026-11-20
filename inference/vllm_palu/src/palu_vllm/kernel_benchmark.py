"""Isolated warmed decode timings; not a substitute for the full-model gate."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import triton

from palu_vllm.benchmark import software_hardware
from palu_vllm.kernels import paged_attention
from palu_vllm.kernels import paged_decode_gqa
from palu_vllm.numerics import HFRMSNorm
from palu_vllm.numerics import paged_sdpa


@torch.inference_mode()
def run(output: Path, lengths: list[int]) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    torch.manual_seed(1373)
    rows = []
    for length in lengths:
        for rk, rv in [(184, 376), (512, 512)]:
            device, dtype = "cuda", torch.float16
            owner = SimpleNamespace(
                heads=32,
                kv_heads=8,
                dim=128,
                groups_k=2,
                groups_v=2,
                rank_k=rk,
                rank_v=rv,
                eps=1e-6,
                rope_scaling=1.0,
                inv_freq=1 / (1000000 ** (torch.arange(0, 128, 2, device=device).float() / 128)),
                k_proj=SimpleNamespace(
                    up=torch.randn(2, 512, rk, device=device, dtype=dtype) * 0.03, bias=None
                ),
                k_norm=HFRMSNorm(128).to(device=device, dtype=dtype),
            )
            pages = triton.cdiv(length, 16)
            cache = torch.randn(pages, 1, 16, 2 * (rk + rv), device=device, dtype=dtype)
            metadata = SimpleNamespace(
                block_table=torch.randperm(pages, device=device).int().unsqueeze(0),
                query_start_loc=torch.tensor([0, 1], device=device, dtype=torch.int32),
                seq_lens=torch.tensor([length], device=device, dtype=torch.int32),
            )
            q = torch.randn(1, 32, 128, device=device, dtype=dtype)
            out = q.new_empty(1, 32, rv)
            common = (
                q,
                cache,
                metadata.block_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                owner.k_proj.up,
                owner.inv_freq,
            )
            options = dict(
                kv_heads=8, groups_v=2, rank_v=rv, norm_weight=owner.k_norm.weight, output=out
            )
            functions = {
                "sdpa": partial(paged_sdpa, owner, q, cache, metadata, out),
                "triton_original": partial(paged_attention, *common, max_query_len=1, **options),
                "triton_decode": partial(paged_decode_gqa, *common, **options),
                "triton_epilogue_control": partial(
                    paged_decode_gqa, *common, arithmetic="efficient_epilogue", splits=1, **options
                ),
                "triton_epilogue_split16_control": partial(
                    paged_decode_gqa, *common, arithmetic="efficient_epilogue", splits=16, **options
                ),
                "triton_materialized": partial(
                    paged_sdpa, owner, q, cache, metadata, out, decode_kernel=True
                ),
            }
            expected = functions["sdpa"]().clone()
            for name, function in functions.items():
                actual = function()
                relative = (
                    (actual.float() - expected.float()).norm() / expected.float().norm()
                ).item()
                timing = triton.testing.do_bench(
                    function, warmup=100, rep=300, quantiles=[0.5, 0.2, 0.8]
                )
                row = dict(
                    backend=name,
                    context=length,
                    rank_k=rk,
                    rank_v=rv,
                    median_ms=timing[0],
                    p20_ms=timing[1],
                    p80_ms=timing[2],
                    relative_l2=relative,
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
    report = dict(
        environment=software_hardware(),
        measurements=rows,
        scope="single-layer warmed decode, batch=1, synthetic Qwen3-8B geometry",
        full_model_certified=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 16384])
    args = parser.parse_args()
    if not args.lengths or min(args.lengths) < 1:
        parser.error("Positive context lengths required")
    run(args.output, args.lengths)
