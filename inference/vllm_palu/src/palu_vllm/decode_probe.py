"""Replay saved real-model queries/cache against isolated decode arithmetic controls.

No model fitting or full-model execution. Local errors do not certify a backend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from palu_vllm.bundle import layer_geometry
from palu_vllm.bundle import verify_bundle

ARITHMETIC_MODES = (
    "compensated",
    "efficient_control",
    "efficient_epilogue",
    "efficient_fma",
    "efficient_cutlass",
    "efficient_cutlass_mma8",
    "efficient_cutlass_zero8",
    "efficient_cutlass_compatible",
)


@torch.inference_mode()
def run(
    bundle: Path,
    trace: Path,
    output: Path,
    layers: list[int],
    intermediates: bool = False,
    arithmetic_modes: list[str] | None = None,
) -> dict:
    from palu_vllm.benchmark import software_hardware
    from palu_vllm.kernels import paged_decode_gqa
    from palu_vllm.numerics import paged_sdpa
    from palu_vllm.reference import rotate

    if arithmetic_modes is not None and (
        not arithmetic_modes or set(arithmetic_modes) - set(ARITHMETIC_MODES)
    ):
        raise ValueError("Select at least one supported arithmetic control")
    if not layers or min(layers) < 0:
        raise ValueError("Select at least one nonnegative layer")
    if output.exists():
        raise FileExistsError(output)
    manifest = verify_bundle(bundle)
    environment = software_hardware()
    config = json.loads((bundle / "config.json").read_text())
    saved = torch.load(trace, map_location="cpu", weights_only=True)
    dtype = getattr(torch, manifest["storage_dtype"])
    rows = []
    with safe_open(str(bundle / "model.safetensors"), framework="pt", device="cpu") as weights:
        for case_index, case in enumerate(saved):
            records = case["cache_records"]
            for index in layers:
                layer = config["palu_engine"]["layers"][index]
                geometry = layer_geometry(config, layer)
                prefix = f"model.layers.{index}.self_attn."
                up = weights.get_tensor(prefix + "k_proj.up").to("cuda", dtype)
                norm = (
                    SimpleNamespace(
                        weight=weights.get_tensor(prefix + "k_norm.weight").to("cuda", dtype)
                    )
                    if prefix + "k_norm.weight" in weights.keys()
                    else None
                )
                owner = SimpleNamespace(
                    heads=geometry["heads"],
                    kv_heads=geometry["kv_heads"],
                    dim=geometry["dim"],
                    groups_k=geometry["groups_k"],
                    groups_v=geometry["groups_v"],
                    rank_k=geometry["rank_k"],
                    rank_v=geometry["rank_v"],
                    eps=config["rms_norm_eps"],
                    rope_scaling=config["palu_engine"]["attention_scaling"],
                    inv_freq=torch.tensor(config["palu_engine"]["inv_freq"], device="cuda"),
                    k_proj=SimpleNamespace(up=up, bias=None),
                    k_norm=norm,
                )
                if prefix + "k_proj.bias" in weights.keys():
                    owner.k_proj.bias = weights.get_tensor(prefix + "k_proj.bias").to("cuda", dtype)
                query = (
                    records[f"{index}:query_rotated"]
                    .to("cuda", dtype)
                    .reshape(1, owner.heads, owner.dim)
                )
                packed = torch.cat(
                    (records[f"{index}:key_cache"], records[f"{index}:value_cache"]), -1
                )
                length, width = packed.shape
                pages = (length + 15) // 16
                # Reverse physical pages: exercise nontrivial logical-to-physical mapping.
                table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32)[None]
                cache = torch.zeros(pages, 1, 16, width, device="cuda", dtype=dtype)
                times = torch.arange(length, device="cuda")
                cache[table[0, times // 16].long(), 0, times % 16] = packed.to("cuda", dtype)
                metadata = SimpleNamespace(
                    block_table=table,
                    query_start_loc=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                    seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
                )
                expected = paged_sdpa(
                    owner, query, cache, metadata, query.new_empty(1, owner.heads, owner.rank_v)
                )
                latent = (
                    packed[:, : owner.groups_k * owner.rank_k]
                    .to("cuda", dtype)
                    .reshape(length, owner.groups_k, owner.rank_k)
                )
                dense = torch.einsum("tgr,gdr->tgd", latent, up)
                if owner.k_proj.bias is not None:
                    dense = dense + owner.k_proj.bias
                dense = dense.reshape(length, owner.kv_heads, owner.dim)
                if norm is not None:
                    states = dense.float()
                    states = states * torch.rsqrt(
                        states.square().mean(-1, keepdim=True) + owner.eps
                    )
                    dense = states.to(dtype) * norm.weight
                dense = rotate(
                    dense, times.unsqueeze(-1), owner.inv_freq, owner.rope_scaling
                ).contiguous()
                for arithmetic, splits in (
                    ("compensated", 16),
                    ("efficient_control", 1),
                    ("efficient_epilogue", 1),
                    ("efficient_fma", 1),
                    ("efficient_cutlass", 1),
                    ("efficient_cutlass_mma8", 1),
                    ("efficient_cutlass_zero8", 1),
                    ("efficient_cutlass_compatible", 1),
                ):
                    if arithmetic_modes is not None and arithmetic not in arithmetic_modes:
                        continue
                    for materialized in (False, True):
                        actual = paged_decode_gqa(
                            query,
                            cache,
                            table,
                            metadata.query_start_loc,
                            metadata.seq_lens,
                            up,
                            owner.inv_freq,
                            kv_heads=owner.kv_heads,
                            groups_v=owner.groups_v,
                            rank_v=owner.rank_v,
                            norm_weight=norm.weight if norm else None,
                            bias=owner.k_proj.bias,
                            eps=owner.eps,
                            rope_scaling=owner.rope_scaling,
                            arithmetic=arithmetic,
                            splits=splits,
                            dense_keys=dense if materialized else None,
                        )
                        delta = actual.float() - expected.float()
                        row = dict(
                            case_index=case_index,
                            probe_step=case.get("probe_step"),
                            layer=index,
                            context=length,
                            arithmetic=arithmetic,
                            splits=splits,
                            materialized_keys=materialized,
                            relative_l2=float(
                                delta.norm() / expected.float().norm().clamp_min(1e-20)
                            ),
                            maximum_absolute_error=float(delta.abs().max()),
                            exact_fraction=int((actual == expected).sum()) / actual.numel(),
                            finite=bool(torch.isfinite(actual).all()),
                        )
                        rows.append(row)
                        if intermediates:
                            from palu_vllm.decode_intermediates import inspect

                            row["intermediates"] = inspect(
                                owner,
                                query,
                                cache,
                                metadata,
                                dense,
                                actual,
                                arithmetic,
                                splits,
                                materialized,
                            )
                        print(json.dumps(row), flush=True)
    report = {
        "environment": environment,
        "bundle_id": manifest["bundle_id"],
        "trace": str(trace),
        "rows": rows,
        "scope": "same-input local attention only; not full-model certification",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 4, 20, 35])
    parser.add_argument("--intermediates", action="store_true")
    parser.add_argument(
        "--arithmetic", nargs="+", choices=ARITHMETIC_MODES,
        help="Run only these named arithmetic controls",
    )
    args = parser.parse_args()
    run(args.bundle, args.trace, args.output, args.layers, args.intermediates, args.arithmetic)
