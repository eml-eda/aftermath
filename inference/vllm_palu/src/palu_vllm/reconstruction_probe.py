"""Isolate half GEMM rounding on real cached keys without loading a whole model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def comparison(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    delta = actual.double() - expected.double()
    return {
        "relative_l2": float(delta.norm() / expected.double().norm().clamp_min(1e-20)),
        "maximum_absolute_error": float(delta.abs().max()),
        "different_elements": int((actual != expected).sum()),
        "elements": actual.numel(),
        "finite": bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()),
    }


@torch.inference_mode()
def run(
    bundle: Path, trace: Path, output: Path, layers: list[int],
    reconstruction_controls: bool = False, profile: bool = False,
) -> dict:
    from palu_vllm.benchmark import software_hardware
    from palu_vllm.bundle import verify_bundle

    if output.exists():
        raise FileExistsError(output)
    manifest = verify_bundle(bundle)
    cases = torch.load(trace, map_location="cpu", weights_only=True)
    rows = []
    with safe_open(str(bundle / "model.safetensors"), framework="pt", device="cpu") as weights:
        for case in cases:
            for index in layers:
                up = weights.get_tensor(f"model.layers.{index}.self_attn.k_proj.up").cuda()
                packed = case["cache_records"][f"{index}:key_cache"].cuda().to(up.dtype)
                latent = packed.reshape(-1, up.shape[0], up.shape[-1])
                expected = torch.einsum("tgr,gdr->tgd", latent, up)
                # FP64 is an arithmetic diagnostic, never an inference proposal.
                accurate = torch.einsum("tgr,gdr->tgd", latent.double(), up.double()).to(up.dtype)
                candidates = {"fp64_rounded": accurate}
                if reconstruction_controls:
                    from palu_vllm.reconstruction_kernels import reconstruct

                    for block_k, residue_first in ((32, False), (32, True), (64, True)):
                        name = f"triton_k{block_k}_residue_first_{residue_first}"
                        candidates[name] = reconstruct(latent, up, block_k, residue_first)
                for block in (128, 256):
                    candidates[f"torch_tile_{block}"] = torch.cat([
                        torch.einsum("tgr,gdr->tgd", x, up) for x in latent.split(block)
                    ])
                row = {
                    "case_index": case["case_index"], "probe_step": case["probe_step"],
                    "layer": index, "shape": list(latent.shape),
                    "comparisons": {name: comparison(value, expected)
                                    for name, value in candidates.items()},
                }
                if profile:
                    row["gemm_kernels"] = {}
                    for name, x in (("whole", latent), ("tile128", latent[:128])):
                        torch.cuda.synchronize()
                        with torch.profiler.profile(activities=[
                            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
                        ]) as prof:
                            torch.einsum("tgr,gdr->tgd", x, up)
                            torch.cuda.synchronize()
                        row["gemm_kernels"][name] = sorted({
                            event.name for event in prof.events()
                            if event.device_type == torch.autograd.DeviceType.CUDA
                        })
                rows.append(row)
                print(json.dumps(row), flush=True)
    report = {"environment": software_hardware(), "bundle_id": manifest["bundle_id"],
              "trace": str(trace), "rows": rows,
              "scope": "Same-input raw reconstruction only, not a full-model gate"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[1])
    parser.add_argument("--reconstruction-controls", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    run(args.bundle, args.trace, args.output, args.layers, args.reconstruction_controls, args.profile)
