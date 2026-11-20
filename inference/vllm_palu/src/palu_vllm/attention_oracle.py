"""Replay saved HF attention inputs in either Python environment, without vLLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from palu_vllm.bundle import layer_geometry
from palu_vllm.bundle import verify_bundle
from palu_vllm.decode_intermediates import tensor_error
from palu_vllm.reference import rotate


@torch.inference_mode()
def replay(bundle: Path, trace: Path, output: Path, layers: list[int]) -> dict:
    if output.exists():
        raise FileExistsError(output)
    manifest = verify_bundle(bundle)
    config = json.loads((bundle / "config.json").read_text())
    cases = torch.load(trace, map_location="cpu", weights_only=True)
    dtype = getattr(torch, manifest["storage_dtype"])
    records, summaries = {}, []
    with safe_open(str(bundle / "model.safetensors"), framework="pt", device="cpu") as weights:
        for case_index, case in enumerate(cases):
            for layer in layers:
                geo = layer_geometry(config, config["palu_engine"]["layers"][layer])
                prefix = f"model.layers.{layer}.self_attn."
                cache = case["cache_records"]
                query = cache[f"{layer}:query_rotated"].to("cuda", dtype).reshape(
                    1, geo["heads"], 1, geo["dim"]
                )
                latent = cache[f"{layer}:key_cache"].to("cuda", dtype).reshape(
                    1, -1, geo["groups_k"], geo["rank_k"]
                )
                up = weights.get_tensor(prefix + "k_proj.up").to("cuda", dtype)
                raw = torch.einsum("...gr,gdr->...gd", latent, up)
                if prefix + "k_proj.bias" in weights.keys():
                    raw = raw + weights.get_tensor(prefix + "k_proj.bias").to("cuda", dtype)
                keys = raw.reshape(1, -1, geo["kv_heads"], geo["dim"])
                if prefix + "k_norm.weight" in weights.keys():
                    normalized = keys.float()
                    normalized = normalized * torch.rsqrt(
                        normalized.square().mean(-1, keepdim=True) + config["rms_norm_eps"]
                    )
                    keys = normalized.to(dtype) * weights.get_tensor(
                        prefix + "k_norm.weight"
                    ).to("cuda", dtype)
                length = keys.shape[1]
                positions = torch.arange(length, device="cuda").reshape(1, length, 1)
                keys = rotate(
                    keys, positions,
                    torch.tensor(config["palu_engine"]["inv_freq"], device="cuda"),
                    config["palu_engine"]["attention_scaling"],
                )
                mapping = torch.arange(geo["heads"], device="cuda") // (
                    geo["heads"] // geo["kv_heads"]
                )
                dense = keys[:, :, mapping].transpose(1, 2).contiguous()
                values = cache[f"{layer}:value_cache"].to("cuda", dtype).reshape(
                    1, length, geo["groups_v"], geo["rank_v"]
                )
                values = values[:, :, mapping // (geo["kv_heads"] // geo["groups_v"])]
                values = values.transpose(1, 2).contiguous()
                weight = weights.get_tensor(prefix + "o_proj.weight").to("cuda", dtype)
                bias = (
                    weights.get_tensor(prefix + "o_proj.bias").to("cuda", dtype)
                    if prefix + "o_proj.bias" in weights.keys() else None
                )
                row = {"case": case_index, "layer": layer, "length": length}
                for mask_name, mask in (
                    ("unmasked", None),
                    ("zero_bias", torch.zeros(1, 1, 1, length, device="cuda", dtype=dtype)),
                ):
                    result = F.scaled_dot_product_attention(
                        query.contiguous(), dense, values, attn_mask=mask,
                        dropout_p=0.0, is_causal=False, scale=geo["dim"]**-0.5,
                    )
                    projected = F.linear(
                        result.transpose(1, 2).reshape(1, 1, -1), weight, bias
                    ).flatten()
                    row[mask_name + "_vs_captured_hf_attention"] = tensor_error(
                        projected.cpu(), case["records"][f"{layer}:attention_output"]
                    )
                    records[f"{case_index}:{layer}:{mask_name}"] = result.cpu()
                records[f"{case_index}:{layer}:raw_keys"] = raw.cpu()
                records[f"{case_index}:{layer}:keys"] = keys.cpu()
                summaries.append(row)
    output.mkdir(parents=True)
    torch.save(records, output / "tensors.pt")
    report = {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "bundle_id": manifest["bundle_id"], "trace": str(trace), "cases": summaries,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 20, 35])
    args = parser.parse_args()
    replay(args.bundle, args.trace, args.output, args.layers)
