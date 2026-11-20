"""Build the fixed K=25%/V=75% retained-cache latency configuration.

Uses existing calibration covariances; no decoder refinement or quality claim.
The rank shapes, not the particular factor values, determine inference work.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.artifacts import write_artifact_manifest
from aftermath_kv.decomposition.palu import (
    GroupedLowRankProjection,
    PaluLayerRanks,
    fuse_value_projection,
    save_palu_config,
)
from aftermath_kv.runtime.loading import copy_compatible_model_weights, palu_model_for_export


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def factor(module, rank, scale, groups):
    """Same covariance-weighted SVD objective, solved on the GPU."""
    result = GroupedLowRankProjection(
        module.in_features, module.out_features // groups, [rank] * groups,
        bias=module.bias is not None,
    ).to(device="cuda", dtype=module.weight.dtype)
    weights = module.weight.reshape(groups, result.group_dim, module.in_features)
    for group, weight in enumerate(weights):
        u, singular, vh = torch.linalg.svd(weight.float() @ scale, full_matrices=False)
        root = singular[:rank].sqrt()
        left = u[:, :rank] * root
        right = torch.linalg.solve_triangular(scale.T, vh[:rank].T, upper=True).T
        right = root[:, None] * right
        result.up[group].copy_(left)
        result.down.weight[group * rank:(group + 1) * rank].copy_(right)
    if module.bias is not None:
        result.bias.copy_(module.bias.reshape(groups, -1))
    return result


@torch.inference_mode()
def build(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(1373)
    torch.set_num_threads(8)
    began = time.monotonic()
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    if config.model_type != "qwen3" or config.num_key_value_heads % 4:
        raise ValueError("This experiment requires Qwen3 with four-KV-head groups")
    dim = config.head_dim
    if dim != 128:
        raise ValueError("The current score decoder requires head_dim=128")
    groups = config.num_key_value_heads // 4
    rk, rv = dim, 3 * dim
    layers = [PaluLayerRanks(k=[rk] * groups, v=[rv] * groups)
              for _ in range(config.num_hidden_layers)]
    args.output.mkdir(parents=True)
    save_palu_config(
        args.output / "palu_config.json", layers=layers, requested_ratio=0.5,
        actual_ratio=0.5, group_size=4, rank_block_size=32, search="paper_fixed_kv_split",
    )
    palu = json.loads((args.output / "palu_config.json").read_text())
    original = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, config=config, dtype=torch.float16,
        local_files_only=True,
    ).eval()
    compressed = palu_model_for_export(config, palu, torch.float16).eval()
    copy_compatible_model_weights(original, compressed)
    sources = []
    for index, (source, target) in enumerate(zip(
        original.model.layers, compressed.model.layers, strict=True,
    )):
        path = args.covariance / f"layer_{index}.pt"
        covariance = torch.load(path, map_location="cuda", weights_only=True).float()
        covariance = (covariance + covariance.T) * 0.5
        jitter_scale = covariance.diagonal().mean().abs().clamp_min(1.0)
        eye = torch.eye(covariance.shape[0], device="cuda")
        for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            scale, info = torch.linalg.cholesky_ex(covariance + jitter * jitter_scale * eye)
            if info.item() == 0:
                break
        else:
            raise ValueError(f"Covariance Cholesky failed at layer {index}")
        sa, ta = source.self_attn.to("cuda"), target.self_attn.to("cuda")
        ta.k_proj = factor(sa.k_proj, rk, scale, groups)
        ta.v_proj = factor(sa.v_proj, rv, scale, groups)
        fuse_value_projection(ta, sa.o_proj, ta.v_proj)
        sa.cpu()
        ta.cpu()
        sources.append({"layer": index, "path": str(path), "sha256": checksum(path),
                        "relative_jitter": jitter})
        del covariance, scale, eye
        print(f"factorized layer {index + 1}/{config.num_hidden_layers}", flush=True)
    palu.update(latency_only=True, retained_k_ratio=0.25, retained_v_ratio=0.75,
                covariance_sources=sources, decoder_refinement=False)
    (args.output / "palu_config.json").write_text(json.dumps(palu, indent=2) + "\n")
    compressed.save_pretrained(args.output, max_shard_size="100GB")
    AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, local_files_only=True,
    ).save_pretrained(args.output)
    write_artifact_manifest(
        args.output, artifact_type="compressed_checkpoint", method_id="palu",
        model_id=args.model, model_revision=args.revision, method_config=palu,
    )
    report = {"status": "succeeded", "model": args.model, "revision": args.revision,
              "retained_cache_ratio": 0.5, "rank_k": rk, "rank_v": rv,
              "kv_head_group_size": 4, "groups": groups,
              "elapsed_seconds": time.monotonic() - began,
              "script_sha256": checksum(Path(__file__)),
              "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    (args.output / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    parser.add_argument("--covariance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args())
