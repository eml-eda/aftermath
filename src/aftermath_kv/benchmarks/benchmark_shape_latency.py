"""Measure synthetic attention geometries; compilation alone is not a timing.

Generalize the pinned, tail-safe PALU/ReCalKV score kernel used in the real
Llama-2 benchmark. No trained checkpoint or model-quality claim is involved.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from aftermath_kv.artifacts import _git_commit
from aftermath_kv.benchmarks.benchmark_palu_author_control import fetch_sources
from aftermath_kv.benchmarks.benchmark_palu_llama2_latency import (
    PrefixCache,
    relative_l2,
    safe_rank_source,
    timing,
)
from aftermath_kv.paths import module_file


@dataclass(frozen=True)
class Geometry:
    query_heads: int
    head_dim: int
    gqa_ratio: int = 1
    group_size: int = 4

    def __post_init__(self):
        if self.query_heads < 1 or self.gqa_ratio < 1 or self.query_heads % self.gqa_ratio:
            raise ValueError("Query heads must be divisible by a positive GQA ratio")
        if self.group_size < 1 or self.kv_heads % self.group_size:
            raise ValueError("KV heads must be divisible by the PALU head-group size")
        if self.head_dim not in (64, 128, 256):
            raise ValueError("This kernel sweep supports head dimensions 64, 128, 256")

    @property
    def kv_heads(self) -> int:
        return self.query_heads // self.gqa_ratio

    @property
    def groups(self) -> int:
        return self.kv_heads // self.group_size

    @property
    def hidden_size(self) -> int:
        return self.query_heads * self.head_dim

    def rank(self, ratio: float, alignment: int = 8) -> int:
        width = self.group_size * self.head_dim
        if not 0 < ratio <= 1 or alignment < 1 or width % alignment:
            raise ValueError("Invalid retention or rank alignment")
        return min(width, max(alignment, round(ratio * width / alignment) * alignment))


def geometry_source(source: str) -> str:
    """Preserve the upstream algorithm and tile schedule, parameterize Hq/Hkv/D."""
    source = safe_rank_source(source)
    edits = {
        "theta: tl.constexpr, NB_TOKENS: tl.constexpr)":
            "theta: tl.constexpr, NB_TOKENS: tl.constexpr, HEAD_DIM: tl.constexpr)",
        "DIM: tl.constexpr = 128  # in model, dim = self.params.dim // self.params.n_heads":
            "DIM: tl.constexpr = HEAD_DIM",
        "DIM_2: tl.constexpr = 64": "DIM_2: tl.constexpr = HEAD_DIM // 2",
        'key=["seq_len"]': 'key=["seq_len", "D", "NUM_HEADS", "NUM_KV_HEADS", "NUM_GROUPS"]',
        "R, D, seq_len,":
            "R, D: tl.constexpr, seq_len,\n    NUM_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,",
        "HEAD_GROUPS_ID = pid_h // (32 // NUM_GROUPS)":
            "HEAD_GROUPS_ID = pid_h // (NUM_HEADS // NUM_GROUPS)\n"
            "    pid_kv = pid_h // (NUM_HEADS // NUM_KV_HEADS)",
        "b_ptr + pid_h * stride_bz": "b_ptr + pid_kv * stride_bz",
        "theta=THETA, NB_TOKENS=BLOCK_SIZE_L)":
            "theta=THETA, NB_TOKENS=BLOCK_SIZE_L, HEAD_DIM=D)",
        "num_heads,rank_per_head_groups, head_dim = b.shape":
            "num_kv_heads,rank_per_head_groups, basis_dim = b.shape\n"
            "    assert basis_dim == head_dim and num_heads % num_kv_heads == 0\n"
            "    assert num_kv_heads % x.shape[0] == 0",
        "BLOCK_SIZE_D = 64\n": "BLOCK_SIZE_D = head_dim // 2\n",
        'grid = lambda META: (32, triton.cdiv(seq_len, META["BLOCK_SIZE_L"]))':
            'grid = lambda META: (num_heads, triton.cdiv(seq_len, META["BLOCK_SIZE_L"]))',
        "D = head_dim,": "D = head_dim,\n        NUM_HEADS = num_heads, NUM_KV_HEADS = num_kv_heads,",
        "def abx(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:":
            "def abx(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, theta: float = 10000.) -> torch.Tensor:",
        "THETA = 10000.,": "THETA = theta,",
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError(f"Unexpected pinned kernel layout: {old}")
        source = source.replace(old, new)
    # The upstream torch_abx and demo below the wrapper still assume D128.
    # Keep that source for attribution; the benchmark never calls that oracle.
    return source


def load_kernel(output: Path):
    upstream = output / "upstream"
    provenance = fetch_sources(upstream)
    code = geometry_source((upstream / "abx_rope.py").read_text())
    derived = output / "geometry_source"
    derived.mkdir(exist_ok=True)
    (derived / "abx_rope.py").write_text(code)
    for name in ("pytorch_reference.py", "LICENSE"):
        (derived / name).write_bytes((upstream / name).read_bytes())
    # Package loading avoids modifying sys.path or the original benchmark.
    spec = importlib.util.spec_from_file_location(
        "palu_shape_kernel", derived / "abx_rope.py",
        submodule_search_locations=[str(derived)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    provenance.update(
        derived_sha256=hashlib.sha256(code.encode()).hexdigest(),
        changes="Token/rank bounds; Hq/Hkv group mapping; constexpr head dimension and RoPE theta; dynamic launch grid",
        tile_schedule="Original BLOCK_L=64, BLOCK_R=32, warps=4, stages=1; no autotuning search",
    )
    return module.abx, provenance


def rank_profile(paths: list[Path]) -> dict:
    """Freeze K/V proportions from measured checkpoints, never from latency."""
    profiles, sources = {}, {}
    for path in paths:
        report = json.loads(path.read_text())
        if report["status"] != "succeeded":
            raise ValueError("Rank profiles require completed real-checkpoint evidence")
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for ratio in report["ratios"]:
            layers = {}
            for row in report["checks"]:
                if row["ratio"] != ratio:
                    continue
                pair = (row["rank_k"], row["rank_v"])
                if row["layer"] in layers and layers[row["layer"]] != pair:
                    raise ValueError("Inconsistent per-layer ranks in the reference evidence")
                layers[row["layer"]] = pair
            if set(layers) != set(report["layers"]):
                raise ValueError("Incomplete real-checkpoint rank profile")
            key = f"{ratio:g}"
            if key in profiles:
                raise ValueError("Duplicate reference ratio")
            total_k = sum(p[0] for p in layers.values())
            total_v = sum(p[1] for p in layers.values())
            profiles[key] = {"mean_rank_k": total_k / len(layers),
                             "mean_rank_v": total_v / len(layers),
                             "k_fraction": total_k / (total_k + total_v),
                             "layers": len(layers), "model": report["model"]}
    return {"profiles": profiles, "source_sha256": sources}


def rank_pair(shape: Geometry, ratio: float, alignment: int, profile: dict) -> tuple[int, int]:
    if not profile["profiles"]:
        rank = shape.rank(ratio, alignment)
        return rank, rank
    # Validate arguments using the same rules as the balanced control.
    shape.rank(ratio, alignment)
    width = shape.group_size * shape.head_dim
    total = max(2 * alignment, round(2 * ratio * width / alignment) * alignment)
    share = profile["profiles"][f"{ratio:g}"]["k_fraction"]
    key_rank = round(total * share / alignment) * alignment
    key_rank = min(width, total - alignment, max(alignment, total - width, key_rank))
    return key_rank, total - key_rank


def cells(args) -> list[dict]:
    if getattr(args, "paper_shapes", False):
        result = []
        shapes = (("Llama-2-7B", 32, 32, 10000.), ("Llama-2-13B", 40, 40, 10000.),
                  ("Llama-3-8B", 32, 8, 500000.), ("Llama-3-70B", 64, 8, 500000.))
        for name, heads, kv_heads, theta in shapes:
            selected = copy.copy(args)
            selected.paper_shapes = False
            selected.heads, selected.head_dims, selected.gqa_ratios = [heads], [128], [heads // kv_heads]
            selected.rope_theta = theta
            result.extend({**cell, "model": name} for cell in cells(selected))
        return result
    result = []
    profile = rank_profile(args.profile_sources)
    for heads, dim, gqa, ratio, length, policy in itertools.product(
        args.heads, args.head_dims, args.gqa_ratios, args.ratios, args.lengths, args.policies
    ):
        shape = Geometry(heads, dim, gqa, args.group_size)
        rk, rv = rank_pair(shape, ratio, args.rank_alignment, profile)
        result.append({**asdict(shape), "kv_heads": shape.kv_heads,
                       "hidden_size": shape.hidden_size, "groups": shape.groups,
                       "requested_ratio": ratio, "rank_k": rk, "rank_v": rv,
                       "achieved_ratio": (rk + rv) / (2 * shape.group_size * dim),
                       "rope_theta": args.rope_theta,
                       "length": length, "policy": policy})
    return result


def _atomic_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def measure_cell(cell: dict, args, abx) -> tuple[dict, list[dict]]:
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding

    from aftermath_kv.benchmarks.benchmark_palu_llama2_latency import rotate
    from aftermath_kv.models.modeling_llama_palu import LlamaPaluAttention, PaluDynamicCache

    h, hk, d = cell["query_heads"], cell["kv_heads"], cell["head_dim"]
    g, rk, rv, length = cell["groups"], cell["rank_k"], cell["rank_v"], cell["length"]
    cfg = LlamaConfig(hidden_size=cell["hidden_size"], num_attention_heads=h,
                      num_key_value_heads=hk, head_dim=d, num_hidden_layers=1,
                      intermediate_size=cell["hidden_size"], attention_dropout=0.,
                      max_position_embeddings=max(length + args.warmups + args.repeats + 1, 4096),
                      rope_theta=cell["rope_theta"])
    cfg._attn_implementation = "eager"
    torch.manual_seed(args.seed)
    native = LlamaAttention(cfg, layer_idx=0).half().cuda().eval()
    target = LlamaPaluAttention({"k": [rk] * g, "v": [rv] * g}, cfg, layer_idx=0).half().cuda().eval()
    # Production factors use torch.empty: explicitly fill every parameter.
    for parameter in target.parameters():
        parameter.normal_(std=1 / math.sqrt(parameter.shape[-1]))
    target.q_proj.weight.copy_(native.q_proj.weight)
    rotary = LlamaRotaryEmbedding(config=cfg).cuda()  # FP32 inv_freq, including the oracle.
    target.rotary_emb = rotary
    x = torch.randn(1, 1, cell["hidden_size"], dtype=torch.float16, device="cuda")
    positions = torch.arange(length + 1, device="cuda")[None]
    qpos = positions[:, -1:]
    basis = target.k_proj.up.reshape(g, cell["group_size"], d, rk).permute(0, 1, 3, 2)
    basis = basis.reshape(hk, rk, d).contiguous()
    dense_k = torch.randn(1, hk, length, d, dtype=x.dtype, device=x.device)
    dense_v = torch.randn_like(dense_k)
    latent_k = torch.randn(1, g, length, rk, dtype=x.dtype, device=x.device)
    latent_v = torch.randn(1, g, length, rv, dtype=x.dtype, device=x.device)
    dense_cache = PrefixCache(dense_k, dense_v, cell["policy"], args.warmups + args.repeats)
    cache = PrefixCache(latent_k, latent_v, cell["policy"], args.warmups + args.repeats)

    def baseline(backend):
        cfg._attn_implementation = backend
        return native(hidden_states=x, position_embeddings=rotary(x, qpos),
                      attention_mask=None, past_key_values=dense_cache)[0]

    def compressed():
        query = target.q_proj(x).view(1, 1, h, d).transpose(1, 2)
        cos, sin = rotary(query, qpos)
        query = rotate(query, cos[:, None], sin[:, None])
        keys, values = cache.update(target.k_proj.project(x).transpose(1, 2),
                                    target.v_proj.project(x).transpose(1, 2))
        scores = abx(query.squeeze(0), basis, keys.squeeze(0), theta=cell["rope_theta"]) * d**-.5
        probabilities = scores.float().softmax(-1).to(x.dtype).view(1, g, h // g, -1)
        context = torch.matmul(probabilities, values).reshape(1, 1, h * rv)
        return target.o_proj(context)

    class OracleCache(PaluDynamicCache):
        def __init__(self):
            self.inner = PrefixCache(latent_k, latent_v, "fixed", 1)

        def update(self, k, v, *a, **kw):
            return self.inner.update(k, v)

        def positions(self, layer_idx):
            return positions

    cfg._attn_implementation = "eager"
    expected = target(x, position_ids=qpos, past_key_value=OracleCache(), use_cache=True)[0]
    actual = compressed()
    compressed_error = relative_l2(actual, expected)
    dense_cache.reset()
    eager = baseline("eager")
    dense_cache.reset()
    sdpa = baseline("sdpa")
    baseline_error = relative_l2(sdpa, eager)
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()
                  and torch.isfinite(eager).all() and torch.isfinite(sdpa).all())
    check = {**cell, "compressed_relative_l2": compressed_error,
             "sdpa_vs_eager_relative_l2": baseline_error, "finite": finite}
    if not finite or max(compressed_error, baseline_error) > args.tolerance:
        raise ValueError(f"Correctness gate failed: {check}")
    torch.cuda.reset_peak_memory_stats()
    functions = {"hf_eager": lambda: baseline("eager"), "hf_sdpa": lambda: baseline("sdpa"),
                 "palu_triton": compressed}
    measurements = []
    for round_id in range(args.rounds):
        backends = list(functions)
        shift = round_id % len(backends)
        for backend in backends[shift:] + backends[:shift]:
            measured = timing(functions[backend], cache if backend == "palu_triton" else dense_cache,
                              args.warmups, args.repeats)
            measurements.append({**cell, "round": round_id, "backend": backend, **measured})
    check["peak_allocated_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return check, measurements


def run(args) -> None:
    grid = cells(args)
    if args.dry_run:
        print(json.dumps({"cells": len(grid), "rounds": args.rounds,
                          "timed_calls": len(grid) * args.rounds * 3 * args.repeats,
                          "scope": __doc__, "grid": grid}, indent=2))
        return
    import transformers
    import triton

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "results.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}; use a new output directory")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    abx, provenance = load_kernel(args.output)
    started = time.monotonic()
    sources = [Path(__file__), module_file("aftermath_kv.benchmarks.benchmark_palu_llama2_latency"),
               module_file("aftermath_kv.benchmarks.benchmark_palu_author_control"),
               module_file("aftermath_kv.benchmarks.benchmark_recalkv_paper_protocol"),
               module_file("aftermath_kv.models.modeling_llama_palu"), module_file("aftermath_kv.decomposition.palu"),
               module_file("aftermath_kv.models.attention")]
    report = {"schema_version": 1, "status": "running", "scope": "synthetic attention-module shape timings",
              "model_quality_evaluated": False, "speedups_measured_not_extrapolated": True,
              "grid": grid, "rows": [], "checks": [], "kernel": provenance,
              "rounds": args.rounds, "warmups": args.warmups, "repeats": args.repeats,
              "seed": args.seed, "tolerance": args.tolerance, "dtype": "float16",
              "command": sys.argv,
              "protocol": {"batch": 1, "decode_tokens": 1, "hidden_size": "Hq * D",
                           "rope_theta": args.rope_theta,
                           "model_geometry_reference": {
                               "path": str(args.model_config),
                               "sha256": hashlib.sha256(args.model_config.read_bytes()).hexdigest(),
                               "config": json.loads(args.model_config.read_text()),
                           } if args.model_config else None,
                           "grouping": "Adjacent KV heads, no reordering",
                           "rank_profile": rank_profile(args.profile_sources),
                           "rank_policy": "Reference mean K/V proportions, aligned total budget" if args.profile_sources else "Equal K/V ranks",
                           "rank_alignment": args.rank_alignment,
                           "included": "Q/K/V projections, query RoPE, cache update, scores, softmax, values, folded output projection",
                           "excluded": "prefill, JIT compilation, training, MLP, scheduler, sampling",
                           "growing": "Original author-style fixed query position; prefix grows over warmups/repeats; synthetic timing only",
                           "correctness": "Compressed vs production LlamaPaluAttention; native SDPA vs native eager, each on identical inputs",
                           "data": "Seeded synthetic weights and KV operands; native and compressed represent different synthetic operators"},
              "environment": {"device": torch.cuda.get_device_name(),
                              "capability": list(torch.cuda.get_device_capability()),
                              "torch": torch.__version__, "triton": triton.__version__,
                              "transformers": transformers.__version__, "cuda": torch.version.cuda,
                              "python": platform.python_version(),
                              "git": _git_commit(Path.cwd()),
                              "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).splitlines()[0]},
              "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    _atomic_report(path, report)
    try:
        for index, cell in enumerate(grid):
            check, measured = measure_cell(cell, args, abx)
            report["checks"].append(check)
            report["rows"].extend(measured)
            report["elapsed_seconds"] = time.monotonic() - started
            _atomic_report(path, report)
            print(json.dumps({"completed_cells": index + 1, "total_cells": len(grid), **check}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        report["status"] = "succeeded"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_cell=cell)
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _atomic_report(path, report)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper-shapes", action="store_true", help="Figure 7's four native Llama geometries")
    parser.add_argument("--heads", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--head-dims", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--gqa-ratios", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--rank-alignment", type=int, default=8)
    parser.add_argument("--model-config", type=Path,
                        help="Pinned native Llama config.json; derive exact Hq/Hkv/D/hidden size and unscaled RoPE")
    parser.add_argument("--rope-theta", type=float, default=10000.)
    parser.add_argument("--profile-sources", type=Path, nargs="+", default=[],
                        help="Completed real-checkpoint timing JSONs used only for their per-layer K/V ranks")
    parser.add_argument("--ratios", type=float, nargs="+", default=[.3, .4, .5, .6, .7])
    parser.add_argument("--lengths", type=int, nargs="+", default=[16384])
    parser.add_argument("--policies", nargs="+", choices=["fixed", "growing"], default=["fixed", "growing"])
    parser.add_argument("--warmups", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1373)
    parser.add_argument("--tolerance", type=float, default=.02)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.paper_shapes and not args.profile_sources and not args.dry_run:
        parser.error("Figure 7 requires --profile-sources from the trained Llama-2 rank allocation")
    if args.paper_shapes and args.model_config:
        parser.error("--paper-shapes and --model-config are separate geometry protocols")
    if args.model_config:
        config = json.loads(args.model_config.read_text())
        if (config.get("model_type") != "llama" or config.get("rope_scaling")
                or config.get("attention_bias", False) or config.get("partial_rotary_factor", 1.) != 1.):
            parser.error("This kernel requires bias-free Llama attention with full, unscaled RoPE")
        h = config["num_attention_heads"]
        hk = config.get("num_key_value_heads", h)
        d = config.get("head_dim") or config["hidden_size"] // h
        if h % hk or config["hidden_size"] != h * d:
            parser.error("This geometry benchmark requires hidden_size = query_heads * head_dim")
        args.heads, args.head_dims, args.gqa_ratios = [h], [d], [h // hk]
        args.rope_theta = float(config.get("rope_theta") or 10000.)
    if not math.isfinite(args.rope_theta) or args.rope_theta <= 0:
        parser.error("Positive finite RoPE theta required")
    if min(args.warmups, args.repeats, args.rounds, *args.lengths) < 1 or not 0 < args.tolerance < 1:
        parser.error("Positive counts, lengths and a tolerance in (0,1) required")
    for values in (args.heads, args.head_dims, args.gqa_ratios, args.ratios, args.lengths, args.policies):
        if len(values) != len(set(values)):
            parser.error("Duplicate sweep coordinates")
    cells(args)  # Fail before allocating or creating outputs for invalid geometry.
    return args


if __name__ == "__main__":
    run(parse_args())
