"""Unmodified PALU/ReCalKV source control and incremental attention-core ablations.

Run in an isolated Transformers 4.36.2 overlay for the unchanged authors'
attention module. No model download/training and no vLLM scheduler are involved.
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import time
import types
import urllib.request
from pathlib import Path

import torch

REVISION = "ea548d5c6c648316f009770a2e54b80fa16c6b06"
UPSTREAM = "https://raw.githubusercontent.com/XIANGLONGYAN/ReCalKV/" + REVISION
EXPECTED = {
    "abx_rope.py": "4678e2232bc149713f394e4a724fe900da1c4f26c7c35941524b9f6d374f3980",
    "palu_attention.py": "c088dc61da091223ba5cca37609f4672f0f89165ee6697c5b09c461401ab190c",
    "pytorch_reference.py": "18a14a41200478d4a3bb832911b572b1da599b416c80031c7ce8f84193696745",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}


def fetch_sources(directory: Path) -> dict:
    """Cache pinned authors' files unchanged, verifying known source hashes."""
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ["abx_rope.py", "palu_attention.py", "pytorch_reference.py", "LICENSE"]:
        path = directory / name
        if not path.exists():
            url = f"{UPSTREAM}/" + (name if name == "LICENSE" else f"kernel/{name}")
            data = urllib.request.urlopen(url, timeout=30).read()
            path.write_bytes(data)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in EXPECTED and digest != EXPECTED[name]:
            raise ValueError(f"Unexpected upstream source: {name}")
        hashes[name] = digest
    return {"repository": "https://github.com/XIANGLONGYAN/ReCalKV",
            "revision": REVISION, "sha256": hashes}


def load_authors(directory: Path):
    package = types.ModuleType("palu_author_control")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    modules = {}
    for name in ["pytorch_reference", "abx_rope", "palu_attention"]:
        qualified = f"{package.__name__}.{name}"
        spec = importlib.util.spec_from_file_location(qualified, directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def relative_l2(actual, expected):
    return float((actual.float() - expected.float()).norm()
                 / expected.float().norm().clamp_min(1e-20))


def retained_ratio(rank_k: int, rank_v: int) -> float:
    """Four heads of dimension 128 per group; only upstream K requires k32."""
    if rank_k < 32 or rank_k > 512 or rank_k % 32 or not 1 <= rank_v <= 512:
        raise ValueError("K rank must be a multiple of 32 in [32,512]; V rank in [1,512]")
    return (rank_k + rank_v) / 1024


def measure(function, repeats: int) -> dict:
    for _ in range(25):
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
    return {"median_ms": statistics.median(samples), "mean_ms": statistics.mean(samples),
            "raw_ms": samples}


def fixed_prefix_cache(keys, values, length):
    """Keep the module unchanged without growing its cache across timing repeats."""
    from transformers import DynamicCache

    class FixedCache(DynamicCache):
        def get_usable_length(self, new_seq_length, layer_idx=0):
            return length - 1

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            keys[..., -1:, :].copy_(key_states)
            values[..., -1:, :].copy_(value_states)
            return keys, values

    return FixedCache()


def build_author_modules(native_factory, author_factory, config, device: str = "cuda") -> tuple:
    """The unmodified authors' converter expects FP32 CPU weights/factors."""
    native = native_factory(config, layer_idx=0).to(device="cpu", dtype=torch.float32).eval()
    compressed = author_factory.from_attention(native, config)
    # Casting before from_attention mixes FP16 source O with FP32 SVD factors.
    native = native.to(device=device, dtype=torch.float16).eval()
    compressed = compressed.to(device=device, dtype=torch.float16).eval()
    return native, compressed


@torch.inference_mode()
def module_controls(modules, lengths, repeats, rank_k=128, rank_v=384):
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaConfig

    config = LlamaConfig(max_position_embeddings=300000)
    config.group_size, config.num_groups = 4, 8
    config.total_rank_k, config.total_rank_v = 8 * rank_k, 8 * rank_v
    native, compressed = build_author_modules(
        LlamaAttention, modules["palu_attention"].LlamaPaluAttention, config,
    )
    x = torch.randn(1, 1, 4096, device="cuda", dtype=torch.float16)
    rows = []
    for length in lengths:
        position = torch.tensor([[length - 1]], device="cuda")
        keys = torch.randn(1, 32, length, 128, device="cuda", dtype=torch.float16)
        values = torch.randn_like(keys)
        latent_k = torch.randn(1, 8, length, rank_k, device="cuda", dtype=torch.float16)
        latent_v = torch.randn(1, 8, length, rank_v, device="cuda", dtype=torch.float16)
        dense_cache = fixed_prefix_cache(keys, values, length)
        latent_cache = fixed_prefix_cache(latent_k, latent_v, length)

        def dense(position=position, dense_cache=dense_cache):
            return native(x, position_ids=position, past_key_value=dense_cache)[0]

        def low_rank(position=position, latent_cache=latent_cache):
            return compressed(x, position_ids=position, past_key_value=latent_cache)[0]

        # Different synthetic weights/caches: this is latency, not a quality claim.
        finite = bool(torch.isfinite(dense()).all() and torch.isfinite(low_rank()).all())
        if not finite:
            raise ValueError("Nonfinite upstream attention output")
        row = {"scope": "unchanged_author_attention_module", "length": length,
               "retained_cache_ratio": retained_ratio(rank_k, rank_v),
               "rank_k_per_group": rank_k, "rank_v_per_group": rank_v,
               "cache_policy": "fixed_preallocated_prefix",
               "native_eager": measure(dense, repeats),
               "author_compressed": measure(low_rank, repeats), "finite": finite}
        row["speedup"] = row["native_eager"]["median_ms"] / row["author_compressed"]["median_ms"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


@torch.inference_mode()
def core_case(modules, length, repeats, kv_heads, normalize, paged, theta,
              rank_k=128, rank_v=384):
    """Hold operands fixed within each pair; separate stages from total latency."""
    import triton
    from palu_vllm.score_decode import _scores

    torch.manual_seed(1373)
    heads, dim, groups, rk, rv = 32, 128, kv_heads // 4, rank_k, rank_v
    width = groups * (rk + rv)
    block = 16 if paged else length
    pages = length // block
    logical = torch.randn(length, width, device="cuda", dtype=torch.float16) * 0.1
    up = torch.randn(groups, 4 * dim, rk, device="cuda", dtype=torch.float16) * 0.1
    query = torch.randn(1, heads, dim, device="cuda", dtype=torch.float16) * 0.1
    cache = torch.empty(pages, 1, block, width, device="cuda", dtype=torch.float16)
    table = torch.randperm(pages, device="cuda").int()[None] if paged else torch.zeros(
        1, 1, device="cuda", dtype=torch.int32)
    cache[table[0].long(), 0] = logical.reshape(pages, block, width)
    latent_k = logical[:, :groups * rk].reshape(length, groups, rk)
    latent_v = logical[:, groups * rk:].reshape(length, groups, rv).permute(1, 0, 2).contiguous()
    norm = torch.ones(dim, device="cuda", dtype=torch.float16)
    freq = 1 / (theta ** (torch.arange(0, dim, 2, device="cuda").float() / dim))
    scores = torch.empty(1, heads, length, device="cuda", dtype=torch.float32)
    starts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([length], device="cuda", dtype=torch.int32)

    def adapted_scores():
        return _scores[(heads, 1, triton.cdiv(length, 64))](
            query, cache, table, starts, lengths, up, norm, up, freq, up, scores,
            heads, kv_heads, groups, rk, dim, block, cache.stride(0), cache.stride(2),
            table.stride(0), length, 1e-6, 1.0, normalize, False, False,
            VECTOR_QK=True, VECTOR_TILE=64, num_warps=4, num_stages=1,
            enable_fp_fusion=False,
        )

    def gather_values():
        positions = torch.arange(length, device="cuda")
        return cache[table[0, positions // block].long(), 0, positions % block,
                     groups * rk:].reshape(length, groups, rv).permute(1, 0, 2)

    def adapted_core():
        adapted_scores()
        probs = torch.softmax(scores, -1).to(query.dtype).view(groups, heads // groups, length)
        return torch.matmul(probs, gather_values() if paged else latent_v)

    keys = torch.einsum("tgr,gdr->tgd", latent_k, up).reshape(length, kv_heads, dim)
    if normalize:
        keys = (keys.float() * torch.rsqrt(keys.float().square().mean(-1, keepdim=True) + 1e-6)).half()
    positions = torch.arange(length, device="cuda")
    angles = positions[:, None].float() * freq[None]
    cos = torch.cat((angles.cos(), angles.cos()), -1).half()[:, None]
    sin = torch.cat((angles.sin(), angles.sin()), -1).half()[:, None]
    rotated = torch.cat((-keys[..., 64:], keys[..., :64]), -1)
    keys = keys * cos + rotated * sin
    indices = torch.arange(heads, device="cuda") // (heads // kv_heads)
    dense_keys = keys[:, indices].permute(1, 0, 2).contiguous()
    # Expanded latent-V reference, NOT a native head_dim=128 V baseline.
    dense_values = latent_v.repeat_interleave(heads // groups, dim=0).contiguous()

    def dense_core():
        weights = torch.matmul(query[0, :, None], dense_keys.transpose(1, 2)) * dim**-0.5
        return torch.matmul(torch.softmax(weights.float(), -1).half(), dense_values)

    result = adapted_core().reshape(heads, rv)
    expected = dense_core().reshape(heads, rv)
    error = relative_l2(result, expected)
    kernel = adapted_scores()
    row = {"scope": "synthetic_attention_core", "length": length, "query_heads": heads,
           "kv_heads": kv_heads, "key_normalization": normalize, "paged": paged,
           "rope_theta": theta, "dense_core_is_native_baseline": False,
           "retained_cache_ratio": retained_ratio(rk, rv), "relative_l2": error,
           "rank_k_per_group": rk, "rank_v_per_group": rv,
           "finite": bool(torch.isfinite(result).all()),
           "correctness_pass": error < 0.01,
           "adapted_core": measure(adapted_core, repeats),
           "dense_core": measure(dense_core, repeats),
           "adapted_scores": measure(adapted_scores, repeats),
           "registers": kernel.n_regs, "spills": kernel.n_spills}
    probabilities = torch.softmax(scores, -1).half().view(groups, heads // groups, length)
    row["softmax"] = measure(lambda: torch.softmax(scores, -1).half(), repeats)
    row["contiguous_pv"] = measure(lambda: torch.matmul(probabilities, latent_v), repeats)
    if paged:
        row["gather"] = measure(gather_values, repeats)
    if kv_heads == 32 and not normalize and not paged:
        b = up.view(groups, 4, dim, rk).reshape(heads, dim, rk).transpose(1, 2).contiguous()
        z = latent_k.permute(1, 0, 2).contiguous()
        q = query[0, :, None].contiguous()

        def author_scores():
            return modules["abx_rope"].abx(q, b, z) * dim**-0.5

        def author_core():
            p = torch.softmax(author_scores().float(), -1).half().view(groups, 4, length)
            return torch.matmul(p, latent_v)

        row["unchanged_author_scores"] = measure(author_scores, repeats)
        row["unchanged_author_core"] = measure(author_core, repeats)
        row["unchanged_author_relative_l2"] = relative_l2(
            author_core().reshape(heads, rv), expected)
        row["unchanged_author_correctness_pass"] = row["unchanged_author_relative_l2"] < 0.01
    print(json.dumps(row), flush=True)
    return row


def core_controls(modules, length, repeats, rank_k=128, rank_v=384):
    return [core_case(modules, length, repeats, *case, rank_k, rank_v) for case in
            [(32, False, False, 10000), (32, True, False, 10000),
             (8, True, False, 10000), (8, True, False, 1000000), (8, True, True, 1000000)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 65536])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rank-k-per-group", type=int, default=128)
    parser.add_argument("--rank-v-per-group", type=int, default=384)
    args = parser.parse_args()
    ratio = retained_ratio(args.rank_k_per_group, args.rank_v_per_group)
    provenance = fetch_sources(args.upstream)
    modules = load_authors(args.upstream)
    if args.prepare_only:
        print(json.dumps(provenance, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repeats < 1 or any(length < 128 or length % 128 for length in args.lengths):
        raise ValueError("Use positive repeats and lengths divisible by 128 (upstream has no tail masks)")
    torch.manual_seed(1373)
    torch.set_num_threads(1)
    from palu_vllm.benchmark import software_hardware

    report = {"status": "running", "upstream": provenance,
              "environment": software_hardware(), "repeats": args.repeats,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "lengths": args.lengths, "rows": [], "started_at": time.time(),
              "rank_k_per_group": args.rank_k_per_group,
              "rank_v_per_group": args.rank_v_per_group, "retained_cache_ratio": ratio,
              "seed": 1373,
              "scope": "synthetic attention only; no end-to-end quality/speed claim"}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        with torch.inference_mode():
            report["module_rows"] = module_controls(
                modules, args.lengths, args.repeats, args.rank_k_per_group, args.rank_v_per_group,
            )
            save()
            for length in args.lengths:
                report["rows"].extend(core_controls(
                    modules, length, args.repeats, args.rank_k_per_group, args.rank_v_per_group,
                ))
                save()
        if not all(row["correctness_pass"] and row.get("unchanged_author_correctness_pass", True)
                   for row in report["rows"]):
            raise ValueError("Attention-core numerical gate failed; timings are diagnostic only")
        report["status"] = "succeeded"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
