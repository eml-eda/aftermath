"""Execute the pinned authors' timing function, isolating cache and timer policy.

The published kernel lacks tail masks but its growing-cache benchmark creates
partial tiles. Original files are preserved; only two memory-safety masks are
added in a separate, hash-recorded derived source. No production code changes.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import statistics
import sys
import urllib.request
from pathlib import Path
from unittest.mock import patch

import torch

from aftermath_kv.benchmarks.benchmark_palu_author_control import (
    UPSTREAM,
    build_author_modules,
    fetch_sources,
    load_authors,
    relative_l2,
    retained_ratio,
)

EXTRA_HASHES = {
    "run_latency_attention.py": "70c7f9534aad8cf0037bfb71f7de65279876a2eaa932b4acd205b57b0954651e",
    "requirements.txt": "f3893b0579887168594e205c90e0d583d4b5ee245d44c2dc55ea5e7b0a8c629e",
}


def tail_mask_source(source: str) -> str:
    """Exactly two safety changes; refuse an unexpected source layout."""
    edits = {
        "x = tl.load(X_ptrs)":
            "x = tl.load(X_ptrs, mask=offs_ls[:, None] < seq_len, other=0)",
        "tl.store(O_ptrs, abx[None, :])":
            "tl.store(O_ptrs, abx[None, :], mask=offs_ls[None, :] < seq_len)",
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError("Unexpected upstream kernel layout")
        source = source.replace(old, new)
    return source


class FixedAppendCache:
    """Same initial prefix and query position as DynamicCache, no repeated cat."""

    def __init__(self):
        self.keys = self.values = None
        self.prefix = self.length = 0

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        if self.keys is None:
            self.prefix = self.length = keys.shape[-2]
            self.keys = keys.new_empty(*keys.shape[:-2], self.prefix + 1, keys.shape[-1])
            self.values = values.new_empty(*values.shape[:-2], self.prefix + 1, values.shape[-1])
            self.keys[..., :self.prefix, :].copy_(keys)
            self.values[..., :self.prefix, :].copy_(values)
        else:
            if keys.shape[-2] != 1 or values.shape[-2] != 1:
                raise ValueError("Only single-token cache updates are supported")
            self.keys[..., -1:, :].copy_(keys)
            self.values[..., -1:, :].copy_(values)
            self.length = self.prefix + 1
        return self.keys, self.values

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.prefix

    def get_seq_length(self, layer_idx=0):
        return self.length


def prepare_sources(upstream: Path, output: Path):
    provenance = fetch_sources(upstream)
    for name, digest in EXTRA_HASHES.items():
        target = upstream / name
        if not target.exists():
            target.write_bytes(urllib.request.urlopen(f"{UPSTREAM}/{name}", timeout=30).read())
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected upstream file: {name}")
        provenance["sha256"][name] = digest
    derived = output / "tail_safe_source"
    derived.mkdir(parents=True, exist_ok=True)
    for name in ["palu_attention.py", "pytorch_reference.py", "LICENSE"]:
        (derived / name).write_bytes((upstream / name).read_bytes())
    (derived / "abx_rope.py").write_text(tail_mask_source((upstream / "abx_rope.py").read_text()))
    provenance["tail_safe_kernel_sha256"] = hashlib.sha256((derived / "abx_rope.py").read_bytes()).hexdigest()
    provenance["kernel_changes"] = ["mask final token tile input loads", "mask final token tile output stores"]
    modules = load_authors(derived)
    # The unchanged benchmark imports kernel.palu_attention. Register its package
    # explicitly, without sys.path mutation or changing the upstream script.
    sys.modules["kernel"] = sys.modules["palu_author_control"]
    sys.modules["kernel.palu_attention"] = modules["palu_attention"]
    spec = importlib.util.spec_from_file_location("recalkv_original_benchmark", upstream / "run_latency_attention.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    return modules, benchmark, provenance


@torch.inference_mode()
def tail_checks(module):
    rows = []
    for length in [1, 63, 64, 65, 4097]:
        q = torch.randn(32, 1, 128, device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn(32, 64, 128, device="cuda", dtype=torch.float16) * 0.1
        x = torch.randn(8, length, 64, device="cuda", dtype=torch.float16) * 0.1
        actual = module.abx(q, b, x)
        expected = module.torch_abx(q, b, x)
        error = relative_l2(actual, expected)
        rows.append({"length": length, "relative_l2": error})
        if not bool(torch.isfinite(actual).all()) or error > 0.01:
            raise ValueError(f"Tail safety numerical check failed at length {length}: {error}")
    return rows


class TimedModule(torch.nn.Module):
    def __init__(self, target, per_call, event_factory):
        super().__init__()
        self.target, self.config = target, target.config
        self.per_call, self.event_factory = per_call, event_factory
        self.calls, self.samples = 0, []
        self.last = None

    def forward(self, *args, **kwargs):
        if self.per_call and self.calls >= 25:
            start, end = self.event_factory(enable_timing=True), self.event_factory(enable_timing=True)
            start.record()
            result = self.target(*args, **kwargs)
            end.record()
            end.synchronize()
            self.samples.append(start.elapsed_time(end))
        else:
            result = self.target(*args, **kwargs)
        self.calls += 1
        self.last = result[0]
        return result


def run_cell(benchmark, target, length, rank_k, rank_v, cache_policy, timer, repeats):
    """Run the actual unchanged profile_tpot; intercept events for full precision."""
    from transformers import DynamicCache

    events, caches = [], []
    original_event = torch.cuda.Event

    def event_factory(*args, **kwargs):
        event = original_event(*args, **kwargs)
        if kwargs.get("enable_timing"):
            events.append(event)
        return event

    def cache_factory():
        cache = DynamicCache() if cache_policy == "growing" else FixedAppendCache()
        caches.append(cache)
        return cache

    wrapped = TimedModule(target, timer == "per_call", original_event)
    compressed = hasattr(target, "group_rank_k")
    shape_k = (1, 8, length, rank_k) if compressed else (1, 32, length, 128)
    shape_v = (1, 8, length, rank_v) if compressed else (1, 32, length, 128)
    # Each pair starts from the same RNG state. Shapes differ by design.
    torch.manual_seed(1373)
    with patch.object(benchmark, "DynamicCache", cache_factory), patch.object(torch.cuda, "Event", event_factory):
        benchmark.profile_tpot(wrapped, shape_k, shape_v, prompt_len=length, repeats=repeats,
                               cache_graph=False, torch_profile=False)
    torch.cuda.synchronize()
    if wrapped.calls != 25 + repeats or len(events) != 2:
        raise ValueError(f"Unexpected original benchmark schedule: calls={wrapped.calls}, events={len(events)}")
    if not bool(torch.isfinite(wrapped.last).all()):
        raise ValueError("Nonfinite attention output")
    expected_length = length + 25 + repeats if cache_policy == "growing" else length + 1
    if caches[0].get_seq_length() != expected_length:
        raise ValueError("Unexpected cache growth in protocol control")
    whole_ms = events[0].elapsed_time(events[1]) / repeats
    mean_ms = statistics.mean(wrapped.samples) if wrapped.samples else whole_ms
    return {"pathway": "compressed" if compressed else "native_eager", "cache_policy": cache_policy,
            "timer": timer, "nominal_prefix": length, "warmup_calls": 25, "timed_calls": repeats,
            "final_cache_length": caches[0].get_seq_length(), "mean_ms": mean_ms,
            "median_ms": statistics.median(wrapped.samples) if wrapped.samples else None,
            "outer_loop_ms_per_call": whole_ms, "per_call_ms": wrapped.samples,
            "finite": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 65536])
    parser.add_argument("--rank-k", type=int, default=64)
    parser.add_argument("--rank-v", type=int, default=240)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    ratio = retained_ratio(args.rank_k, args.rank_v)
    if args.rounds < 1 or args.repeats < 1 or any(length < 1 for length in args.lengths):
        raise ValueError("Positive rounds, repeats and lengths required")
    if (args.output / "results.json").exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    modules, benchmark, provenance = prepare_sources(args.upstream, args.output)
    from palu_vllm.benchmark import software_hardware
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaConfig

    torch.set_num_threads(1)
    torch.manual_seed(1373)
    report = {"status": "running", "sources": provenance, "environment": software_hardware(),
              "rank_k": args.rank_k, "rank_v": args.rank_v, "retained_ratio": ratio,
              "rounds": args.rounds, "repeats": args.repeats, "rows": [],
              "lengths": args.lengths, "seed": 1373,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "notes": ["synthetic Llama attention module, not Qwen or end-to-end inference",
                        "Blackwell, not A800; original torch/triton pins not matched",
                        "transformers 4.36.2 required by legacy wrapper despite requirements pin 4.44.2",
                        "original timing function unchanged; kernel has exactly two tail safety masks",
                        "original growing procedure fixes query position while cache length increases"]}

    def save():
        path = args.output / "results.json"
        temporary = path.with_suffix(".partial")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)

    save()
    try:
        report["tail_checks"] = tail_checks(modules["abx_rope"])
        config = LlamaConfig(max_position_embeddings=300000)
        config.group_size, config.num_groups = 4, 8
        config.total_rank_k, config.total_rank_v = args.rank_k * 8, args.rank_v * 8
        with torch.inference_mode():
            native, compressed = build_author_modules(LlamaAttention, modules["palu_attention"].LlamaPaluAttention, config)
            for length in args.lengths:
                for cache_policy in ["fixed", "growing"]:
                    for timer in ["per_call", "whole_loop"]:
                        for round_id in range(args.rounds):
                            targets = [native, compressed] if round_id % 2 == 0 else [compressed, native]
                            for target in targets:
                                row = run_cell(benchmark, target, length, args.rank_k, args.rank_v,
                                               cache_policy, timer, args.repeats)
                                row["round"] = round_id
                                report["rows"].append(row)
                                save()
                                print(json.dumps({k: v for k, v in row.items() if k != "per_call_ms"}), flush=True)
        report["status"] = "succeeded"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
