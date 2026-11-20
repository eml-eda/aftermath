"""Real-checkpoint, one-token attention latency; not full-model generation speed.

Adapt the pinned authors' key kernel only for token/rank tail safety. Keep
trained factors and cache ranks unchanged. Native eager/SDPA baselines execute
the installed Hugging Face LlamaAttention, not vLLM or a hand-written baseline.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import platform
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open

from aftermath_kv.benchmarks.benchmark_palu_author_control import fetch_sources
from aftermath_kv.benchmarks.benchmark_recalkv_paper_protocol import tail_mask_source

RATIOS = (.9, .7, .6, .5)


def safe_rank_source(source: str) -> str:
    """Bounds checks preserve arbitrary learned ranks, without cache padding."""
    source = tail_mask_source(source)
    edits = {
        "for _ in range(0, tl.cdiv(R, BLOCK_SIZE_R)):":
            "for rank_block in range(0, tl.cdiv(R, BLOCK_SIZE_R)):",
        "mask=offs_ls[:, None] < seq_len, other=0":
            "mask=(offs_ls[:, None] < seq_len) & "
            "(offs_rs[None, :] + rank_block * BLOCK_SIZE_R < R), other=0",
        "b_0 = tl.load(B_ptrs)":
            "b_0 = tl.load(B_ptrs, mask=offs_rs[:, None] + rank_block * BLOCK_SIZE_R < R, other=0)",
        "b_1 = tl.load(B_ptrs + BLOCK_SIZE_D * stride_bd)":
            "b_1 = tl.load(B_ptrs + BLOCK_SIZE_D * stride_bd, "
            "mask=offs_rs[:, None] + rank_block * BLOCK_SIZE_R < R, other=0)",
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError(f"Unexpected pinned kernel layout: {old}")
        source = source.replace(old, new)
    return source


def kernel_source(output: Path):
    upstream = output / "upstream"
    provenance = fetch_sources(upstream)
    derived = output / "rank_tail_safe_source"
    derived.mkdir(exist_ok=True)
    code = safe_rank_source((upstream / "abx_rope.py").read_text())
    (derived / "abx_rope.py").write_text(code)
    (derived / "pytorch_reference.py").write_bytes((upstream / "pytorch_reference.py").read_bytes())
    (derived / "LICENSE").write_bytes((upstream / "LICENSE").read_bytes())
    package = types.ModuleType("palu_llama2_latency_kernel")
    package.__path__ = [str(derived)]
    sys.modules[package.__name__] = package
    for name in ("pytorch_reference", "abx_rope"):
        qualified = f"{package.__name__}.{name}"
        spec = importlib.util.spec_from_file_location(qualified, derived / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    provenance.update(derived_sha256=hashlib.sha256(code.encode()).hexdigest(),
                      changes="Token and rank tail masks only; no padding or factor changes")
    return module.abx, provenance


def attention_weights(directory: Path, layer: int) -> dict:
    """Read only one attention's tensors; never load the full 7B model on GPU."""
    prefix = f"model.layers.{layer}.self_attn."
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        files = {mapping[key] for key in mapping if key.startswith(prefix)}
    else:
        files = {path.name for path in directory.glob("*.safetensors")}
    result = {}
    for filename in sorted(files):
        with safe_open(str(directory / filename), framework="pt", device="cpu") as handle:
            result.update({key.removeprefix(prefix): handle.get_tensor(key)
                           for key in handle.keys() if key.startswith(prefix)})
    if not result:
        raise ValueError(f"No attention weights: {directory}, layer {layer}")
    return result


def weight_fingerprint(weights: dict) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def rotate(states, cos, sin):
    left, right = states.chunk(2, -1)
    return states * cos + torch.cat((-right, left), -1) * sin


class PrefixCache:
    def __init__(self, keys, values, policy, reserve):
        self.prefix = keys.shape[-2]
        self.policy = policy
        self.initial_k, self.initial_v = keys, values
        if policy == "fixed":
            self.k = keys.new_empty(*keys.shape[:-2], self.prefix + 1, keys.shape[-1])
            self.v = values.new_empty(*values.shape[:-2], self.prefix + 1, values.shape[-1])
            self.k[..., :self.prefix, :].copy_(keys)
            self.v[..., :self.prefix, :].copy_(values)
        self.reserve = reserve
        self.reset()

    def reset(self):
        self.length = self.prefix
        if self.policy == "growing":
            self.k, self.v = self.initial_k, self.initial_v

    def update(self, keys, values, *args, **kwargs):
        if self.policy == "growing":
            self.k = torch.cat((self.k, keys), -2)
            self.v = torch.cat((self.v, values), -2)
            self.length += 1
        else:
            self.k[..., -1:, :].copy_(keys)
            self.v[..., -1:, :].copy_(values)
            self.length = self.prefix + 1
        if self.length > self.prefix + self.reserve:
            raise ValueError("Unexpected cache growth")
        return self.k, self.v


def timing(function, cache, warmups, repeats):
    cache.reset()
    for _ in range(warmups):
        function()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        result = function()
    end.record()
    end.synchronize()
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nonfinite timed output")
    expected = cache.prefix + (warmups + repeats if cache.policy == "growing" else 1)
    if cache.length != expected:
        raise ValueError("Incorrect final cache length")
    return {"mean_ms": start.elapsed_time(end) / repeats, "final_cache_length": cache.length}


def relative_l2(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20))


@torch.inference_mode()
def run(args):
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding

    from aftermath_kv.artifacts import _git_commit
    from aftermath_kv.models.modeling_llama_palu import LlamaPaluAttention, PaluDynamicCache

    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "results.json"
    if report_path.exists():
        raise FileExistsError(f"Use a new output directory: {report_path}")
    torch.set_num_threads(1)
    # Resolve the cached snapshot via a required file; snapshot_download rejects
    # otherwise usable caches missing unrelated README/license metadata.
    native_dir = Path(hf_hub_download(args.model, filename="config.json",
                                    revision=args.revision, local_files_only=True)).parent
    cfg = AutoConfig.from_pretrained(native_dir, local_files_only=True)
    rope_parameters = getattr(cfg, "rope_parameters", {}) or {}
    theta = rope_parameters.get("rope_theta", getattr(cfg, "rope_theta", 10000.))
    if (cfg.model_type, cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.hidden_size, theta) != ("llama", 32, 32, 4096, 10000.):
        raise ValueError("Pinned authors' kernel requires Llama2 32-head MHA, D128, theta=10000")
    scaling = rope_parameters or getattr(cfg, "rope_scaling", None) or {}
    if scaling.get("rope_type", scaling.get("type", "default")) != "default":
        raise ValueError("The reused kernel requires unscaled Llama2 RoPE")
    abx, provenance = kernel_source(args.output)
    import transformers
    import triton

    report = {"status": "running", "model": args.model, "revision": args.revision,
              "scope": __doc__, "kernel": provenance, "ratios": args.ratios,
              "layers": args.layers, "lengths": args.lengths, "rounds": args.rounds,
              "warmups": args.warmups, "repeats": args.repeats,
              "dtype": "float16", "seed": 1373, "rows": [], "checks": [], "checkpoints": [],
              "protocol": "One-token decode; prefix prepared outside timing; growing policy fixes query position as public author procedure",
              "context_warning": "Prefixes beyond 4096 are operator-shape tests, not validated Llama2 long-context generation",
              "environment": {"torch": torch.__version__, "triton": triton.__version__,
                              "transformers": transformers.__version__, "python": platform.python_version(),
                              "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                              "git": _git_commit(Path.cwd()),
                              "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        for ratio in args.ratios:
            model_root = (args.models if args.models is not None else
                          args.campaign / "experiments/llama2_7b-palu_plus_plus/palu/models")
            checkpoint = model_root / f"target_kv_ratio_{ratio:g}"
            pc_path = checkpoint / "palu_config.json"
            pc = json.loads(pc_path.read_text())
            report["checkpoints"].append({"path": str(checkpoint.absolute()), "ratio": ratio,
                                           "config_sha256": hashlib.sha256(pc_path.read_bytes()).hexdigest(),
                                           "actual_ratio": pc["actual_ratio"],
                                           "decoder_finetune": pc.get("decoder_finetune")})
            for layer in args.layers:
                native_state = attention_weights(native_dir, layer)
                # Old HF checkpoints serialize inv_freq; current HF regenerates
                # the non-persistent buffer from the pinned, validated config.
                native_state.pop("rotary_emb.inv_freq", None)
                state = attention_weights(checkpoint, layer)
                state_sha = weight_fingerprint(state)
                ranks = pc["layers"][layer]
                cfg._attn_implementation = "eager"
                native = LlamaAttention(cfg, layer_idx=0).half().cuda().eval()
                native.load_state_dict(native_state, strict=True)
                target = LlamaPaluAttention(ranks, cfg, layer_idx=0).half().cuda().eval()
                target.load_state_dict(state, strict=True)
                # .half() also casts non-persistent inv_freq, unlike the native
                # FP32 RoPE initialization. Preserve the frequency precision:
                # FP16 rounding accumulates large phase errors at long prefixes.
                target.rotary_emb = LlamaRotaryEmbedding(config=cfg).cuda()
                if target.k_head_order != tuple(range(32)) or target.k_proj.bias is not None:
                    raise ValueError("AfterMath identity head ordering and bias-free factors required")
                rk, rv = target.k_proj.latent_rank, target.v_proj.latent_rank
                groups = target.k_proj.num_groups
                if groups != target.v_proj.num_groups or groups != 8:
                    raise ValueError("Expected matching four-head K/V groups")
                basis = target.k_proj.up.reshape(groups, 4, 128, rk).permute(0, 1, 3, 2).reshape(32, rk, 128).contiguous()
                rotary = LlamaRotaryEmbedding(config=cfg).cuda()
                for length in args.lengths:
                    torch.manual_seed(1373 + layer)
                    hidden = torch.randn(1, length + 1, 4096, device="cuda", dtype=torch.float16)
                    x = hidden[:, -1:]
                    ids = torch.arange(length + 1, device="cuda")[None]
                    cos, sin = rotary(x, ids)
                    qpos = ids[:, -1:]
                    dense_k = native.k_proj(hidden[:, :-1]).view(1, length, 32, 128).transpose(1, 2)
                    dense_k = rotate(dense_k, cos[:, None, :-1], sin[:, None, :-1])
                    dense_v = native.v_proj(hidden[:, :-1]).view(1, length, 32, 128).transpose(1, 2).contiguous()
                    latent_k = target.k_proj.project(hidden[:, :-1]).transpose(1, 2).contiguous()
                    latent_v = target.v_proj.project(hidden[:, :-1]).transpose(1, 2).contiguous()
                    del hidden
                    for policy in ("fixed", "growing"):
                        dense_cache = PrefixCache(dense_k, dense_v, policy, args.warmups + args.repeats)
                        cache = PrefixCache(latent_k, latent_v, policy, args.warmups + args.repeats)

                        def baseline(backend, native=native, x=x, rotary=rotary,
                                     qpos=qpos, dense_cache=dense_cache):
                            cfg._attn_implementation = backend
                            return native(hidden_states=x, position_embeddings=rotary(x, qpos),
                                          attention_mask=None, past_key_values=dense_cache)[0]

                        def compressed(target=target, x=x, rotary=rotary, qpos=qpos,
                                       cache=cache, basis=basis, groups=groups, rv=rv):
                            query = target.q_proj(x).view(1, 1, 32, 128).transpose(1, 2)
                            qc, qs = rotary(query, qpos)
                            query = rotate(query, qc[:, None], qs[:, None])
                            kl = target.k_proj.project(x).transpose(1, 2)
                            vl = target.v_proj.project(x).transpose(1, 2)
                            kl, vl = cache.update(kl, vl)
                            scores = abx(query.squeeze(0), basis, kl.squeeze(0)) / (128 ** .5)
                            probs = scores.float().softmax(-1).to(x.dtype).view(1, groups, 4, -1)
                            context = torch.matmul(probs, vl).reshape(1, 1, 32 * rv)
                            return target.o_proj(context)

                        # Production compressed PyTorch module is the numerical oracle.
                        class OracleCache(PaluDynamicCache):
                            def __init__(self, keys, values, positions):
                                self.inner = PrefixCache(keys, values, "fixed", 1)
                                self.ids = positions

                            def update(self, k, v, *args, **kwargs):
                                return self.inner.update(k, v)

                            def positions(self, layer_idx):
                                return self.ids

                        cfg._attn_implementation = "eager"
                        expected = target(x, position_ids=qpos,
                                          past_key_value=OracleCache(latent_k, latent_v, ids), use_cache=True)[0]
                        actual = compressed()
                        error = relative_l2(actual, expected)
                        check = {"ratio": ratio, "layer": layer, "length": length, "policy": policy,
                                 "relative_l2": error, "finite": bool(torch.isfinite(actual).all()),
                                 "rank_k": rk, "rank_v": rv, "weight_sha256": state_sha}
                        report["checks"].append(check)
                        save()
                        if not check["finite"] or error > args.tolerance:
                            raise ValueError(f"Kernel correctness gate failed: {check}")
                        functions = {"hf_eager": lambda baseline=baseline: baseline("eager"),
                                     "hf_sdpa": lambda baseline=baseline: baseline("sdpa"),
                                     "palu_plus_plus_triton": compressed}
                        for round_id in range(args.rounds):
                            order = list(functions)
                            shift = round_id % len(order)
                            order = order[shift:] + order[:shift]
                            for backend in order:
                                measured = timing(functions[backend], cache if backend == "palu_plus_plus_triton" else dense_cache,
                                                  args.warmups, args.repeats)
                                report["rows"].append({**check, "backend": backend, "round": round_id,
                                                       "actual_model_ratio": pc["actual_ratio"],
                                                       "actual_layer_ratio": groups * (rk + rv) / (2 * 32 * 128),
                                                       **measured})
                            save()
                        print(json.dumps({**check, "status": "timed"}), flush=True)
                        del cache, dense_cache, actual, expected, functions, baseline, compressed
                    del dense_k, dense_v, latent_k, latent_v, x, cos, sin
                    gc.collect()
                    torch.cuda.empty_cache()
                del native, target, basis, native_state, state
        report["status"] = "succeeded"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaigns/llama2-7b-short-v1"))
    parser.add_argument("--models", type=Path, help="Explicit directory of target_kv_ratio_* checkpoints; overrides the legacy campaign layout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--revision", default="01c7f73d771dfac7d292323805ebc428287df4f9")
    parser.add_argument("--ratios", type=float, nargs="+", default=list(RATIOS))
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(32)))
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 65536])
    parser.add_argument("--warmups", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tolerance", type=float, default=.02)
    args = parser.parse_args()
    if min(args.warmups, args.repeats, args.rounds, *args.lengths) < 1:
        parser.error("Positive timing counts and lengths required")
    if len(set(args.layers)) != len(args.layers) or any(i not in range(32) for i in args.layers):
        parser.error("Unique Llama2 layer indices required")
    return args


if __name__ == "__main__":
    started = time.monotonic()
    run(parse_args())
    print(f"Completed in {time.monotonic() - started:.1f}s", flush=True)
