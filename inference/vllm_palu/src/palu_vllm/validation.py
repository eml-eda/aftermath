"""Full-model engine-vs-Transformers validation on identical token prefixes."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import torch

from palu_vllm.bundle import verify_bundle
from palu_vllm.numerics import decode_split_count
from palu_vllm.numerics import numerical_mode


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a, b = actual.double(), expected.double()
    relative = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
    return {
        "maximum_relative_l2": relative.max().item(),
        "maximum_absolute_error": (a - b).abs().max().item(),
        "top1_agreement": (a.argmax(-1) == b.argmax(-1)).double().mean().item(),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
    }


def reference_consistency(cached: torch.Tensor, uncached: torch.Tensor) -> dict:
    """Triangle-inequality lower bound on matching both reference vectors."""
    a, b = cached.double(), uncached.double()
    bound = (a - b).norm(dim=-1) / (a.norm(dim=-1) + b.norm(dim=-1)).clamp_min(1e-12)
    metrics = error_metrics(cached, uncached)
    metrics["minimum_possible_joint_relative_error"] = bound.max().item()
    metrics["joint_1pct_gate_impossible"] = bool(bound.max() > 1e-2)
    return metrics


def enable_capture(model):
    import types

    original = model.compute_logits
    model._palu_validation_logits = []
    model._palu_validation_frames = []
    impl = model.model.layers[0].self_attn.attn.impl
    attention = impl.forward

    def forward(this, layer, query, key, value, cache, metadata, *args, **kwargs):
        if metadata is None or metadata.seq_lens.numel() != 1:
            raise RuntimeError("Validation capture requires one eager request")
        count = int(metadata.num_actual_tokens)
        end = int(metadata.seq_lens[0])
        model._palu_validation_frames.append({"start": end - count, "end": end})
        return attention(layer, query, key, value, cache, metadata, *args, **kwargs)

    impl.forward = types.MethodType(forward, impl)

    def compute(this, hidden_states):
        logits = original(hidden_states)
        this._palu_validation_logits.append(logits.detach().float().cpu())
        return logits

    model.compute_logits = types.MethodType(compute, model)


def align_capture(records, frames, prompt_length: int, steps: int):
    """Exclude discarded chunk-prefill logits by position, never by blind slicing."""
    if len(records) != len(frames):
        raise RuntimeError("Forward/logit capture counts differ")
    by_position = {}
    chunks = []
    cursor = 0
    for logits, frame in zip(records, frames, strict=True):
        start, end = frame["start"], frame["end"]
        if logits.shape[0] != 1 or start != cursor or end <= start:
            raise RuntimeError("Non-contiguous or batched validation capture")
        cursor = end
        if end <= prompt_length:
            chunks.append(end - start)
        if end >= prompt_length:
            by_position[end - 1] = logits
    expected = list(range(prompt_length - 1, prompt_length + steps - 1))
    if list(by_position) != expected or sum(chunks) != prompt_length:
        raise RuntimeError("Missing or unexpected generation positions in capture")
    return torch.cat([by_position[p] for p in expected]), chunks


def validate(
    model_path: Path,
    reference_python: Path,
    output: Path,
    lengths: list[int],
    steps: int = 128,
    backend: str = "sdpa",
    tokens_file: Path | None = None,
    graphs: bool = False,
    text_file: Path | None = None,
    all_uncached_steps: bool = False,
    numerics: str | None = None,
    max_num_batched_tokens: int = 2048,
    kv_cache_memory_bytes: int | None = None,
    decode_splits: int | None = None,
    skip_uncached: bool = False,
) -> dict:
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    from palu_vllm.benchmark import build_engine
    from palu_vllm.benchmark import shutdown_engine
    from palu_vllm.benchmark import software_hardware

    if skip_uncached and all_uncached_steps:
        raise ValueError("Cannot request and skip uncached diagnostics together")
    manifest = verify_bundle(model_path)
    if graphs:
        raise ValueError("Position-aware correctness validation requires eager execution")
    numerics = numerics or numerical_mode({"backend": backend})
    decode_splits = decode_split_count({"backend": backend, "decode_splits": decode_splits})
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "validation.json"
    report = {
        "status": "running",
        "bundle_id": manifest["bundle_id"],
        "backend": backend,
        "decode_splits": decode_splits,
        "numerics": numerics,
        "gate_policy": "cached-replay-v2",
        "graphs": graphs,
        "all_uncached_steps": all_uncached_steps,
        "skip_uncached": skip_uncached,
        "environment": software_hardware(),
        "reference_python": str(reference_python),
        "reference_environment": json.loads(subprocess.run(
            [str(reference_python), "-c",
             "import importlib.metadata,json; print(json.dumps({n:importlib.metadata.version(n) "
             "for n in ('torch','transformers')}))"],
            capture_output=True, text=True, check=True,
        ).stdout),
    }
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokens_file and text_file:
        raise ValueError("Supply token IDs or text, not both")
    tokens = (
        json.loads(tokens_file.read_text())
        if tokens_file
        else tokenizer.encode(
            text_file.read_text()
            if text_file
            else "A scientific team compared attention mechanisms across several documents. "
            * 4096,
            add_special_tokens=False,
        )
    )
    if (
        not lengths
        or max(lengths) > len(tokens)
        or min(lengths) < 1
        or steps < 2
        or max_num_batched_tokens < 1
    ):
        raise ValueError("Insufficient prompt tokens or invalid lengths/steps")
    config = {
        "model": str(model_path),
        "dtype": manifest["storage_dtype"],
        "max_model_len": max(lengths) + steps,
        "max_num_seqs": 1,
        "backend": backend,
        "numerics": numerics,
        "decode_splits": decode_splits,
        "max_num_batched_tokens": max_num_batched_tokens,
        "graphs": graphs,
        "gpu_memory_utilization": 0.85,
    }
    if kv_cache_memory_bytes is not None:
        config["kv_cache_memory_bytes"] = kv_cache_memory_bytes
    report["max_num_batched_tokens"] = max_num_batched_tokens
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    engine = None
    try:
        engine = build_engine(config)
        engine.apply_model(enable_capture)
        cases = []
        for length in lengths:
            engine.apply_model(lambda m: m._palu_validation_logits.clear())
            engine.apply_model(lambda m: m._palu_validation_frames.clear())
            result = engine.generate(
                {"prompt_token_ids": tokens[:length]},
                SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True),
                use_tqdm=False,
            )[0]
            records = engine.apply_model(lambda m: m._palu_validation_logits)[0]
            frames = engine.apply_model(lambda m: m._palu_validation_frames)[0]
            logits, chunks = align_capture(records, frames, length, steps)
            ids = list(result.outputs[0].token_ids)
            if len(ids) != steps or logits.shape[0] != steps:
                raise RuntimeError(
                    f"Expected {steps} decode logits, got {logits.shape[0]} and {len(ids)} tokens"
                )
            cases.append(
                {
                    "prompt_ids": tokens[:length],
                    "generated_ids": ids,
                    "engine_logits": logits,
                    "prefill_chunks": chunks,
                }
            )
        from palu_vllm.model import runtime_storage

        report["storage"] = engine.apply_model(runtime_storage)[0]
        request = output / "engine_logits.pt"
        reference = output / "reference_logits.pt"
        torch.save(cases, request)
        shutdown_engine(engine)
        engine = None
        # Same GPU is released before starting the Transformers oracle.
        root = Path(__file__).resolve().parents[4]
        # Validate the verified immutable weights, not a potentially modified source.
        reference_checkpoint = model_path
        subprocess.run(
            [
                str(reference_python),
                "-m",
                "aftermath_kv.runtime.inference_reference",
                "--checkpoint",
                str(reference_checkpoint),
                "--request",
                str(request.resolve()),
                "--output",
                str(reference.resolve()),
                *(["--all-uncached-steps"] if all_uncached_steps else []),
                *(["--skip-uncached"] if skip_uncached else []),
            ],
            cwd=root,
            check=True,
        )
        expected = torch.load(reference, map_location="cpu", weights_only=True)
        results = []
        for case, ref in zip(cases, expected, strict=True):
            metrics = error_metrics(case["engine_logits"], ref["cached_logits"])
            uncached = {
                str(index): error_metrics(
                    case["engine_logits"][index : index + 1], logit.unsqueeze(0)
                )
                for index, logit in ref["uncached_logits"].items()
            }
            consistency = {
                str(index): reference_consistency(
                    ref["cached_logits"][index : index + 1], logit.unsqueeze(0)
                )
                for index, logit in ref["uncached_logits"].items()
            }
            results.append(
                {
                    "prompt_length": len(case["prompt_ids"]),
                    "steps": steps,
                    "prefill_chunks": case["prefill_chunks"],
                    "engine_vs_cached": metrics,
                    "engine_vs_uncached": uncached,
                    "reference_self_consistency": consistency,
                }
            )
        report["cases"] = results
        passed = all(
            metric["finite"] and metric["maximum_relative_l2"] <= 1e-2
            for result in results
            for metric in [result["engine_vs_cached"]]
        )
        report["status"] = "passed" if passed else "failed"
        incompatible = any(
            metric["joint_1pct_gate_impossible"]
            for result in results
            for metric in result["reference_self_consistency"].values()
        )
        report["uncached_is_diagnostic"] = True
        report["joint_reference_gate_impossible"] = incompatible
        if not passed:
            report["failure_classification"] = "engine_cached_reference_disagreement"
        report["tokens_source"] = (
            str(tokens_file or text_file)
            if tokens_file or text_file
            else "synthetic validation text"
        )
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        if not passed:
            raise RuntimeError(
                f"Engine correctness gate failed ({report['failure_classification']}); inspect {report_path}"
            )
        return report
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    finally:
        if engine is not None:
            shutdown_engine(engine)


def validate_campaign(config_path: Path, reference_python: Path, steps: int = 128) -> dict:
    """Validate each bundle independently; retain failures and continue other aftermath_kv.models."""
    from palu_vllm.benchmark import atomic_json
    from palu_vllm.benchmark import software_hardware

    config = tomllib.loads(config_path.read_text())
    settings = config["benchmark"]
    backend = settings.get("backend", "sdpa")
    numerics = numerical_mode(settings)
    results = []
    environment = software_hardware()
    for entry in config["models"]:
        if entry.get("method", "baseline") == "baseline":
            continue
        model = Path(entry["model"])
        output = Path(entry["validation"]).parent
        previous_path = output / "validation.json"
        previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
        manifest = verify_bundle(model)
        cfg = json.loads((model / "config.json").read_text())
        bound = int(cfg["max_position_embeddings"]) - max(steps, settings["output_tokens"])
        lengths = sorted({128, *[n for n in settings["prompt_lengths"] if n <= bound]})
        compatible = (
            previous.get("status") == "passed"
            and previous.get("gate_policy") == "cached-replay-v2"
            and previous.get("bundle_id") == manifest["bundle_id"]
            and previous.get("backend") == backend
            and previous.get("numerics") == numerics
            and previous.get("max_num_batched_tokens")
            == settings.get("max_num_batched_tokens", 2048)
            and set(lengths).issubset(
                {
                    case["prompt_length"]
                    for case in previous.get("cases", [])
                    if case["steps"] >= steps
                }
            )
            and previous.get("graphs") == settings.get("graphs", False)
            and previous.get("environment", {}).get("code_sha256") == environment["code_sha256"]
            and previous.get("environment", {}).get("capability") == environment["capability"]
        )
        if compatible:
            results.append({"label": entry["label"], "status": "passed", "resumed": True})
            continue
        try:
            validate(
                model.resolve(),
                reference_python.expanduser().absolute(),
                output.resolve(),
                lengths,
                steps=steps,
                backend=backend,
                numerics=numerics,
                max_num_batched_tokens=settings.get("max_num_batched_tokens", 2048),
                graphs=settings.get("graphs", False),
            )
            results.append({"label": entry["label"], "status": "passed"})
        except Exception as exc:
            results.append({"label": entry["label"], "status": "failed", "error": str(exc)})
    summary = {
        "models": results,
        "passed": sum(r["status"] == "passed" for r in results),
        "failed": sum(r["status"] == "failed" for r in results),
    }
    atomic_json(Path(settings["output"]) / "validation_status.json", summary)
    return summary
