"""Resumable, process-isolated vLLM performance cells with raw request timings."""

from __future__ import annotations

import csv
import gc
import importlib.metadata
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from palu_vllm import VLLM_VERSION
from palu_vllm.bundle import canonical_hash
from palu_vllm.bundle import file_hash
from palu_vllm.bundle import verify_bundle
from palu_vllm.numerics import decode_split_count
from palu_vllm.numerics import numerical_mode


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def software_hardware() -> dict:
    import torch

    versions = {}
    for name in ("vllm", "torch", "triton", "transformers", "palu-vllm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        "versions": versions,
        "python": platform.python_version(),
        "git": git,
        "code_sha256": canonical_hash(
            {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
        ),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi": driver.stdout.strip(),
    }


def build_engine(spec: dict):
    if importlib.metadata.version("vllm") != VLLM_VERSION:
        raise RuntimeError(f"Expected vllm=={VLLM_VERSION}")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM

    overrides = {}
    path = Path(spec["model"])
    if (path / "engine_manifest.json").exists():
        cfg = json.loads((path / "config.json").read_text())
        backend = spec.get("backend", "sdpa")
        numerics = numerical_mode(spec)
        if backend != "triton" and spec.get("graphs", False):
            raise ValueError("The SDPA compatibility backend requires eager execution")
        overrides["palu_engine"] = {**cfg["palu_engine"], "backend": backend, "numerics": numerics}
        if spec.get("decode_splits") is not None:
            overrides["palu_engine"]["decode_splits"] = spec["decode_splits"]
    return LLM(
        model=spec["model"],
        revision=spec.get("revision"),
        dtype=spec["dtype"],
        trust_remote_code=False,
        max_model_len=spec["max_model_len"],
        max_num_seqs=spec["max_num_seqs"],
        max_num_batched_tokens=spec.get("max_num_batched_tokens", 2048),
        gpu_memory_utilization=spec.get("gpu_memory_utilization", 0.85),
        kv_cache_memory_bytes=spec.get("kv_cache_memory_bytes"),
        block_size=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        enforce_eager=not spec.get("graphs", False),
        hf_overrides=overrides,
        tensor_parallel_size=1,
        disable_log_stats=True,
        seed=spec.get("seed", 1373),
        **(
            {"attention_config": {"backend": spec["attention_backend"]}}
            if spec.get("attention_backend")
            else {}
        ),
    )


def shutdown_engine(engine) -> None:
    engine.llm_engine.engine_core.shutdown()
    gc.collect()
    import torch

    torch.cuda.empty_cache()


def worker_memory(worker, reset=False):
    import torch

    if reset:
        torch.cuda.reset_peak_memory_stats()
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def worker_kernel_variants(worker) -> dict:
    """Observe loaded PALU Triton specializations in the pinned Triton runtime.

    Counts include disk-cache loads as well as new compilations: neither belongs
    in a warmed measurement. This is not a monitor for unrelated library kernels.
    """
    from palu_vllm import kernels
    from palu_vllm import score_decode

    counts = {
        name: sum(len(entry[0]) for entry in getattr(kernels, name).device_caches.values())
        for name in ("_write", "_attention", "_decode_gqa", "_reduce")
    }
    counts.update({
        f"score_decode.{name}": sum(
            len(entry[0]) for entry in getattr(score_decode, name).device_caches.values()
        )
        for name in ("_scores", "_values", "_values_compatible")
    })
    return counts


def warm_and_measure(engine, prompts, spec: dict) -> tuple[list, list]:
    """Warm the complete request/refill schedule; reject rounds loading new kernels."""
    rounds, audit = [], []
    stable = 0
    minimum = max(2, spec["warmup_rounds"])
    limit = spec.get("max_warmup_rounds", 10)
    if limit < minimum:
        raise ValueError("max_warmup_rounds must cover at least two stable warmup rounds")
    attempts = 0
    while len(rounds) < spec["rounds"]:
        before = engine.collective_rpc(worker_kernel_variants)
        measuring = stable >= minimum
        if not measuring and attempts >= limit:
            raise RuntimeError("Kernel specializations did not stabilize within warmup budget")
        if not measuring:
            attempts += 1
        if measuring and not rounds:
            engine.collective_rpc(worker_memory, kwargs={"reset": True})
        result = stream_requests(engine, prompts, spec["output_tokens"], spec["concurrency"])
        after = engine.collective_rpc(worker_kernel_variants)
        changed = before != after
        audit.append(
            {
                "phase": "measurement" if measuring else "warmup",
                "variants_before": before,
                "variants_after": after,
                "discarded": not measuring or changed,
                "wall_seconds": result["wall_seconds"],
            }
        )
        if changed:
            stable = 0
            for entry in audit:
                entry["discarded"] = True
            rounds.clear()  # Rewarm and measure a fresh, contiguous stable series.
        elif measuring:
            rounds.append(result)
        else:
            stable += 1
    return rounds, audit


def stream_requests(engine, prompts, output_tokens, concurrency) -> dict:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(
        temperature=0.0,
        max_tokens=output_tokens,
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
        detokenize=False,
    )
    pending, active, records = 0, {}, []
    began = time.perf_counter()
    while pending < len(prompts) or active:
        while pending < len(prompts) and len(active) < concurrency:
            request_id = str(pending)
            submitted = time.perf_counter()
            engine.llm_engine.add_request(
                request_id, {"prompt_token_ids": prompts[pending]}, params
            )
            active[request_id] = {
                "request_id": request_id,
                "submitted": submitted,
                "events": [],
                "tokens": 0,
            }
            pending += 1
        updates = engine.llm_engine.step()
        now = time.perf_counter()
        for update in updates:
            record = active[update.request_id]
            count = sum(len(o.token_ids) for o in update.outputs)
            if count:
                record["tokens"] += count
                record["events"].append(
                    {"elapsed_seconds": now - record["submitted"], "tokens": count}
                )
            if update.finished:
                if record["tokens"] != output_tokens:
                    raise RuntimeError(f"Expected {output_tokens} tokens, got {record['tokens']}")
                record["latency_seconds"] = now - record["submitted"]
                record["ttft_seconds"] = record["events"][0]["elapsed_seconds"]
                record["tpot_seconds"] = (
                    (record["events"][-1]["elapsed_seconds"] - record["ttft_seconds"])
                    / (output_tokens - record["events"][0]["tokens"])
                    if len(record["events"]) > 1
                    else None
                )
                record.pop("submitted")
                records.append(record)
                del active[update.request_id]
    elapsed = time.perf_counter() - began
    return {
        "requests": records,
        "wall_seconds": elapsed,
        "output_tokens_per_second": len(prompts) * output_tokens / elapsed,
    }


def summarize(rounds: list[dict]) -> dict:
    records = [request for round_ in rounds for request in round_["requests"]]
    summary = {}
    for field in ("ttft_seconds", "tpot_seconds", "latency_seconds"):
        values = [record[field] for record in records if record[field] is not None]
        summary[field + "_median"] = float(np.median(values)) if values else None
        summary[field + "_p95"] = float(np.percentile(values, 95)) if values else None
    # An event may contain >1 tokens when the IPC output queue coalesces updates.
    intervals = [
        event["elapsed_seconds"] - previous["elapsed_seconds"]
        for record in records
        for previous, event in zip(record["events"], record["events"][1:], strict=False)
        if event["tokens"] == 1 and previous["tokens"] == 1
    ]
    summary["itl_seconds_median"] = float(np.median(intervals)) if intervals else None
    summary["itl_seconds_p95"] = float(np.percentile(intervals, 95)) if intervals else None
    summary["single_token_intervals"] = len(intervals)
    summary["coalesced_events"] = sum(e["tokens"] > 1 for r in records for e in r["events"])
    rates = [
        1 / r["tpot_seconds"]
        for r in records
        if r["tpot_seconds"] is not None and r["tpot_seconds"] > 0
    ]
    summary["per_request_decode_tokens_per_second_median"] = (
        float(np.median(rates)) if rates else None
    )
    throughput = [r["output_tokens_per_second"] for r in rounds]
    summary["output_tokens_per_second_mean"] = float(np.mean(throughput))
    summary["output_tokens_per_second_std"] = (
        float(np.std(throughput, ddof=1)) if len(rounds) > 1 else 0.0
    )
    return summary


def measure_cell(spec: dict, output: Path) -> None:
    from transformers import AutoConfig
    from transformers import AutoTokenizer

    report = {"status": "running", "spec": spec}
    atomic_json(output, report)
    engine = None
    try:
        report["environment"] = software_hardware()
        native_config = AutoConfig.from_pretrained(spec["model"], revision=spec.get("revision"))
        if spec["max_model_len"] > native_config.max_position_embeddings:
            report.update(
                status="skipped",
                error="Requested prompt plus output exceeds the model's native context window",
            )
            atomic_json(output, report)
            return
        tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec.get("revision"))
        source = (
            json.loads(Path(spec["tokens_file"]).read_text())
            if spec.get("tokens_file")
            else tokenizer.encode(
                "Scientists evaluated several algorithms using the same experimental conditions. "
                * 8192,
                add_special_tokens=False,
            )
        )
        length = spec["prompt_length"]
        if len(source) < length:
            raise ValueError("Prompt token file is shorter than the requested context")
        rng = np.random.default_rng(spec["seed"])
        offsets = rng.integers(
            0, len(source) - length + 1, size=max(spec["requests"], spec["concurrency"])
        )
        prompts = [source[int(i) : int(i) + length] for i in offsets]
        report["prompt_hash"] = canonical_hash(prompts)
        engine = build_engine(spec)
        rounds, warmup_audit = warm_and_measure(engine, prompts, spec)
        report.update(
            status="succeeded",
            rounds=rounds,
            warmup_audit=warmup_audit,
            summary=summarize(rounds),
            worker_memory=engine.collective_rpc(worker_memory),
        )
        from palu_vllm.model import runtime_storage

        report["storage"] = engine.apply_model(runtime_storage)
        atomic_json(output, report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_json(output, report)
        raise
    finally:
        if engine is not None:
            shutdown_engine(engine)


def cells(config: dict, *, check_gates: bool = True) -> list[dict]:
    settings = config.get("benchmark", {})
    defaults = dict(
        dtype="float16",
        backend="sdpa",
        graphs=False,
        seed=1373,
        requests=30,
        rounds=3,
        warmup_rounds=2,
        output_tokens=256,
        gpu_memory_utilization=0.85,
        max_num_batched_tokens=2048,
    )
    defaults.update(settings)
    defaults.setdefault("numerics", numerical_mode(defaults))
    if defaults["output_tokens"] < 2 or defaults["requests"] < 1 or defaults["rounds"] < 1:
        raise ValueError("Invalid measurement counts")
    result = []
    for model in config["models"]:
        model = dict(model)
        model["model"] = (
            str(Path(model["model"]).resolve()) if Path(model["model"]).exists() else model["model"]
        )
        path = Path(model["model"])
        if (path / "engine_manifest.json").exists():
            manifest = verify_bundle(path)
            model.update(bundle_id=manifest["bundle_id"], dtype=manifest["storage_dtype"])
            if manifest["storage_dtype"] != defaults["dtype"]:
                raise ValueError("Baseline and compressed models must share one benchmark dtype")
            gate = Path(model.get("validation", ""))
            if check_gates:
                validation = json.loads(gate.read_text()) if gate.is_file() else {}
                current = software_hardware()
                execution = {**defaults, **model}
                if (
                    validation.get("status") != "passed"
                    or validation.get("gate_policy") != "cached-replay-v2"
                    or validation.get("bundle_id") != model["bundle_id"]
                    or validation.get("backend") != execution["backend"]
                    or validation.get("numerics") != execution["numerics"]
                    or decode_split_count(validation) != decode_split_count(execution)
                    or validation.get("graphs") != execution["graphs"]
                    or validation.get("max_num_batched_tokens")
                    != execution["max_num_batched_tokens"]
                    or validation.get("environment", {}).get("versions", {}).get("vllm")
                    != VLLM_VERSION
                    or validation.get("environment", {}).get("code_sha256")
                    != current["code_sha256"]
                    or validation.get("environment", {}).get("capability") != current["capability"]
                ):
                    reason = f"Missing or incompatible correctness gate for {model['label']}"
                    if settings.get("experimental_allow_uncertified", False):
                        model["correctness_certified"] = False
                        model["correctness_warning"] = reason
                        model["performance_scope"] = (
                            "experimental_not_for_quality_or_speedup_claims"
                        )
                    else:
                        model["skip_reason"] = reason
                else:
                    model["correctness_certified"] = True
        elif model.get("method", "baseline") != "baseline":
            raise FileNotFoundError(f"Missing exported engine bundle: {model['model']}")
        elif not path.exists() and not model.get("revision"):
            raise ValueError("HF baselines require a pinned revision")
        for length, concurrency in itertools.product(
            settings.get("prompt_lengths", [1024, 4096, 16384, 32768]),
            settings.get("concurrencies", [1, 4, 16, 32]),
        ):
            if length < 1 or concurrency < 1:
                raise ValueError("Prompt lengths and concurrency must be positive")
            capacity = settings.get("max_model_len", length + defaults["output_tokens"])
            if capacity < length + defaults["output_tokens"]:
                raise ValueError("Fixed model capacity must cover prompt plus generated tokens")
            spec = {
                **defaults,
                **model,
                "prompt_length": length,
                "concurrency": concurrency,
                "max_num_seqs": concurrency,
                "max_model_len": capacity,
            }
            spec.pop("prompt_lengths", None)
            spec.pop("concurrencies", None)
            spec.pop("output", None)
            result.append(spec)
    return result


def run_campaign(config_path: Path, dry_run=False, retry_failed=False) -> dict:
    config = tomllib.loads(config_path.read_text())
    specs = cells(config, check_gates=not dry_run)
    root = Path(config["benchmark"].get("output", "artifacts/inference/benchmarks"))
    if dry_run:
        return {"cells": len(specs), "output": str(root), "specifications": specs}
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for spec in specs:
        # Include the engine version, code revision and visible GPU in resume identity.
        # Changed code/hardware must never silently reuse old timing samples.
        identity = {"spec": spec, "environment": software_hardware()}
        cell_id = canonical_hash(identity)[:20]
        directory = root / "cells" / cell_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "result.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        if spec.get("skip_reason"):
            atomic_json(path, {"status": "skipped", "spec": spec, "error": spec["skip_reason"]})
            previous = {"status": "skipped"}
        if previous.get("status") not in {"succeeded", "skipped"} and (
            previous.get("status") != "failed" or retry_failed
        ):
            atomic_json(directory / "spec.json", spec)
            with (directory / "attempt.log").open("a") as log:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "palu_vllm.cli",
                        "_cell",
                        "--spec",
                        str((directory / "spec.json").resolve()),
                        "--output",
                        str(path.resolve()),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if not path.exists() or process.returncode:
                previous = json.loads(path.read_text()) if path.exists() else {}
                if previous.get("status") != "failed":
                    atomic_json(
                        path,
                        {
                            "status": "failed",
                            "spec": spec,
                            "error": f"Worker exited with code {process.returncode}",
                        },
                    )
        record = json.loads(path.read_text())
        records.append(record)
        summary = {
            "succeeded": sum(r["status"] == "succeeded" for r in records),
            "failed": sum(r["status"] == "failed" for r in records),
            "skipped": sum(r["status"] == "skipped" for r in records),
            "remaining": len(specs) - len(records),
            "total": len(specs),
        }
        summary["status"] = (
            "running"
            if summary["remaining"]
            else "complete_with_gaps"
            if summary["failed"] or summary["skipped"]
            else "complete"
        )
        atomic_json(root / "status.json", summary)
        print(json.dumps(summary), flush=True)
    rows = [
        {
            "label": r["spec"]["label"],
            "method": r["spec"].get("method", "baseline"),
            "prompt_length": r["spec"]["prompt_length"],
            "concurrency": r["spec"]["concurrency"],
            "status": r["status"],
            "error": r.get("error", ""),
            "correctness_certified": r["spec"].get("correctness_certified", False),
            "correctness_warning": r["spec"].get("correctness_warning", ""),
            **r.get("summary", {}),
        }
        for r in records
    ]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return summary
