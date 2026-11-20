"""Independent, file-resumable paper studies for cache-axis composition.

Entry point deliberately separate from the older autonomous selector. Each task
is a fresh subprocess, so CUDA allocator state and an OOM cannot poison siblings.
"""

from __future__ import annotations

import argparse
import base64
import csv
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from aftermath_kv.paths import config_path, module_file, source_key, work_root

REPO = work_root()
DEFAULT_CONFIG = config_path("campaigns/qwen3_8b_cache_composition.toml")


def atomic_json(path: Path, payload: Any) -> None:
    if path.name == "status.json":
        payload = {**payload, "updated_at": datetime.now(UTC).isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def execute_logged(command: list[str], log) -> None:
    """Stop the whole subprocess group on interruption, avoiding orphan GPU jobs."""
    process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    try:
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise


def source_fingerprint(settings: dict[str, Any]) -> dict[str, Any]:
    paths = [Path(__file__), module_file("aftermath_kv.cache.eviction"),
             module_file("aftermath_kv.cache.quantization"), module_file("aftermath_kv.training.cache_tail"),
             module_file("aftermath_kv.models.modeling_qwen3_palu"), module_file("aftermath_kv.decomposition.palu"),
             module_file("aftermath_kv.training.palu"), module_file("aftermath_kv.commands.palu_pipeline"),
             module_file("aftermath_kv.commands.recalkv_pipeline"), module_file("aftermath_kv.decomposition.recalkv"),
             module_file("aftermath_kv.evaluation.longbench"), module_file("aftermath_kv.runtime.loading"),
             module_file("aftermath_kv.models.attention"), module_file("aftermath_kv.models.attention_layout"),
             module_file("aftermath_kv.models.modeling_llama_palu"), module_file("aftermath_kv.models.modeling_qwen3_low_rank"),
             module_file("aftermath_kv.training.losses"), module_file("aftermath_kv.data.calibration"), module_file("aftermath_kv.data.evaluation"),
             module_file("aftermath_kv.methods.palu"), module_file("aftermath_kv.methods.recalkv")]
    hashes = {source_key(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    software = {}
    for package in ("torch", "transformers", "datasets", "lm-eval"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None
    return {"settings": settings, "sources": hashes, "software": software}


def checkpoint_signature(path: Path) -> dict[str, Any]:
    """Content hashes prevent mixing results after a checkpoint is replaced."""
    files = sorted([*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin"),
                    path / "artifact.json"])
    hashes = {}
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        hashes[file.name] = digest.hexdigest()
    return {"path": str(path.resolve()), "sha256": hashes}


def toml_text(payload: dict[str, Any]) -> str:
    lines = []

    def table(data, prefix):
        if prefix:
            lines.append(f"[{prefix}]")
        for key, value in data.items():
            if value is not None and not isinstance(value, dict):
                lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
        for key, value in data.items():
            if isinstance(value, dict):
                table(value, f"{prefix}.{key}" if prefix else key)

    table(payload, "")
    return "\n".join(lines)


def experiment_payload(settings: dict[str, Any], method: str, ratio: float, root: Path) -> dict[str, Any]:
    adapter = "palu" if method == "palu_plus_plus" else "recalkv"
    options = {"search": "fisher_uniform", "head_group_size": 4, "rank_block_size": 32,
               "target_kv_ratios": [ratio]}
    if adapter == "palu":
        options.update(decoder_finetune=True, finetune_steps=settings["refinement_steps"],
                       finetune_learning_rate=settings["refinement_learning_rate"],
                       finetune_batch_size=1, finetune_loss="layer_normalized", gradient_clip=1.0)
    return {
        "experiment": {"name": method, "seed": settings["seed"], "output_root": str(root / "experiments")},
        "model": {"id": settings["model"], "revision": settings["revision"], "family": "qwen3",
                  "cache_dir": str(Path(settings["cache_dir"]).expanduser()), "dtype": settings["dtype"]},
        "calibration": {"dataset": "wikitext2", "num_samples": settings["calibration_samples"],
                        "sequence_length": settings["calibration_length"]},
        "update": {"dataset": "wikitext2", "num_samples": settings["update_samples"],
                   "sequence_length": settings["update_length"], "seed_offset": 10000},
        "runtime": {"device": "0"},
        "pipeline": {"methods": [adapter], "stages": ["fit", "select", "build"]},
        "evaluation": {"tasks": ["wikitext2", "c4"], "max_length": 2048, "batch_size": 1},
        "method": {adapter: options},
    }


def planned_jobs(settings: dict[str, Any], method: str, study: str) -> list[dict[str, Any]]:
    """Pure experiment matrix used by dry runs and coverage tests."""
    jobs = []
    if study in {"all", "quantization"}:
        for ratio in settings["ratios"]:
            for bits in settings["bits"]:
                for dataset in ("wikitext2", "c4"):
                    jobs.append({"kind": "ppl", "ratio": ratio, "bits": bits, "dataset": dataset})
    if study in {"all", "eviction"}:
        for task in settings["tasks"]:
            jobs.append({"kind": "longbench", "ratio": 0.7, "mode": "none", "task": task})
            for budget in settings["budgets"]:
                for mode in ("evict", "tiered"):
                    jobs.append({"kind": "longbench", "ratio": 0.7, "mode": mode,
                                 "budget": budget, "task": task})
                jobs.append({"kind": "longbench", "ratio": 0.7, "mode": "evict",
                             "matched_tokens": True, "budget": budget, "task": task})
        if method == "palu_plus_plus":
            for task in settings["tasks"]:
                jobs.append({"kind": "longbench", "native": True, "mode": "none", "task": task})
                for budget in settings["budgets"]:
                    jobs.append({"kind": "longbench", "native": True, "mode": "evict",
                                 "budget": budget, "task": task})
    if method == "palu_plus_plus" and study in {"all", "quantization"}:
        jobs.extend({"kind": "ppl", "native": True, "bits": 16, "dataset": dataset}
                    for dataset in ("wikitext2", "c4"))
    return jobs


def job_name(spec: dict[str, Any]) -> str:
    return "-".join(f"{key}_{value}" for key, value in sorted(spec.items()))


def load_model(settings: dict[str, Any], path: str | Path, *, native: bool = False,
               cpu: bool = False) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from aftermath_kv.runtime.loading import load_palu_model

    dtype = getattr(torch, settings["dtype"])
    kwargs = {"cache_dir": str(Path(settings["cache_dir"]).expanduser()), "dtype": dtype,
              "attn_implementation": "sdpa"}
    if native:
        path = settings["model"]
        kwargs["revision"] = settings["revision"]
    config = AutoConfig.from_pretrained(path, **{k: v for k, v in kwargs.items() if k != "dtype"})
    if config.model_type != "qwen3":
        raise ValueError("Expected Qwen3")
    if native:
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    else:
        config_path = Path(path) / "recalkv_config.json"
        if not config_path.exists():
            config_path = Path(path) / "palu_config.json"
        payload = json.loads(config_path.read_text())
        model = load_palu_model(str(path), config=config, palu_config=payload, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(path, cache_dir=kwargs["cache_dir"],
                                             revision=settings["revision"] if native else None)
    model.eval().to("cpu" if cpu else "cuda:0")
    return model, tokenizer


def measure_ppl(model: Any, tokenizer: Any, dataset: str, *, limit: int | None = None) -> dict[str, Any]:
    import math

    import torch
    from torch.nn import functional as F

    from aftermath_kv.data.evaluation import get_eval_loaders

    loader = get_eval_loaders(dataset, tokenizer, seqlen=2048)
    if not isinstance(loader, list):
        ids = loader.input_ids
        loader = [(ids[:, start : start + 2048], ids[:, start : start + 2048])
                  for start in range(0, ids.shape[1] - 2048 + 1, 2048)]
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for sample, target in loader[:limit]:
            hidden = model.model(sample.to("cuda:0"), use_cache=False)[0]
            # Chunk the vocabulary projection; never retain full sequence logits.
            for start in range(0, sample.shape[1] - 1, 64):
                end = min(start + 64, sample.shape[1] - 1)
                logits = model.lm_head(hidden[:, start:end]).float()
                labels = target[:, start + 1 : end + 1].to(logits.device)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                       reduction="sum", ignore_index=-100)
                total_loss += float(loss)
                total_tokens += int((labels != -100).sum())
    if not total_tokens or not math.isfinite(total_loss):
        raise RuntimeError("No finite PPL result")
    return {"nll": total_loss / total_tokens, "perplexity": math.exp(total_loss / total_tokens),
            "scored_tokens": total_tokens}


def evaluate_task(model: Any, tokenizer: Any, task_name: str, settings: dict[str, Any],
                  output: Path, *, smoke: bool = False) -> dict[str, Any]:
    """Per-example transactional resume, official scoring, and actual cache audit."""
    import numpy as np
    import torch
    from lm_eval.tasks import TaskManager

    from aftermath_kv.evaluation.longbench import (
        _generate,
        apply_model_chat_template,
        middle_truncate_prompt,
    )

    task = TaskManager().load([task_name])["tasks"][task_name]
    docs = list(task.eval_docs)
    if smoke:
        docs = docs[:settings.get("smoke_samples", 10)]
    sample_root = output / "samples"
    sample_root.mkdir(parents=True, exist_ok=True)
    signature = {"documents_sha256": hashlib.sha256(
        json.dumps(docs, sort_keys=True, default=str).encode()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "max_length": settings["max_length"], "smoke": smoke}
    manifest = output / "dataset_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError("Evaluation examples/prompt formatting changed during resume")
    atomic_json(manifest, signature)
    records = []
    for index, doc in enumerate(docs):
        path = sample_root / f"{index:05d}.json"
        if path.exists():
            records.append(json.loads(path.read_text()))
            continue
        raw = task.doc_to_text(doc)
        prompt = middle_truncate_prompt(tokenizer, raw, settings["max_length"])
        prompt = apply_model_chat_template(tokenizer, prompt, model_family="qwen", task_name=task_name)
        tokens = len(tokenizer(prompt).input_ids)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        prediction = _generate(model, tokenizer, prompt, task_name=task_name,
                               max_new_tokens=int(task.config.generation_kwargs.get("max_gen_toks", 128)),
                               input_device=torch.device("cuda:0"))
        torch.cuda.synchronize()
        cache = model.composition_last_cache
        audit = {}
        for layer, values in cache.audit.items():
            values = dict(values)
            positions = values.pop("selected_positions")
            mask = np.zeros(values["prompt_tokens"], dtype=np.uint8)
            mask[positions] = 1
            values["selected_mask_base64"] = base64.b64encode(np.packbits(mask).tobytes()).decode()
            audit[layer] = values
        record = {"index": index, "prediction": prediction, "answers": doc.get("answers"),
                  "prompt_tokens": tokens, "metrics": task.process_results(doc, [prediction]),
                  "elapsed_seconds": time.monotonic() - start, "cache_bytes_after_decode": cache.nbytes,
                  "native_prompt_cache_bytes": (tokens * model.config.num_hidden_layers * 2
                                                * model.config.num_key_value_heads * model.config.head_dim * 2),
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "cache_audit": audit}
        # numpy scalar metrics are normalized before JSON serialization.
        record["metrics"] = {key: float(value) if isinstance(value, np.number) else value
                             for key, value in record["metrics"].items()}
        atomic_json(path, record)
        records.append(record)
        del model.composition_last_cache
        del cache
        print(f"{task_name} {index + 1}/{len(docs)}", flush=True)
    metrics = {key: float(aggregate([row["metrics"][key] for row in records]))
               for key, aggregate in task.aggregation().items() if key in records[0]["metrics"]}
    return {"metrics": metrics, "samples": len(records), "sample_directory": str(sample_root)}


def numerical_gate(model: Any, tokenizer: Any) -> dict[str, float]:
    import torch

    from aftermath_kv.cache.eviction import CompositionPolicy, install_composition

    tokens = tokenizer("A small cache must preserve absolute token positions during generation.",
                       return_tensors="pt").input_ids.to("cuda:0")
    with torch.no_grad():
        expected = model(tokens, use_cache=False).logits.float()
        restore = install_composition(model, CompositionPolicy())
        try:
            actual = model(tokens, use_cache=False).logits.float()
            first = model(tokens[:, :-1], use_cache=True)
            last = model(tokens[:, -1:], past_key_values=first.past_key_values, use_cache=True).logits.float()
            for prediction, reference in ((actual, expected), (last, expected[:, -1:])):
                torch.testing.assert_close(prediction, reference, rtol=0.01, atol=0.03)
        finally:
            restore()
    return {"adapter_relative_l2": float((actual - expected).norm() / expected.norm().clamp_min(1e-8)),
            "cached_relative_l2": float((last - expected[:, -1:]).norm() / expected[:, -1:].norm().clamp_min(1e-8))}


def worker(args: argparse.Namespace, settings: dict[str, Any]) -> dict[str, Any]:
    import torch

    from aftermath_kv.cache.eviction import CompositionPolicy, install_composition
    from aftermath_kv.training.cache_tail import load_tail, train_tail

    spec = json.loads(args.spec)
    if args.smoke_test and "smoke_samples" in spec:
        settings = {**settings, "smoke_samples": int(spec["smoke_samples"])}
    torch.manual_seed(settings["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for real-data workers")
    if spec["kind"] == "tail":
        from aftermath_kv.data.calibration import get_loaders

        model, _ = load_model(settings, args.model_path, cpu=True)
        loaders = []
        for samples, length, seed in (
            (settings["calibration_samples"], settings["calibration_length"], settings["seed"]),
            (settings["update_samples"], settings["update_length"], settings["seed"] + 10000),
        ):
            loader, _ = get_loaders("wikitext2", nsamples=samples, seed=seed, seqlen=length,
                                    model=settings["model"], revision=settings["revision"],
                                    cache_dir=str(Path(settings["cache_dir"]).expanduser()))
            loaders.append(loader)
        result = train_tail(model, *loaders, Path(args.tail_path), device=torch.device("cuda:0"),
                            calibration_samples=settings["calibration_samples"],
                            update_samples=settings["update_samples"], steps=settings["refinement_steps"],
                            learning_rate=settings["refinement_learning_rate"], seed=settings["seed"])
        return {"layers": result}
    model, tokenizer = load_model(settings, args.model_path, native=spec.get("native", False))
    if spec["kind"] == "gate":
        return numerical_gate(model, tokenizer)
    if spec.get("mode") == "tiered":
        load_tail(model, Path(args.tail_path))
    tail_parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for layer in model.model.layers for name in ("tail_k", "tail_v")
        for parameter in (getattr(layer.self_attn, name).parameters() if hasattr(layer.self_attn, name) else [])
    )
    policy = CompositionPolicy(bits=spec.get("bits", 16), seed=settings["seed"],
                               mode=spec.get("mode", "none"), budget=spec.get("budget", 1.0),
                               window=settings["window"], kernel=settings["kernel"],
                               matched_tokens=spec.get("matched_tokens", False),
                               token_fraction=spec.get("token_fraction"))
    install_composition(model, policy)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if spec["kind"] == "ppl":
        result = measure_ppl(model, tokenizer, spec["dataset"], limit=2 if args.smoke_test else None)
        with torch.no_grad():
            probe = tokenizer("Measuring packed persistent cache storage with a short prompt.",
                              return_tensors="pt").input_ids.to("cuda:0")
            cached = model(probe, use_cache=True).past_key_values
        result["probe_cache_bytes"] = cached.nbytes
        result["probe_tokens"] = probe.shape[-1]
        result.update(cached.storage_breakdown())
        native_bytes = (probe.shape[-1] * model.config.num_hidden_layers
                        * 2 * model.config.num_key_value_heads * model.config.head_dim * 2)
        result["effective_cache_ratio"] = cached.nbytes / native_bytes
        result["storage"] = "packed" if policy.bits < 16 else "unquantized"
    else:
        result = evaluate_task(model, tokenizer, spec["task"], settings, Path(args.result).parent,
                               smoke=args.smoke_test)
    if not spec.get("native"):
        metadata = json.loads((Path(args.model_path) / "artifact.json").read_text())
        result["achieved_rank_ratio"] = (metadata.get("method_config") or {}).get("actual_ratio")
    return {**result, "policy": asdict(policy), "tail_parameter_bytes": tail_parameter_bytes,
            "gpu": torch.cuda.get_device_name(0), "torch_cuda": torch.version.cuda,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            "elapsed_seconds": time.monotonic() - started}


def _write_reports(root):
    rows = []
    for path in sorted((root / "tasks").glob("*/result.json")):
        result = json.loads(path.read_text())
        rows.append({**result.get("spec", {}), **{key: value for key, value in result.items()
                                                   if not isinstance(value, dict | list)},
                     **{f"metric_{key}": value for key, value in result.get("metrics", {}).items()}})
    fields = sorted({key for row in rows for key in row})
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    if fields:
        with (reports / "results.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def run(args: argparse.Namespace, settings: dict[str, Any]) -> None:
    root = Path(settings["output_root"]) / settings["name"] / args.method
    if args.smoke_test:
        root = root.parent / f"{args.method}-smoke"
        settings = {**settings, "calibration_samples": 4, "update_samples": 4,
                    "refinement_steps": 2, "max_length": 4096}
    jobs = planned_jobs(settings, args.method, args.study)
    if args.dry_run:
        print(json.dumps({"root": str(root), "method": args.method, "settings": settings,
                          "jobs": jobs, "evaluation_jobs": len(jobs),
                          "note": "Additional per-checkpoint numerical gates and tail-fitting prerequisites"}, indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This method worker is already running") from error
        provenance = source_fingerprint(settings)
        snapshot = root / "provenance.json"
        if snapshot.exists() and json.loads(snapshot.read_text()) != provenance:
            raise RuntimeError("Study settings/source changed; use a new study name/output root")
        atomic_json(snapshot, provenance)
        packages = {}
        for package in ("torch", "transformers", "datasets", "lm-eval"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        atomic_json(root / "environment.json", {"packages": packages, "python": sys.version,
                                               "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
        failures = []
        statuses = {}

        def task(spec, command=None, model_path=None, force=False):
            name = job_name(spec)
            directory = root / "tasks" / name
            result_path = directory / "result.json"
            if result_path.exists() and not force:
                statuses[name] = "succeeded"
                return True
            directory.mkdir(parents=True, exist_ok=True)
            if command is None:
                command = [sys.executable, "-u", "-m", "aftermath_kv.campaign.cache_composition",
                           "--worker", "--config", str(args.config), "--method", args.method,
                           "--spec", json.dumps(spec), "--result", str(result_path),
                           "--model-path", str(model_path or settings["model"]),
                           "--tail-path", str(root / "tail")]
                if args.smoke_test:
                    command.append("--smoke-test")
            attempt = len(list(directory.glob("attempt_*.log"))) + 1
            statuses[name] = "running"
            atomic_json(root / "status.json", {"status": "running", "tasks": statuses, "failures": failures})
            start = time.monotonic()
            with (directory / f"attempt_{attempt}.log").open("w") as log:
                log.write("$ " + " ".join(command) + "\n")
                log.flush()
                try:
                    execute_logged(command, log)
                    if not result_path.exists():
                        if spec["kind"] not in {"fit", "select", "build"}:
                            raise RuntimeError("Worker exited without result")
                        atomic_json(result_path, {"spec": spec, "elapsed_seconds": time.monotonic() - start})
                    statuses[name] = "succeeded"
                    return True
                except (subprocess.CalledProcessError, RuntimeError) as error:
                    statuses[name] = "failed"
                    failures.append({"task": name, "error": str(error), "log": str(log.name)})
                    return False
                except KeyboardInterrupt:
                    statuses[name] = "interrupted"
                    raise
                finally:
                    state = "interrupted" if "interrupted" in statuses.values() else "running"
                    atomic_json(root / "status.json", {"status": state, "tasks": statuses, "failures": failures})
                    _write_reports(root)

        adapter = "palu" if args.method == "palu_plus_plus" else "recalkv"
        for ratio in settings["ratios"]:
            relevant = [spec for spec in jobs if spec.get("ratio") == ratio]
            if not relevant:
                continue
            if all((root / "tasks" / job_name(spec) / "result.json").exists() for spec in relevant):
                for spec in relevant:
                    statuses[job_name(spec)] = "succeeded"
                continue
            model_path = root / "experiments" / args.method / adapter / "models" / f"target_kv_ratio_{ratio}"
            if args.checkpoint_root:
                model_path = Path(args.checkpoint_root) / f"target_kv_ratio_{ratio}"
                validate_checkpoint(model_path, settings, adapter)
            else:
                generated = root / "generated_configs" / f"ratio_{ratio}.toml"
                generated.parent.mkdir(exist_ok=True)
                generated.write_text(toml_text(experiment_payload(settings, args.method, ratio, root)))
                failed = False
                for stage in ("fit", "select", "build"):
                    spec = {"kind": stage, **({} if stage == "fit" else {"ratio": ratio})}
                    command = [sys.executable, "-u", "-m", "aftermath_kv.cli", stage,
                               "--config", str(generated), "--method", adapter]
                    if not task(spec, command=command, force=stage == "build" and not model_path.exists()):
                        failed = True
                        break
                if failed:
                    continue
                validate_checkpoint(model_path, settings, adapter)
            signature_path = root / "checkpoint_sources" / f"ratio_{ratio}.json"
            signature = checkpoint_signature(model_path)
            if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
                raise RuntimeError("Checkpoint content changed; cannot mix old and new results")
            atomic_json(signature_path, signature)
            if not task({"kind": "gate", "ratio": ratio}, model_path=model_path):
                continue
            # Smoke-test each generation configuration before its full run;
            # per-example failures remain isolated at task granularity.
            for spec in relevant:
                if spec.get("mode") == "tiered":
                    if not task({"kind": "tail", "ratio": ratio}, model_path=model_path):
                        continue
                task(spec, model_path=model_path)
            all_relevant = [spec for spec in planned_jobs(settings, args.method, "all")
                            if spec.get("ratio") == ratio]
            if not args.checkpoint_root and not args.retain_models and all(
                (root / "tasks" / job_name(spec) / "result.json").exists() for spec in all_relevant
            ):
                # Exact generated checkpoint only; never remove supplied aftermath_kv.models.
                expected = root / "experiments" / args.method / adapter / "models"
                if model_path.parent != expected or model_path.is_symlink():
                    raise RuntimeError("Unsafe checkpoint cleanup target")
                shutil.rmtree(model_path)
        native_jobs = [spec for spec in jobs if spec.get("native")]
        if native_jobs and task({"kind": "gate", "native": True}):
            for spec in native_jobs:
                task(spec)
        status = "complete" if not failures else "complete_with_failures"
        atomic_json(root / "status.json", {"status": status, "tasks": statuses, "failures": failures})
        _write_reports(root)
        from aftermath_kv.reporting.plot_cache_composition import report

        with (root.parent / "report.lock").open("w") as report_lock:
            fcntl.flock(report_lock, fcntl.LOCK_EX)
            report(root.parent)
        if failures:
            raise SystemExit(1)


def validate_checkpoint(path: Path, settings: dict[str, Any], adapter: str) -> None:
    artifact = path / "artifact.json"
    if not artifact.exists():
        raise ValueError(f"Checkpoint has no provenance: {path}")
    payload = json.loads(artifact.read_text())
    if payload["model"]["id"] != settings["model"] or payload["model"].get("revision") != settings["revision"]:
        raise ValueError("Checkpoint model/revision does not match study")
    if payload.get("method") != adapter:
        # Artifact versions encode method metadata differently.
        method = payload.get("method")
        if not isinstance(method, dict) or method.get("id") != adapter:
            raise ValueError("Checkpoint method does not match study")
    manifest_path = path.parent.parent / "run_manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"Checkpoint has no training manifest: {manifest_path}")
    recorded = json.loads(manifest_path.read_text())["config"]
    expected = experiment_payload(settings, "palu_plus_plus" if adapter == "palu" else "recalkv", 0.7, Path("unused"))
    for section in ("calibration", "update"):
        if recorded.get(section) != expected[section]:
            raise ValueError(f"Checkpoint {section} data does not match study")
    if recorded["experiment"]["seed"] != settings["seed"]:
        raise ValueError("Checkpoint training seed does not match study")
    options = recorded["method"][adapter]
    for key, value in expected["method"][adapter].items():
        if key != "target_kv_ratios" and options.get(key, value) != value:
            raise ValueError(f"Checkpoint recipe mismatch: {key}")
    if adapter == "palu" and not options.get("decoder_finetune", False):
        raise ValueError("AfterMath requires decoder-refined weights, not ordinary PALU")
    requested = (payload.get("method_config") or {}).get("requested_ratio")
    if requested is None or abs(float(requested) - float(path.name.removeprefix("target_kv_ratio_"))) > 1e-8:
        raise ValueError("Checkpoint rank target does not match its directory name")
    weights = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError(f"Checkpoint has no model weights: {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from aftermath_kv.branding import legacy_method_id

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--method", type=legacy_method_id, choices=("palu_plus_plus", "recalkv"),
                        required=True, help="Use 'aftermath' (legacy: 'palu_plus_plus') or 'recalkv'")
    parser.add_argument("--study", choices=("all", "quantization", "eviction"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--checkpoint-root", type=Path,
                        help="Compatible models parent containing target_kv_ratio_* directories")
    parser.add_argument("--retain-models", action="store_true", help="Keep generated model checkpoints")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--spec", help=argparse.SUPPRESS)
    parser.add_argument("--model-path", help=argparse.SUPPRESS)
    parser.add_argument("--tail-path", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = tomllib.loads(args.config.read_text())["study"]
    if args.worker:
        if args.smoke_test:
            settings = {**settings, "calibration_samples": 4, "update_samples": 4,
                        "refinement_steps": 2, "max_length": 4096}
        try:
            result = worker(args, settings)
            atomic_json(Path(args.result), {"spec": json.loads(args.spec), **result})
        except Exception:
            traceback.print_exc()
            raise SystemExit(1) from None
    else:
        def interrupt(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            run(args, settings)
        except (KeyboardInterrupt, Exception) as error:
            root = Path(settings["output_root"]) / settings["name"] / (
                args.method + ("-smoke" if args.smoke_test else "")
            )
            if root.exists() and not args.dry_run:
                with (root / "worker.lock").open("w") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass  # Never overwrite a different active worker's status.
                    else:
                        status_path = root / "status.json"
                        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
                        atomic_json(status_path, {**previous, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                                  "error": f"{type(error).__name__}: {error}"})
            raise


if __name__ == "__main__":
    main()
