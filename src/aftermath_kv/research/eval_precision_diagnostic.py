"""Compare native-model likelihood evaluation in FP16 and BF16 with finite checks.

This is a diagnostic, not a replacement for the experiment evaluator. It uses
lm-eval's installed task definitions and writes no model weights.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import torch
from lm_eval import evaluator
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from aftermath_kv.evaluation.numerics import FiniteCheckingHFLM, NonFiniteLogitsError

TASKS = ("piqa", "arc_easy", "arc_challenge", "openbookqa")
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    if args.samples < 1 or args.max_length < 1:
        raise ValueError("samples and max_length must be positive")
    protocol = {
        "model": args.model,
        "revision": args.revision,
        "samples": args.samples,
        "max_length": args.max_length,
        "num_fewshot": 0,
        "seed": args.seed,
        "chat_template": False,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "lm-eval", "datasets", "accelerate")},
        "cuda_runtime": torch.version.cuda,
    }
    if args.dry_run:
        print(json.dumps({"protocol": protocol, "tasks": args.tasks, "precisions": args.precisions}, indent=2))
        return
    tasks = TaskManager()
    definitions = get_task_dict(args.tasks, task_manager=tasks)
    for name, definition in definitions.items():
        if definition.get_config("output_type") != "multiple_choice":
            raise ValueError(f"{name} is not a multiple-choice task")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if device.type == "cuda":
        protocol["gpu"] = torch.cuda.get_device_name(device)
    protocol["host"] = platform.node()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir,
    )
    records = []
    for precision in args.precisions:
        torch.manual_seed(args.seed)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, cache_dir=args.cache_dir,
            dtype=DTYPES[precision], device_map=str(device), attn_implementation="sdpa",
        ).eval()
        model.config.use_cache = True
        lm = FiniteCheckingHFLM(
            pretrained=model, tokenizer=tokenizer, device=str(device),
            batch_size=1, max_length=args.max_length,
        )
        for task in args.tasks:
            path = args.output_dir / f"{task}_{precision}.json"
            if path.is_file() and not args.force:
                old = json.loads(path.read_text())
                if old.get("protocol") == protocol and old.get("status") in {"succeeded", "nonfinite"}:
                    records.append(old)
                    print(f"SKIP {task} {precision}: validated diagnostic result", flush=True)
                    continue
            lm.reset_checks()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.monotonic()
            record = {"protocol": protocol, "task": task, "precision": precision}
            print(f"RUN {task} {precision} ({args.samples} examples)", flush=True)
            try:
                result = evaluator.simple_evaluate(
                    model=lm, tasks=[task], task_manager=tasks,
                    limit=args.samples, num_fewshot=0, batch_size=1,
                    random_seed=args.seed, numpy_random_seed=args.seed,
                    torch_random_seed=args.seed, fewshot_random_seed=args.seed,
                    apply_chat_template=False, log_samples=False,
                )
                record.update(status="succeeded", metrics=result["results"][task])
            except NonFiniteLogitsError as error:
                record.update(status="nonfinite", error=str(error), metrics=None)
            except Exception as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}", metrics=None)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            record.update(
                checked_forward_calls=lm.checked_forward_calls,
                first_invalid_output=lm.first_invalid_output,
                first_invalid_likelihood=lm.first_invalid_likelihood,
                elapsed_seconds=time.monotonic() - started,
                peak_gpu_memory_gib=(torch.cuda.max_memory_allocated(device) / 1024**3
                                     if device.type == "cuda" else None),
            )
            _save(path, record)
            records.append(record)
            print(f"DONE {task} {precision}: {record['status']}", flush=True)
        del lm, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    with (args.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "task", "precision", "status", "accuracy", "normalized_accuracy",
            "checked_forward_calls", "elapsed_seconds", "peak_gpu_memory_gib",
        ))
        writer.writeheader()
        for record in records:
            metrics = record.get("metrics") or {}
            writer.writerow({
                key: value for key, value in {
                    **record, "accuracy": metrics.get("acc,none"),
                    "normalized_accuracy": metrics.get("acc_norm,none"),
                }.items() if key in writer.fieldnames
            })
    _save(args.output_dir / "summary.json", {"protocol": protocol, "results": records})
    print(f"Results: {args.output_dir / 'summary.csv'}", flush=True)
    if any(record["status"] == "failed" for record in records):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--precisions", choices=tuple(DTYPES), nargs="+", default=list(DTYPES))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
