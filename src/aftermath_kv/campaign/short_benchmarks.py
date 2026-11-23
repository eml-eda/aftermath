"""Retained-checkpoint, single-seed short-context comparison.

The runner uses one SQLite database per GPU partition.  Checkpoint and result
markers are deliberately separate from SQLite so an interrupted write cannot
make a partial model or evaluation look complete.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aftermath_kv import methods as _registered_methods  # noqa: F401
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign_controls import MATH_PAUSE_FILENAME, pause_math
from aftermath_kv.config import ExperimentConfig, RuntimeConfig
from aftermath_kv.paths import config_path, work_root
from aftermath_kv.pipeline import create_context

RATIOS = (0.9, 0.8, 0.7, 0.6, 0.5)
SHORT_TASKS = ("hellaswag", "mmlu", "wikitext2", "c4", "piqa")
MATH_TASKS = ("aime25", "hendrycks_math500")
SEED = 1
MODEL_CONFIGS = {
    "phi4_14b": "models/phi4-14b-recalkv-budget.toml",
    "llama3_8b": "models/llama3-8b-recalkv-budget.toml",
    "qwen3_8b": "models/qwen3-8b-recalkv-budget.toml",
    "qwen3_14b": "models/qwen3-14b-recalkv-budget.toml",
    "qwen3_32b": "models/qwen3-32b-recalkv-budget.toml",
}
REFINEMENT = {
    "phi4_14b": (64, 1e-5, 4),
    "llama3_8b": (64, 1e-5, 4),
    "qwen3_8b": (50, 3e-4, 1),
    "qwen3_14b": (50, 3e-4, 1),
    "qwen3_32b": (50, 3e-4, 1),
}
PARTITIONS = {
    "local": {"qwen3_8b": ("baseline", "eigen", "palu", "palu_plus_plus")},
    "rene1": {
        "llama3_8b": ("baseline", "eigen", "palu", "palu_plus_plus", "recalkv"),
        "qwen3_14b": ("baseline", "eigen", "palu", "palu_plus_plus", "recalkv"),
        "qwen3_8b": ("recalkv",),
    },
    "rene0": {
        "qwen3_32b": ("baseline", "eigen", "palu", "palu_plus_plus", "recalkv"),
    },
}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _method_id(label: str) -> str:
    return "palu" if label == "palu_plus_plus" else label


def _ratio_key(ratio: float | None) -> str:
    return "baseline" if ratio is None else f"target_kv_ratio_{ratio}"


def _root(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def experiment(root: Path, model: str, label: str, ratio: float | None) -> ExperimentConfig:
    base = ExperimentConfig.from_toml(config_path(MODEL_CONFIGS[model]))
    method = _method_id(label)
    options: dict[str, Any] = {}
    if method == "eigen":
        options = {"selection": "decoder_output", "target_kv_ratios": [ratio or RATIOS[0]]}
    elif method in {"palu", "recalkv"}:
        options = {
            "search": "fisher_uniform",
            "head_group_size": 5 if base.model.family == "phi3" else 4,
            "rank_block_size": 8,
            "target_kv_ratios": [ratio or RATIOS[0]],
        }
        if label == "palu_plus_plus":
            steps, rate, batch_size = REFINEMENT[model]
            options.update(
                decoder_finetune=True,
                finetune_steps=steps,
                finetune_learning_rate=rate,
                finetune_batch_size=batch_size,
                finetune_weight_decay=0.0,
                gradient_clip=1.0,
                shared_state_dir=str(
                    root / "experiments" / f"{model}-palu" / "palu" / "state"
                ),
            )
    return replace(
        base,
        name=f"{model}-{label}",
        seed=SEED,
        output_root=root / "experiments",
        runtime=RuntimeConfig(device="0"),
        methods=(method,),
        method_options={method: options},
        stages=("fit", "select", "build"),
    )


def context_paths(root: Path, model: str, label: str):
    config = experiment(root, model, label, RATIOS[0])
    return create_context(config, _method_id(label)).paths


def _marker(root: Path, model: str, label: str, stage: str, ratio: float | None) -> Path:
    paths = context_paths(root, model, label)
    if stage == "fit":
        return paths.state / "weekend_fit.json"
    if stage == "select":
        return paths.state / f"weekend_select_{ratio}.json"
    return paths.models / _ratio_key(ratio) / "weekend_build.json"


def _identity(root: Path, model: str, label: str, stage: str, ratio: float | None) -> dict:
    config = experiment(root, model, label, ratio)
    return {
        "schema": 1,
        "model": model,
        "label": label,
        "stage": stage,
        "ratio": ratio,
        "config": config.to_dict(),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _valid_marker(path: Path, identity: dict) -> bool:
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    marker_identity = {
        key: value for key, value in payload.items()
        if key not in {"fingerprint", "elapsed_seconds", "git_commit"}
    }
    return payload.get("fingerprint") == _digest(identity) == _digest(marker_identity)


def _model_weights(path: Path) -> bool:
    from safetensors import SafetensorError, safe_open

    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError):
            return False
        files = [path / name for name in shards]
    else:
        files = list(path.glob("*.safetensors"))
    if files:
        try:
            for file in files:
                if not file.is_file() or file.stat().st_size == 0:
                    return False
                with safe_open(file, framework="pt", device="cpu") as weights:
                    if not weights.keys():
                        return False
        except (OSError, ValueError, SafetensorError):
            return False
        return True
    legacy = path / "pytorch_model.bin"
    if legacy.is_file() and legacy.stat().st_size > 0:
        return True
    sidecar = path / "phi3_attention_state.pt"
    if not sidecar.is_file():
        return False
    # Phi artifacts retain compressed attention only; frozen model weights are
    # loaded from the pinned base model. Inspect tensor metadata, not gigabytes
    # of CPU/GPU storage, and reject incomplete or mismatched sidecars.
    import torch

    try:
        config = json.loads((path / "config.json").read_text())
        artifact = json.loads((path / "artifact.json").read_text())
        if config.get("model_type") != "phi3" or not artifact.get("model", {}).get("revision"):
            return False
        method = artifact.get("method")
        if method in {"eigen", "stief"}:
            ranks = json.loads((path / "rank_config.json").read_text())
            required = {"q_proj.weight", "k_proj_low.weight", "k_proj_up.weight",
                        "v_proj_low.weight", "o_proj_up.weight"}
        elif method in {"palu", "recalkv"}:
            name = "recalkv_config.json" if method == "recalkv" else "palu_config.json"
            ranks = json.loads((path / name).read_text())["layers"]
            required = {"q_proj.weight", "k_proj.down.weight", "k_proj.up",
                        "v_proj.down.weight", "v_proj.up", "o_proj.weight"}
        else:
            return False
        layers = int(config["num_hidden_layers"])
        if len(ranks) != layers:
            return False
        states = torch.load(sidecar, map_location="meta", weights_only=True, mmap=True)
        return (isinstance(states, list) and len(states) == layers and layers > 0
                and all(isinstance(state, dict) and required <= state.keys()
                        and all(isinstance(value, torch.Tensor) and value.numel() > 0
                                for value in state.values()) for state in states))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError):
        return False


def _valid_build(root: Path, model: str, label: str, ratio: float) -> bool:
    path = context_paths(root, model, label).models / _ratio_key(ratio)
    identity = _identity(root, model, label, "build", ratio)
    if not (_valid_marker(path / "weekend_build.json", identity) and _model_weights(path)):
        return False
    try:
        artifact = json.loads((path / "artifact.json").read_text())
    except (OSError, ValueError):
        return False
    config = experiment(root, model, label, ratio)
    return (
        artifact.get("method") == _method_id(label)
        and artifact.get("model", {}).get("id") == config.model.model_id
        and artifact.get("model", {}).get("revision") == config.model.revision
    )


def _result_paths(root: Path, model: str, label: str, ratio: float | None, task: str):
    ratio_name = _ratio_key(ratio)
    output = root / "reports" / "results" / model / label / ratio_name
    return output / f"results_{task}.json", output / f"results_{task}.meta.json"


def _eval_identity(root: Path, model: str, label: str, ratio: float | None, task: str) -> dict:
    config = experiment(root, model, label, ratio)
    return {
        "schema": 1,
        "model": model,
        "label": label,
        "ratio": ratio,
        "task": task,
        "model_id": config.model.model_id,
        "revision": config.model.revision,
        "seed": SEED,
        "max_length": 16384 if task in MATH_TASKS else 2048,
        "math_total_tokens": 16384 if task in MATH_TASKS else None,
        "fewshot": 0,
        "lm_eval_version": importlib.metadata.version("lm-eval"),
        "checkpoint_fingerprint": (
            None if ratio is None else _digest(_identity(root, model, label, "build", ratio))
        ),
    }


def _valid_result(root: Path, model: str, label: str, ratio: float | None, task: str) -> bool:
    result, meta = _result_paths(root, model, label, ratio, task)
    if not _valid_marker(meta, _eval_identity(root, model, label, ratio, task)):
        return False
    try:
        payload = json.loads(result.read_text())
    except (OSError, ValueError):
        return False
    if task in {"wikitext2", "c4"}:
        return task in payload.get("ppl", {})
    return task in payload.get("lm_eval", {}) and bool(payload["lm_eval"][task])


def _run_worker(args: argparse.Namespace) -> None:
    root = _root(args.root)
    config = experiment(root, args.model, args.method, args.ratio)
    context = create_context(config, _method_id(args.method))
    context.paths.create()
    handler = context.method.handlers[args.stage]
    handler(context)


@dataclass(frozen=True)
class Job:
    model: str
    method: str
    ratio: float | None
    stage: str
    task: str | None = None

    @property
    def key(self) -> str:
        suffix = self.task or self.stage
        return f"{self.model}-{self.method}-{_ratio_key(self.ratio)}-{suffix}"


def _command(root: Path, job: Job) -> list[str]:
    if job.stage != "evaluate":
        command = [
            sys.executable, "-m", "aftermath_kv.campaign.short_benchmarks", "worker",
            "--root", str(root), "--model", job.model, "--method", job.method,
            "--stage", job.stage,
        ]
        if job.ratio is not None:
            command.extend(("--ratio", str(job.ratio)))
        return command
    config = experiment(root, job.model, job.method, job.ratio)
    model_path = (
        config.model.model_id if job.ratio is None
        else str(context_paths(root, job.model, job.method).models / _ratio_key(job.ratio))
    )
    assert job.task is not None
    result, _ = _result_paths(root, job.model, job.method, job.ratio, job.task)
    command = [
        sys.executable, "-m", "aftermath_kv.evaluation.evaluate",
        "--model_path", model_path, "--model_type", _method_id(job.method),
        "--revision", str(config.model.revision), "--cache_dir", str(config.model.cache_dir),
        "--tasks", job.task, "--device", "0", "--batch_size", "1",
        "--num_fewshot", "0", "--seed", str(SEED),
        "--max_length", "16384" if job.task in MATH_TASKS else "2048",
        "--output_path", str(result.parent),
    ]
    if job.task in MATH_TASKS:
        command.extend(("--math_total_tokens", "16384"))
    return command


def _expected(root: Path, job: Job) -> bool:
    if job.stage == "evaluate":
        assert job.task is not None
        return _valid_result(root, job.model, job.method, job.ratio, job.task)
    if job.stage == "build":
        assert job.ratio is not None
        return _valid_build(root, job.model, job.method, job.ratio)
    return _valid_marker(
        _marker(root, job.model, job.method, job.stage, job.ratio),
        _identity(root, job.model, job.method, job.stage, job.ratio),
    )


def _complete(root: Path, job: Job, seconds: float) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=work_root(),
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if job.stage == "evaluate":
        assert job.task is not None
        result, meta = _result_paths(root, job.model, job.method, job.ratio, job.task)
        payload = _eval_identity(root, job.model, job.method, job.ratio, job.task)
        payload.update(fingerprint=_digest(payload), elapsed_seconds=seconds, git_commit=commit)
        _write_json(meta, payload)
    else:
        identity = _identity(root, job.model, job.method, job.stage, job.ratio)
        identity.update(fingerprint=_digest(identity), elapsed_seconds=seconds, git_commit=commit)
        _write_json(_marker(root, job.model, job.method, job.stage, job.ratio), identity)


def _run_job(root: Path, state: CampaignState, job: Job, *, reserve_gib: int) -> bool:
    if job.stage == "evaluate" and job.task in MATH_TASKS and (root / MATH_PAUSE_FILENAME).is_file():
        print(f"PAUSED {job.key}: math evaluation disabled by {root / MATH_PAUSE_FILENAME}", flush=True)
        return False
    from aftermath_kv.campaign.tasks import command_task

    command = _command(root, job)
    spec = command_task(
        name=job.key, stage=job.stage, command=command,
        repo_root=work_root(),
        output_dir=root / "tasks" / job.stage / job.key,
        metadata={"kind": "weekend_short", "job": job.key},
    )
    state.register_task(spec)
    if _expected(root, job):
        if state.status(spec.task_id) != "succeeded":
            state.finish(spec.task_id, "succeeded", message="validated existing output")
        print(f"SKIP {job.key}", flush=True)
        return True
    if state.status(spec.task_id) == "succeeded":
        state.connection.execute(
            "UPDATE tasks SET status='pending', message='output missing or invalid' WHERE task_id=?",
            (spec.task_id,),
        )
        state.connection.commit()
    if job.stage == "build":
        free_gib = shutil.disk_usage(root).free / (1024**3)
        if free_gib < reserve_gib:
            print(f"DEFER {job.key}: only {free_gib:.1f} GiB free (reserve {reserve_gib})", flush=True)
            return False
    previous_logs = [int(path.stem.removeprefix("attempt_"))
                     for path in spec.output_dir.glob("attempt_*.log")
                     if path.stem.removeprefix("attempt_").isdigit()]
    attempt = max(int(state.task(spec.task_id)["attempts"]), max(previous_logs, default=0)) + 1
    log = spec.output_dir / f"attempt_{attempt}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if job.stage == "evaluate":
        assert job.task is not None
        _result_paths(root, job.model, job.method, job.ratio, job.task)[0].parent.mkdir(
            parents=True, exist_ok=True
        )
    state.claim(spec.task_id)
    print(f"RUN {job.key} -> {log}", flush=True)
    started = time.monotonic()
    with log.open("w") as handle:
        process = subprocess.run(
            command, cwd=spec.work_dir, stdout=handle, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"}, check=False,
        )
    elapsed = time.monotonic() - started
    if process.returncode != 0:
        state.finish(spec.task_id, "failed_recoverable", elapsed_seconds=elapsed, return_code=process.returncode, message=str(log))
        print(f"FAIL {job.key} ({process.returncode}); see {log}", flush=True)
        return False
    _complete(root, job, elapsed)
    if not _expected(root, job):
        state.finish(spec.task_id, "failed_recoverable", elapsed_seconds=elapsed, message="output validation failed")
        print(f"FAIL {job.key}: output validation failed", flush=True)
        return False
    state.finish(spec.task_id, "succeeded", elapsed_seconds=elapsed, return_code=0)
    print(f"DONE {job.key} ({elapsed / 60:.1f} min)", flush=True)
    return True


def _variants(partition: str) -> list[tuple[str, str, float | None]]:
    return [
        (model, method, None if method == "baseline" else ratio)
        for model, methods in PARTITIONS[partition].items()
        for method in methods
        for ratio in ((None,) if method == "baseline" else RATIOS)
    ]


def run(root: Path, partition: str, *, dry_run: bool = False,
        evaluate_only: bool = False, method: str | None = None) -> None:
    variants = _variants(partition)
    if method is not None:
        variants = [variant for variant in variants if variant[1] == method]
    if dry_run:
        print(json.dumps({
            "partition": partition, "variants": len(variants),
            "short_evaluations": len(variants) * len(SHORT_TASKS),
            "math_evaluations": 0 if evaluate_only else len(variants) * len(MATH_TASKS),
            "models": PARTITIONS[partition], "root": str(root),
            "evaluate_only": evaluate_only,
        }, indent=2))
        return
    if evaluate_only:
        missing = [(model, label, ratio) for model, label, ratio in variants
                   if ratio is not None and not _valid_build(root, model, label, ratio)]
        if missing:
            raise RuntimeError(f"Evaluation-only recovery requires retained checkpoints: {missing}")
    root.mkdir(parents=True, exist_ok=True)
    reserve = 100 if partition == "local" else 400
    state = CampaignState(root / "partitions" / partition / "campaign.sqlite3")
    state.recover_running()
    try:
        if evaluate_only:
            for model, label, ratio in variants:
                for task in SHORT_TASKS:
                    _run_job(root, state, Job(model, label, ratio, "evaluate", task), reserve_gib=reserve)
            print(json.dumps({"partition": partition, "task_summary": state.summary()}, indent=2), flush=True)
            return
        for model, methods in PARTITIONS[partition].items():
            if "baseline" in methods:
                for task in SHORT_TASKS:
                    _run_job(root, state, Job(model, "baseline", None, "evaluate", task), reserve_gib=reserve)
        for model, methods in PARTITIONS[partition].items():
            for method in methods:
                if method == "baseline":
                    continue
                if method != "palu_plus_plus" and not _run_job(
                    root, state, Job(model, method, None, "fit"), reserve_gib=reserve
                ):
                    continue
                for ratio in RATIOS:
                    if method in {"palu", "recalkv"} and not _run_job(
                        root, state, Job(model, method, ratio, "select"), reserve_gib=reserve
                    ):
                        continue
                    if method == "palu_plus_plus" and not _expected(
                        root, Job(model, "palu", ratio, "select")
                    ):
                        print(f"DEFER {model}-palu_plus_plus-{ratio}: PALU selection missing", flush=True)
                        continue
                    if not _run_job(
                        root, state, Job(model, method, ratio, "build"), reserve_gib=reserve
                    ):
                        continue
                    for task in SHORT_TASKS:
                        _run_job(root, state, Job(model, method, ratio, "evaluate", task), reserve_gib=reserve)
        for model, method, ratio in variants:
            if (root / MATH_PAUSE_FILENAME).is_file():
                print(f"Math evaluations paused by {root / MATH_PAUSE_FILENAME}", flush=True)
                break
            if ratio is not None and not _valid_build(root, model, method, ratio):
                continue
            for task in MATH_TASKS:
                _run_job(root, state, Job(model, method, ratio, "evaluate", task), reserve_gib=reserve)
        print(json.dumps({"partition": partition, "task_summary": state.summary()}, indent=2), flush=True)
    finally:
        state.close()


def report(roots: list[Path]) -> None:
    rows: dict[tuple[str, str, str, str], dict] = {}
    for root in roots:
        for meta in (root / "reports" / "results").glob("*/*/*/results_*.meta.json"):
            try:
                payload = json.loads(meta.read_text())
                result = meta.with_name(meta.name.replace(".meta.json", ".json"))
                values = json.loads(result.read_text())
            except (OSError, ValueError):
                continue
            model, method, ratio = meta.parts[-4:-1]
            task = str(payload.get("task"))
            key = (model, method, ratio, task)
            marker_identity = {
                key: value for key, value in payload.items()
                if key not in {"fingerprint", "elapsed_seconds", "git_commit"}
            }
            if payload.get("fingerprint") != _digest(marker_identity):
                continue
            metrics = values.get("ppl", {}).get(task, values.get("lm_eval", {}).get(task, {}))
            if metrics == {} or metrics is None:
                continue
            metric_name = {
                "wikitext2": "ppl",
                "c4": "ppl",
                "hellaswag": "acc_norm,none",
                "piqa": "acc_norm,none",
                "mmlu": "acc,none",
                "aime25": "exact_match,none",
                "hendrycks_math500": "exact_match,none",
            }[task]
            score = metrics if metric_name == "ppl" else metrics.get(metric_name)
            if score is None:
                continue
            rows[key] = {
                "model": model, "method": method, "ratio": ratio,
                "task": task, "metric": metric_name, "score": score,
                "metrics": json.dumps(metrics, sort_keys=True),
                "achieved_ratio": values.get("compression", {}).get("ratio", 1.0),
                "root": str(root),
            }
    expected = 4 * (1 + 4 * len(RATIOS)) * (len(SHORT_TASKS) + len(MATH_TASKS))
    print(json.dumps({"completed": len(rows), "expected": expected, "missing": expected - len(rows)}, indent=2), file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=("model", "method", "ratio", "achieved_ratio", "task", "metric", "score", "metrics", "root"))
    writer.writeheader()
    writer.writerows(rows[key] for key in sorted(rows))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker", "status", "report", "pause-math"))
    parser.add_argument("--reason", default="Math evaluation protocol requires audit")
    parser.add_argument("--root", default="artifacts/campaigns/weekend-short-v1")
    parser.add_argument("--partition", choices=tuple(PARTITIONS))
    parser.add_argument("--model", choices=tuple(MODEL_CONFIGS))
    parser.add_argument("--method", choices=("baseline", "eigen", "palu", "palu_plus_plus", "recalkv"))
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--stage", choices=("fit", "select", "build"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true", help="Reuse checkpoints; never train or run math")
    parser.add_argument("--report-root", action="append", default=[])
    args = parser.parse_args(argv)
    root = _root(args.root)
    if args.action == "pause-math":
        print(pause_math(root, args.reason))
    elif args.action == "run":
        if args.partition is None:
            parser.error("run requires --partition")
        if args.dry_run:
            run(root, args.partition, dry_run=True, evaluate_only=args.evaluate_only, method=args.method)
        else:
            lock = root / "partitions" / args.partition / "runner.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            with lock.open("w") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise SystemExit(f"Partition {args.partition} already has a runner") from exc
                run(root, args.partition, evaluate_only=args.evaluate_only, method=args.method)
    elif args.action == "worker":
        if args.model is None or args.method is None or args.stage is None:
            parser.error("worker requires --model, --method, and --stage")
        _run_worker(args)
    elif args.action == "status":
        if args.partition is None:
            parser.error("status requires --partition")
        db = root / "partitions" / args.partition / "campaign.sqlite3"
        if not db.is_file():
            print(json.dumps({"partition": args.partition, "status": "not_started"}, indent=2))
            return
        state = CampaignState(db, read_only=True)
        try:
            print(json.dumps({"partition": args.partition, "task_summary": state.summary(),
                              "math_paused": (root / MATH_PAUSE_FILENAME).is_file()}, indent=2))
        finally:
            state.close()
    else:
        report([_root(path) for path in (args.report_root or [args.root])])


if __name__ == "__main__":
    main()
