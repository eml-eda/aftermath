"""One-seed Llama-2-7B short-task campaign across Huawei and two Rene GPUs.

Reuses the tested retained-checkpoint worker, markers and task isolation, but
has its own ratio-level partition plan. No math tasks or implicit extra seeds.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from aftermath_kv.campaign import short_benchmarks as base
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.paths import work_root

MODEL = "llama2_7b"
RATIOS = (0.9, 0.7, 0.6, 0.5)
PLAN = {
    "huawei": (("baseline", None), ("palu", 0.6), ("eigen", 0.6),
               ("palu", 0.5), ("eigen", 0.5)),
    "rene0": (("palu_plus_plus", 0.9), ("palu_plus_plus", 0.7),
              ("palu_plus_plus", 0.6), ("palu_plus_plus", 0.5),
              ("palu", 0.9), ("palu", 0.7)),
    "rene1": (("recalkv", 0.9), ("recalkv", 0.7), ("recalkv", 0.6),
              ("recalkv", 0.5), ("eigen", 0.9), ("eigen", 0.7)),
}


@contextmanager
def campaign_context():
    """Scope configuration overrides to this campaign, never existing runners."""
    original_command = base._command

    def command(root, job):
        result = original_command(root, job)
        if job.stage != "evaluate":
            result[2] = "aftermath_kv.campaign.llama2_short"
        return result

    updates = {
        "MODEL_CONFIGS": {MODEL: "llama2-7b-recalkv-budget.toml"},
        "REFINEMENT": {MODEL: (64, 1e-5, 4)},
        "RATIOS": RATIOS, "MATH_TASKS": (), "SEED": 1,
        "_command": command,
    }
    previous = {key: getattr(base, key) for key in updates}
    try:
        for key, value in updates.items():
            setattr(base, key, value)
        yield
    finally:
        for key, value in previous.items():
            setattr(base, key, value)


def dry_plan(partition: str) -> dict:
    return {"model": MODEL, "seed": 1, "partition": partition,
            "variants": [{"method": label, "ratio": ratio} for label, ratio in PLAN[partition]],
            "tasks": list(base.SHORT_TASKS), "evaluations": len(PLAN[partition]) * len(base.SHORT_TASKS),
            "total_compressed_variants": 16, "total_evaluations_including_baseline": 85,
            "calibration": "256x1024 WikiText2", "update": "256x2048 WikiText2, seed 10001",
            "refinement": {"steps": 64, "learning_rate": 1e-5, "batch_size": 4,
                           "loss": "layer_normalized", "gradient_clip": 1.0}}


def run_worker(args: argparse.Namespace) -> None:
    """Resolve legacy numerical scripts from the repository, not package dir."""
    root = args.root.expanduser().resolve()
    config = base.experiment(root, args.model, args.method, args.ratio)
    context = base.create_context(config, base._method_id(args.method))
    context.repo_root = work_root()
    context.paths.create()
    context.method.handlers[args.stage](context)


def run(root: Path, partition: str, method: str | None = None) -> None:
    variants = tuple((label, ratio) for label, ratio in PLAN[partition]
                     if method is None or label == method)
    if not variants:
        raise ValueError(f"No settings for method {method!r} in partition {partition}")
    root.mkdir(parents=True, exist_ok=True)
    state = CampaignState(root / "partitions" / partition / "campaign.sqlite3")
    state.recover_running()
    status_path = root / "partitions" / partition / "status.json"

    def snapshot(status, job=None):
        base._write_json(status_path, {"status": status, "partition": partition,
                         "hostname": platform.node(), "pid": os.getpid(),
                         "active_job": job.key if job else None,
                         "method_filter": method,
                         "task_summary": state.summary(), "updated_at": time.time(),
                         "plan": dry_plan(partition)})

    def job(label, ratio, stage, task=None):
        specification = base.Job(MODEL, label, ratio, stage, task)
        snapshot("running", specification)
        # Separate subprocess/task logs isolate failures. A retry can recover a
        # transient download/allocator failure without marking partial output valid.
        for attempt in range(2):
            if base._run_job(root, state, specification, reserve_gib=25 if partition == "huawei" else 100):
                snapshot("running")
                return True
            if attempt == 0:
                time.sleep(5)
        snapshot("running")
        return False

    fits = set()
    selections = set()
    try:
        for label, ratio in variants:
            if label == "baseline":
                for task in base.SHORT_TASKS:
                    job(label, None, "evaluate", task)
                continue
            fit_label = "palu" if label == "palu_plus_plus" else label
            if fit_label not in fits:
                if not job(fit_label, None, "fit"):
                    continue
                fits.add(fit_label)
            if fit_label in {"palu", "recalkv"} and (fit_label, ratio) not in selections:
                if not job(fit_label, ratio, "select"):
                    continue
                selections.add((fit_label, ratio))
            if not job(label, ratio, "build"):
                continue
            for task in base.SHORT_TASKS:
                job(label, ratio, "evaluate", task)
        completed = sum(base._valid_result(root, MODEL, label, ratio, task)
                        for label, ratio in variants for task in base.SHORT_TASKS)
        expected = len(variants) * len(base.SHORT_TASKS)
        snapshot("succeeded" if completed == expected else "incomplete")
        print(json.dumps({"partition": partition, "completed_evaluations": completed,
                          "expected_evaluations": expected, "task_summary": state.summary()}), flush=True)
    except BaseException:
        snapshot("interrupted_or_failed")
        raise
    finally:
        state.close()


def report(roots: list[Path]) -> None:
    fields = ("model", "method", "seed", "requested_ratio", "achieved_ratio", "task", "metric", "score")
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    count = 0
    for variants in PLAN.values():
        for label, ratio in variants:
            for task in base.SHORT_TASKS:
                for root in roots:
                    path, meta = base._result_paths(root, MODEL, label, ratio, task)
                    try:
                        provenance = json.loads(meta.read_text())
                        identity = {key: value for key, value in provenance.items()
                                    if key not in {"fingerprint", "elapsed_seconds", "git_commit"}}
                        expected = base._eval_identity(root, MODEL, label, ratio, task)
                        # Copied reports retain their original checkpoint/root
                        # fingerprint; validate all portable provenance fields.
                        if provenance.get("fingerprint") != base._digest(identity):
                            continue
                        if any(identity.get(key) != value for key, value in expected.items()
                               if key != "checkpoint_fingerprint"):
                            continue
                        payload = json.loads(path.read_text())
                    except (OSError, ValueError):
                        continue
                    metric = {"hellaswag": "acc_norm,none", "piqa": "acc_norm,none",
                              "mmlu": "acc,none", "wikitext2": "ppl", "c4": "ppl"}[task]
                    try:
                        score = payload["ppl"][task] if metric == "ppl" else payload["lm_eval"][task][metric]
                    except (KeyError, TypeError):
                        continue
                    writer.writerow(dict(zip(fields, (MODEL, label, 1, ratio if ratio else 1.0,
                        payload.get("compression", {}).get("ratio", 1.0), task, metric, score), strict=True)))
                    count += 1
                    break
    print(json.dumps({"completed": count, "expected": 85, "missing": 85 - count}), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "worker", "status", "report", "dry-run"])
    parser.add_argument("--root", type=Path, default=Path("artifacts/campaigns/llama2-7b-short-v1"))
    parser.add_argument("--partition", choices=list(PLAN))
    parser.add_argument("--model", choices=[MODEL])
    parser.add_argument("--method", choices=["eigen", "palu", "palu_plus_plus", "recalkv"])
    parser.add_argument("--stage", choices=["fit", "select", "build"])
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--report-root", type=Path, action="append", default=[])
    parser.add_argument("--wait", action="store_true", help="Wait for this GPU partition's runner lock")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    with campaign_context():
        if args.action == "worker":
            if not args.model or not args.method or not args.stage:
                parser.error("worker requires --model, --method and --stage")
            run_worker(args)
        elif args.action == "report":
            report([p.resolve() for p in args.report_root] or [root])
        else:
            if not args.partition:
                parser.error("partition required")
            if args.action == "dry-run":
                print(json.dumps(dry_plan(args.partition), indent=2))
            elif args.action == "status":
                path = root / "partitions" / args.partition / "status.json"
                print(path.read_text() if path.exists() else '{"status":"not_started"}')
            else:
                lock = root / "partitions" / args.partition / "runner.lock"
                lock.parent.mkdir(parents=True, exist_ok=True)
                with lock.open("a") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB))
                    run(root, args.partition, method=args.method)


if __name__ == "__main__":
    main()
