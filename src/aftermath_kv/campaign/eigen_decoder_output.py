"""Separate replacement campaigns for original error-selected EigenAttention."""

from __future__ import annotations

import argparse
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from aftermath_kv.campaign import short_benchmarks as base
from aftermath_kv.campaign.state import CampaignState

MODELS = {**base.MODEL_CONFIGS, "llama2_7b": "models/llama2-7b-recalkv-budget.toml"}


@contextmanager
def worker_context():
    original_configs, original_command = base.MODEL_CONFIGS, base._command

    def command(root, job):
        result = original_command(root, job)
        if job.stage != "evaluate":
            result[2] = "aftermath_kv.campaign.eigen_decoder_output"
        return result

    base.MODEL_CONFIGS, base._command = MODELS, command
    try:
        yield
    finally:
        base.MODEL_CONFIGS, base._command = original_configs, original_command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "dry-run", "worker"])
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--ratios", help="Comma-separated retained-cache ratios")
    parser.add_argument("--method", choices=["eigen"], default="eigen")
    parser.add_argument("--stage", choices=["fit", "build"])
    parser.add_argument("--ratio", type=float)
    args = parser.parse_args()
    root = (args.root or Path(f"artifacts/campaigns/eigen-decoder-output-{args.model}-v1")).expanduser().resolve()
    args.root = root
    ratios = tuple(float(value) for value in args.ratios.split(",")) if args.ratios else (
        (0.9, 0.7, 0.6, 0.5) if args.model == "llama2_7b" else (0.9, 0.8, 0.7, 0.6))
    if not ratios or any(not 0 < ratio <= 1 for ratio in ratios):
        parser.error("ratios must be retained-cache fractions in (0, 1]")
    with worker_context():
        if args.action == "worker":
            if not args.stage:
                parser.error("worker requires a stage")
            base._run_worker(args)
            return
        description = {"model": args.model, "root": str(root), "seed": 1,
                       "selection": "decoder_output", "ratios": ratios,
                       "tasks": base.SHORT_TASKS, "evaluations": len(ratios) * len(base.SHORT_TASKS),
                       "max_budget_trials": 12, "ratio_tolerance": 0.01,
                       "unreachable_budget": "explicit failure, never uniform fallback"}
        print(json.dumps(description, indent=2), flush=True)
        if args.action == "dry-run":
            return
        root.mkdir(parents=True, exist_ok=True)
        with (root / "runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = CampaignState(root / "campaign.sqlite3")
            try:
                state.recover_running()
                for ratio in ratios:
                    if not base._run_job(root, state, base.Job(args.model, "eigen", ratio, "build"), reserve_gib=25):
                        continue
                    for task in base.SHORT_TASKS:
                        base._run_job(root, state, base.Job(args.model, "eigen", ratio, "evaluate", task), reserve_gib=25)
                print(json.dumps({"task_summary": state.summary()}), flush=True)
            finally:
                state.close()


if __name__ == "__main__":
    main()
