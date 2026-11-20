"""Two-worker, evaluation-only combined-cache study with a shared job queue."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
import time
import tomllib
from pathlib import Path

from aftermath_kv.campaign.cache_composition import (
    DEFAULT_CONFIG,
    REPO,
    atomic_json,
    checkpoint_signature,
    execute_logged,
    job_name,
    source_fingerprint,
)
from aftermath_kv.paths import source_key


def jobs(settings: dict) -> list[dict]:
    result = []
    for task in settings["tasks"]:
        for parent in ("native", "palu_plus_plus", "recalkv"):
            for treatment in ({"mode": "none"},
                              {"mode": "evict", "token_fraction": 0.75},
                              {"mode": "evict", "budget": 0.14}):
                result.append({"parent": parent, "kind": "longbench", "bits": 4,
                               "native": parent == "native", "ratio": 0.7,
                               "task": task, **treatment})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = tomllib.loads(DEFAULT_CONFIG.read_text())["study"]
    root = REPO / "artifacts/campaigns/qwen3-8b-cache-combined-v1"
    if args.smoke_test:
        root = root.with_name(root.name + "-smoke")
    old = REPO / "artifacts/campaigns/qwen3-8b-cache-composition-v1"
    paths = {method: old / method / "experiments" / method / adapter / "models/target_kv_ratio_0.7"
             for method, adapter in (("palu_plus_plus", "palu"), ("recalkv", "recalkv"))}
    matrix = jobs(settings)
    if args.smoke_test:
        matrix = [{**job, "smoke_samples": 1} for job in matrix
                  if job["task"] == settings["tasks"][0]]
    if args.dry_run:
        print(json.dumps({"jobs": matrix, "checkpoints": {k: str(v) for k, v in paths.items()}}, indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = source_fingerprint(settings)
    fingerprint["sources"][source_key(Path(__file__))] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    fingerprint["checkpoints"] = {key: checkpoint_signature(path) for key, path in paths.items()}
    with (root / "manifest.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = root / "provenance.json"
        if manifest.exists() and json.loads(manifest.read_text()) != fingerprint:
            raise RuntimeError("Combined study provenance changed; use a new study root")
        atomic_json(manifest, fingerprint)
        atomic_json(root / "plan.json", matrix)
    for spec in matrix:
        directory = root / "tasks" / job_name(spec)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "worker.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            result = directory / "result.json"
            if result.exists():
                continue
            status = directory / "status.json"
            if status.exists() and json.loads(status.read_text())["status"] == "failed":
                continue
            atomic_json(status, {"status": "running", "worker": args.worker_id, "spec": spec})
            command = [sys.executable, "-u", "-m", "aftermath_kv.campaign.cache_composition",
                       "--worker", "--method", "recalkv", "--spec", json.dumps(spec),
                       "--model-path", str(paths.get(spec["parent"], "native")),
                       "--result", str(result)]
            if args.smoke_test:
                command.append("--smoke-test")
            started = time.monotonic()
            print(f"START {job_name(spec)}", flush=True)
            try:
                with (directory / "attempt.log").open("a") as log:
                    execute_logged(command, log)
                state = {"status": "succeeded"}
            except Exception as error:
                state = {"status": "failed", "error": str(error)}
            atomic_json(status, {**state, "worker": args.worker_id, "spec": spec,
                                 "elapsed_seconds": time.monotonic() - started})
            print(f"{state['status'].upper()} {job_name(spec)}", flush=True)


if __name__ == "__main__":
    main()
