"""Choose model-specific epsilons from calibration-only decoder-error curves."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from aftermath_kv.campaign.eigen_epsilon import (
    PARTITIONS,
    REPO,
    configuration,
    execution_environment,
    paths,
    source_digest,
)
from aftermath_kv.campaign.state import utc_now
from aftermath_kv.decomposition.eigen_budget import atomic_json

TARGETS = (0.9, 0.75, 0.6)
TOLERANCE = 0.03


def replay(curves: dict, epsilon: float) -> dict:
    """Replay the original first-crossing/rollback rule; never force ranks."""
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be positive and finite")
    if curves.get("status") != "complete" or len(curves["layers"]) != curves["layers_expected"]:
        raise ValueError("Cannot select epsilon from incomplete curves")
    ranks = []
    total_full = 0
    for layer in curves["layers"]:
        full_k, full_v = layer["full_rank_k"], layer["full_rank_v"]
        points = layer["points"]
        if not points:
            raise ValueError("Missing layer curve")
        terminal = points[-1]
        guard = curves["minimum_rank_guard"]
        if terminal["rank_k"] > guard * full_k and terminal["rank_v"] > guard * full_v:
            raise ValueError("Curve does not reach the original rank guard")
        selected = terminal
        for point in points:
            error = point["relative_decoder_output_error"]
            if not math.isfinite(error):
                raise ValueError("Non-finite decoder reconstruction error")
            if (error >= epsilon or point["rank_k"] <= guard * full_k
                    or point["rank_v"] <= guard * full_v):
                selected = point
                break
        ranks.append([selected["rollback_rank_k"], selected["rollback_rank_v"]])
        total_full += full_k + full_v
    return {"epsilon": epsilon, "achieved_ratio": sum(map(sum, ranks)) / total_full,
            "rank_config": ranks}


def select_epsilons(curves: dict) -> dict:
    # The epsilon-to-rank mapping changes only at measured error values. Test
    # interval interiors, not a numerical bisection or a guessed epsilon grid.
    errors = sorted({0.0} | {float(point["relative_decoder_output_error"])
                    for layer in curves["layers"] for point in layer["points"]})
    if not all(math.isfinite(error) and error >= 0 for error in errors):
        raise ValueError("Invalid measured errors")
    candidates = [(left + right) / 2 for left, right in zip(errors, errors[1:], strict=False)]
    candidates.append(max(errors[-1] * 2, 1e-8))
    profiles = [replay(curves, float(f"{epsilon:.12g}")) for epsilon in candidates if epsilon > 0]
    selected = []
    for target in TARGETS:
        best = min(profiles, key=lambda profile: (abs(profile["achieved_ratio"] - target),
                                                  profile["epsilon"]))
        delta = abs(best["achieved_ratio"] - target)
        selected.append({**best, "target_ratio": target, "absolute_ratio_error": delta,
                         "within_tolerance": delta <= TOLERANCE})
    return {"status": "selected" if all(p["within_tolerance"] for p in selected) else "unreachable",
            "tolerance": TOLERANCE, "selection": selected,
            "minimum_reachable_ratio": min(p["achieved_ratio"] for p in profiles),
            "maximum_reachable_ratio": max(p["achieved_ratio"] for p in profiles),
            "uses_benchmark_metrics": False, "uses_uniform_ranks": False}


def probe_command(root: Path, model: str) -> list[str]:
    config = configuration(root, model, 0.045)
    return [sys.executable, "-m", "aftermath_kv.commands.main_training", "--method", "eigen",
            "--model", config.model.model_id, "--revision", str(config.model.revision),
            "--net", config.model.model_id.rsplit("/", 1)[-1],
            "--cache_dir", str(config.model.cache_dir), "--device", "0", "--dtype", config.model.dtype,
            "--calib_dataset", config.calibration.dataset, "--nsamples", str(config.calibration.num_samples),
            "--seqlen", str(config.calibration.sequence_length), "--seed", str(config.seed),
            "--output_dir", str(root / "models" / model / "logs"), "--eigen_profile_only",
            "--eigen_error_curve_report", str(root / "models" / model / "curves.json")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--partition", choices=tuple(PARTITIONS), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    description = {"partition": args.partition, "models": PARTITIONS[args.partition],
                   "targets": TARGETS, "tolerance": TOLERANCE, "calibration_only": True,
                   "calibration": "256 x 1024 WikiText2", "seed": 1}
    print(json.dumps(description, indent=2), flush=True)
    if args.dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {**description, "code_sha256": source_digest(), "configurations": {
            model: configuration(root, model, 0.045).to_dict() for model in PARTITIONS[args.partition]}}
        launch = root / "launch.json"
        if launch.exists() and json.loads(launch.read_text()) != manifest:
            raise RuntimeError("Calibration provenance changed; use a new root")
        atomic_json(launch, manifest)
        for model in PARTITIONS[args.partition]:
            directory = root / "models" / model
            directory.mkdir(parents=True, exist_ok=True)
            curve_file = directory / "curves.json"
            selected_file = directory / "epsilon_selection.json"
            if curve_file.exists() and json.loads(curve_file.read_text()).get("status") == "complete":
                atomic_json(selected_file, select_epsilons(json.loads(curve_file.read_text())))
                print(f"REUSE complete calibration curves: {model}", flush=True)
                continue
            context, _, _ = paths(root, model, 0.045)
            command = probe_command(root, model)
            atomic_json(root / "status.json", {"status": "calibrating", "model": model,
                        "updated_at": utc_now(), "targets": TARGETS})
            for attempt in range(2):
                # New logs on resume preserve earlier failed/partial attempts.
                log_path = directory / f"probe-{os.getpid()}-{attempt + 1}.log"
                with log_path.open("w") as log:
                    log.write("$ " + " ".join(command) + "\n")
                    log.flush()
                    print(f"{utc_now()} START curves for {model}; {log_path}", flush=True)
                    result = subprocess.run(command, cwd=REPO, env=execution_environment(context),
                                            stdout=log, stderr=subprocess.STDOUT, check=False)
                if result.returncode == 0 and curve_file.exists():
                    curves = json.loads(curve_file.read_text())
                    selection = select_epsilons(curves)
                    atomic_json(selected_file, selection)
                    print(json.dumps({"model": model, **selection}), flush=True)
                    break
                print(f"FAILED {model}: exit={result.returncode}; see {log_path}", flush=True)
        selections = {model: json.loads((root / "models" / model / "epsilon_selection.json").read_text())
                      for model in PARTITIONS[args.partition]
                      if (root / "models" / model / "epsilon_selection.json").exists()}
        succeeded = (len(selections) == len(PARTITIONS[args.partition])
                     and all(s["status"] == "selected" for s in selections.values()))
        atomic_json(root / "status.json", {"status": "selected" if succeeded else "needs_review",
                    "updated_at": utc_now(), "models": selections, "benchmarks_started": False})


if __name__ == "__main__":
    main()
