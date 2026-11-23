"""Match cache budgets by tuning EigenAttention's original decoder-error budget.

Each probe uses the official-style layerwise spectral-threshold search (step
0.02, decoder-output relative L2, original-model prefix inputs). No probe uses
uniform ranks, evaluation metrics, or decoder-output factor optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from aftermath_kv.paths import module_file, work_root


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_profile(model, path: Path, budget: float, layers: list[dict]) -> None:
    from aftermath_kv.runtime.loading import full_kv_rank

    ranks = [[int(layer.self_attn.rank_kq), int(layer.self_attn.rank_v)]
             for layer in model.model.layers]
    denominator = 2 * len(ranks) * full_kv_rank(model.config)
    atomic_json(path, {"selection": "decoder_output", "error_budget": budget,
                      "rank_config": ranks, "layers": layers,
                      "achieved_ratio": sum(sum(pair) for pair in ranks) / denominator})


def match_budget(target: float, evaluate: Callable[[float], dict], *,
                 max_trials: int = 12, tolerance: float = 0.01,
                 history: list[dict] | None = None) -> dict:
    """Bounded search; never exceed the cache budget or fall back to uniform."""
    if not 0 < target <= 1 or max_trials < 1 or tolerance < 0:
        raise ValueError("Invalid ratio, trial count or tolerance")
    trials = list(history or [])
    for _ in range(max_trials):
        feasible = [p for p in trials if p["achieved_ratio"] <= target + 1e-12]
        best = max(feasible, key=lambda p: p["achieved_ratio"], default=None)
        if best is not None and target - best["achieved_ratio"] <= tolerance:
            return best
        # A smaller error budget keeps more rank. Bracket the crossing, then
        # bisect. Rank curves are discrete, so exact target equality is not assumed.
        lower = max((p["error_budget"] for p in trials if p["achieved_ratio"] > target), default=0.0)
        upper = min((p["error_budget"] for p in feasible), default=None)
        if upper is None:
            budget = min(2.0, max(0.025, 2 * max((p["error_budget"] for p in trials), default=0.0)))
        else:
            budget = (lower + upper) / 2
        if any(math.isclose(budget, p["error_budget"], abs_tol=1e-10) for p in trials):
            break
        profile = evaluate(budget)
        if not math.isfinite(profile["achieved_ratio"]) or not 0 < profile["achieved_ratio"] <= 1:
            raise ValueError("Invalid achieved cache ratio")
        if not math.isclose(profile["error_budget"], budget, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("Probe error-budget mismatch")
        trials.append(profile)
    feasible = [p for p in trials if p["achieved_ratio"] <= target + 1e-12]
    best = max(feasible, key=lambda p: p["achieved_ratio"], default=None)
    if best is not None and target - best["achieved_ratio"] <= tolerance:
        return best
    achieved = best["achieved_ratio"] if best else None
    raise RuntimeError(f"Original EigenAttention search could not match retained ratio {target} "
                       f"within tolerance {tolerance}; best feasible={achieved}. "
                       "The original 0.45 per-path rank guard and discrete thresholds can limit "
                       "reachable budgets. No uniform-rank fallback was used.")


def run(args: argparse.Namespace) -> None:
    repo = work_root()
    # Invalidate cached probes if numerical implementation or calibration changes.
    inputs = {key: getattr(args, key) for key in
              ("model", "net", "revision", "dtype", "calib_dataset", "nsamples", "seqlen", "seed")}
    files = [module_file(name) for name in ("aftermath_kv.commands.main_training", "aftermath_kv.decomposition.eigen_attn",
                                     "aftermath_kv.decomposition.svd", "aftermath_kv.decomposition.hooks", "aftermath_kv.models.decompose_modules",
                                     "aftermath_kv.models.modeling_phi3_compressed", "aftermath_kv.runtime.loading")]
    inputs["source"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    inputs["versions"] = {name: importlib.metadata.version(name) for name in ("torch", "transformers")}
    selection_path = args.save_dir / "eigen_selection.json"
    started_path = args.save_dir / "eigen_decoder_build_started.json"
    ownership = {"calibration_identity": inputs, "requested_ratio": args.target_kv_ratio}
    own_partial = started_path.exists() and json.loads(started_path.read_text()) == ownership
    has_weights = (any(args.save_dir.glob("*.safetensors"))
                   or (args.save_dir / "phi3_attention_state.pt").exists()
                   or (args.save_dir / "pytorch_model.bin").exists())
    if has_weights and not selection_path.exists() and not own_partial:
        raise FileExistsError("Checkpoint already exists without decoder-output selection provenance; "
                              "use a new output root to preserve the uniform-rank results")
    if selection_path.exists():
        from aftermath_kv.campaign.short_benchmarks import _model_weights

        existing = json.loads(selection_path.read_text())
        if (existing.get("calibration_identity") != inputs
                or existing.get("requested_ratio") != args.target_kv_ratio):
            raise FileExistsError("Existing EigenAttention checkpoint has different provenance; use a new output root")
        if (existing.get("calibration_identity") == inputs
                and existing.get("requested_ratio") == args.target_kv_ratio
                and existing.get("status") == "succeeded" and _model_weights(args.save_dir)):
            print(f"Reusing validated decoder-output checkpoint {args.save_dir}", flush=True)
            return
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    state = args.state_dir / "decoder_output" / identity
    state.mkdir(parents=True, exist_ok=True)

    def command(budget: float, report: Path, export: bool) -> list[str]:
        result = [sys.executable, "-m", "aftermath_kv.commands.main_training", "--method", "eigen",
                  "--model", args.model, "--net", args.net, "--cache_dir", str(args.cache_dir),
                  "--output_dir", str(args.output_dir), "--device", str(args.device),
                  "--dtype", args.dtype, "--calib_dataset", args.calib_dataset,
                  "--nsamples", str(args.nsamples), "--seqlen", str(args.seqlen),
                  "--seed", str(args.seed), "--error_budget", str(budget),
                  "--eigen_profile_report", str(report)]
        if args.revision:
            result.extend(("--revision", args.revision))
        result.extend(("--save_dir", str(args.save_dir)) if export else ("--eigen_profile_only",))
        return result

    def evaluate(budget: float) -> dict:
        report = state / f"probe_{budget:.12g}.json"
        if not report.exists():
            subprocess.run(command(budget, report, False), cwd=repo, check=True)
        profile = json.loads(report.read_text())
        print(json.dumps({"probe_budget": budget, "achieved_ratio": profile["achieved_ratio"]}), flush=True)
        return profile

    history = [json.loads(path.read_text()) for path in sorted(state.glob("probe_*.json"))]
    try:
        selected = match_budget(args.target_kv_ratio, evaluate, max_trials=args.max_trials,
                                tolerance=args.ratio_tolerance, history=history)
    except RuntimeError as exc:
        atomic_json(state / f"selection_{args.target_kv_ratio}.json",
                    {"status": "unmatched", "requested_ratio": args.target_kv_ratio, "error": str(exc)})
        raise
    final_report = state / f"export_{args.target_kv_ratio}.json"
    atomic_json(started_path, ownership)
    subprocess.run(command(selected["error_budget"], final_report, True), cwd=repo, check=True)
    final = json.loads(final_report.read_text())
    if final["rank_config"] != selected["rank_config"]:
        raise RuntimeError("Export ranks differ from measured error-selected ranks")
    atomic_json(args.save_dir / "eigen_selection.json",
                {**final, "status": "succeeded", "requested_ratio": args.target_kv_ratio,
                 "ratio_tolerance": args.ratio_tolerance, "calibration_identity": inputs})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--net", required=True)
    parser.add_argument("--revision")
    for name in ("cache_dir", "state_dir", "save_dir", "output_dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--calib_dataset", default="wikitext2")
    parser.add_argument("--nsamples", type=int, default=256)
    parser.add_argument("--seqlen", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--target_kv_ratio", type=float, required=True)
    parser.add_argument("--ratio_tolerance", type=float, default=0.01)
    parser.add_argument("--max_trials", type=int, default=12)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
