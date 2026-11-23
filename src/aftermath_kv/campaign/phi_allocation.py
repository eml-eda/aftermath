"""Matched-budget Phi allocation screen, followed by gated three-seed confirmation."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.paths import module_file, work_root
from aftermath_kv.research.common import TASKS, _metric, _save, development_gate
from aftermath_kv.research.phi_allocation import ALLOCATIONS, allocation_profile
from aftermath_kv.research.phi_preservation import MODEL, REVISION, VARIANTS


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preflight(args: argparse.Namespace) -> tuple[dict, dict, Path, list[int]]:
    state_root = args.state_root.expanduser().resolve()
    prior = args.prior.expanduser().resolve()
    seeds = [1] if args.smoke else [1, 2, 3]
    expected = (2, 128) if args.smoke else (256, 1024)
    profiles, fingerprints = {}, {}
    for seed in seeds:
        state = state_root / f"seed_{seed}"
        fisher = json.loads((state / "fisher.json").read_text())
        if ((fisher["model"], fisher["revision"], fisher["seed"]) != (MODEL, REVISION, seed)
                or (fisher["nsamples"], fisher["seqlen"]) != expected):
            raise ValueError(f"Unexpected calibration identity in {state}")
        ranks = state / "palu_config_target_0.7.json"
        source = json.loads(ranks.read_text())
        if len(source["layers"]) != 40 or not math.isclose(source["actual_ratio"], 0.7):
            raise ValueError("Study requires the 40-layer Phi-4 model at ratio 0.7")
        for index in range(40):
            if not (state / "covariance" / f"layer_{index}.pt").is_file():
                raise FileNotFoundError(f"Missing seed-{seed} covariance for layer {index}")
        profiles[seed] = {name: allocation_profile(source, name) for name in ALLOCATIONS}
        fingerprints[str(seed)] = {"fisher": sha256_file(state / "fisher.json"), "ranks": sha256_file(ranks)}
    previous = json.loads((prior / "manifest.json").read_text())
    config = previous["config"]
    if (config["model"] != MODEL or config["revision"] != REVISION or config["seed"] != 1
            or config["ratio"] != 0.7 or config["smoke"] != args.smoke
            or config["variants"]["old_recipe"] != asdict(VARIANTS["old_recipe"])
            or config["update_samples"] != (2 if args.smoke else 256)
            or config["update_length"] != (128 if args.smoke else 2048)
            or previous["fisher_sha256"] != fingerprints["1"]["fisher"]
            or previous["rank_sha256"] != fingerprints["1"]["ranks"]):
        raise ValueError("Previous Fisher controls are not compatible with this study")
    if json.loads((prior / "status.json").read_text())["status"] != "complete":
        raise ValueError("Only a successfully completed previous study may supply controls")
    probes = prior / "probes"
    fingerprints["prior_manifest"] = sha256_file(prior / "manifest.json")
    fingerprints["probes"] = sha256_file(probes / "teacher_probes.pt")
    for name in ("palu", "old_recipe"):
        fingerprints[f"dev_{name}"] = sha256_file(prior / "development" / name / "development.json")
    return profiles, fingerprints, probes, seeds


class Jobs:
    def __init__(self, root: Path, repo: Path):
        self.root, self.repo = root, repo
        self.failures: list[str] = []

    def run(self, key: str, command: list[str], expected: list[Path], *, optional=False) -> bool:
        status = self.root / "jobs" / f"{key}.json"
        if (status.is_file() and json.loads(status.read_text()).get("status") == "succeeded"
                and all(path.is_file() for path in expected)):
            print(f"SKIP {key}", flush=True)
            return True
        _save(self.root / "status.json", {"status": "running", "job": key, "failures": self.failures})
        _save(status, {"status": "running", "command": command})
        log = self.root / "logs" / f"{key}.log"
        log.parent.mkdir(exist_ok=True)
        start = time.monotonic()
        print(f"RUN {key}: {log}", flush=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
        with log.open("a") as handle:
            handle.write(f"\n--- {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ---\n")
            handle.flush()
            result = subprocess.run(command, cwd=self.repo, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT, check=False)
        success = result.returncode == 0 and all(path.is_file() for path in expected)
        _save(status, {"status": "succeeded" if success else "failed", "command": command,
                       "returncode": result.returncode, "elapsed_seconds": time.monotonic() - start})
        if not success and not optional:
            self.failures.append(key)
        return success


def run(args: argparse.Namespace) -> None:
    repo = work_root()
    root, prior = args.root.expanduser().resolve(), args.prior.expanduser().resolve()
    profiles, fingerprints, probes, seeds = preflight(args)
    tasks = ("piqa",) if args.smoke else TASKS
    identity = {"model": MODEL, "revision": REVISION, "ratio": 0.7, "seeds": seeds,
                "smoke": args.smoke, "prior": str(prior), "state_root": str(args.state_root.resolve()),
                "recipe": asdict(VARIANTS["old_recipe"]), "tasks": list(tasks),
                "selection": "old-recipe refined allocation vs refined Fisher: mean normalized dev KL <=0.98, "
                             "each group <=1.05, wiki validation NLL <= Fisher+0.01",
                "test_scores_select_models": False, "retain_models": args.retain_models}
    print(json.dumps(identity, indent=2), flush=True)
    if args.dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = ("aftermath_kv.campaign.phi_allocation", "aftermath_kv.research.phi_allocation",
                 "aftermath_kv.research.phi_preservation", "aftermath_kv.training.palu",
                 "aftermath_kv.research.phi_hparam_screen", "aftermath_kv.research.phi_fullrank_precision",
                 "aftermath_kv.research.phi_streaming", "aftermath_kv.runtime.loading", "aftermath_kv.decomposition.palu",
                 "aftermath_kv.research.common", "aftermath_kv.models.modeling_phi3_compressed",
                 "aftermath_kv.evaluation.evaluate")
        manifest = {"config": identity, "inputs": fingerprints, "profiles": profiles,
                    "source_sha256": {file: sha256_file(module_file(file)) for file in files}}
        manifest = json.loads(json.dumps(manifest))
        manifest_path = root / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            previous = json.loads(manifest_path.read_text())
            same_inputs = all(previous[key] == manifest[key] for key in ("config", "inputs", "profiles"))
            if not args.resume_after_code_change or not same_inputs:
                raise ValueError("Code/input provenance changed; use a new root or audit a code-only resume")
            _save(root / "manifest_history" / f"{time.time_ns()}.json", previous)
        _save(manifest_path, manifest)
        if ((root / "status.json").is_file()
                and json.loads((root / "status.json").read_text()).get("status") == "complete"):
            print("Study already complete", flush=True)
            return
        for seed, allocations in profiles.items():
            for name, profile in allocations.items():
                _save(root / "ranks" / f"seed_{seed}" / f"{name}.json", profile)
        jobs = Jobs(root, repo)
        development = {}

        def model_dir(seed, allocation, refined):
            return root / "models" / f"seed_{seed}" / allocation / ("refined" if refined else "palu")

        def pair(seed, allocation, *, score=False):
            base = model_dir(seed, allocation, False)
            for refined in (False, True):
                artifact = model_dir(seed, allocation, refined)
                key = f"seed_{seed}-{allocation}-{'refined' if refined else 'palu'}"
                output = root / "development" / key
                dev_status = root / "jobs" / f"dev-{key}.json"
                if (score and (output / "development.json").is_file() and dev_status.is_file()
                        and json.loads(dev_status.read_text()).get("status") == "succeeded"):
                    development[(allocation, refined)] = json.loads((output / "development.json").read_text())
                    continue
                command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "build",
                           "--calibration-state", str(args.state_root.resolve() / f"seed_{seed}"),
                           "--rank-config", str(root / "ranks" / f"seed_{seed}" / f"{allocation}.json"),
                           "--seed", str(seed), "--output-dir", str(artifact),
                           "--variant", "old_recipe" if refined else "palu",
                           "--samples", "2" if args.smoke else "256",
                           "--sequence-length", "128" if args.smoke else "2048"]
                if refined:
                    command.extend(("--base-artifact", str(base)))
                if args.smoke:
                    command.append("--smoke")
                if not jobs.run(f"build-{key}", command, [artifact / "phi3_attention_state.pt", artifact / "palu_config.json"]):
                    return False
                built = json.loads((artifact / "palu_config.json").read_text())
                expected_steps = (2 if args.smoke else 64) if refined else 0
                if (built["layers"] != profiles[seed][allocation]["layers"]
                        or not math.isclose(built["actual_ratio"], 0.7)
                        or built["decoder_finetune"]["steps"] != expected_steps):
                    jobs.failures.append(f"invalid-build-{key}")
                    return False
                if score:
                    command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "evaluate",
                               "--base-artifact", str(artifact), "--probes", str(probes),
                               "--output-dir", str(output)]
                    if not jobs.run(f"dev-{key}", command, [output / "development.json"]):
                        return False
                    development[(allocation, refined)] = json.loads((output / "development.json").read_text())
            return True

        for refined, name in ((False, "palu"), (True, "old_recipe")):
            development[("fisher", refined)] = json.loads((prior / "development" / name / "development.json").read_text())
        for name in ("uniform", "early_k"):
            pair(1, name, score=True)
        dev_rows = [{"allocation": allocation, "refined": refined, "group": group, **values}
                    for (allocation, refined), groups in development.items() for group, values in groups.items()]
        write_csv(root / "reports/development.csv", dev_rows)
        if jobs.failures or len(development) != 6:
            _save(root / "status.json", {"status": "complete_with_failures", "failures": jobs.failures,
                                        "reason": "Allocation screen incomplete; no scientific winner selected"})
            return
        eligible = []
        control = development[("fisher", True)]
        gate_results = {}
        for name in ("uniform", "early_k"):
            accepted, value = development_gate(development[(name, True)], control)
            gate_results[name] = {"accepted": accepted, "normalized_kl": value}
            if accepted:
                eligible.append((value, name))
        winner = min(eligible)[1] if eligible else None
        if args.smoke:
            winner = "uniform"  # Plumbing override only, never scientific selection.
        decision = {"winner_before_benchmarks": winner, "gates": gate_results,
                    "criterion": identity["selection"], "smoke_only_override": args.smoke,
                    "benchmark_feedback_used": False}
        _save(root / "reports/selection.json", decision)
        rows = []

        def evaluate(seed, allocation, refined):
            if seed == 1 and allocation == "fisher":
                results = prior / "evaluations" / ("old_recipe" if refined else "palu")
            else:
                results = root / "evaluations" / f"seed_{seed}" / allocation / ("refined" if refined else "palu")
            def valid(task):
                path = results / f"results_{task}.json"
                metric, ratio = _metric(path, task)
                if metric is None or ratio is None or abs(float(ratio) - 0.7) > 1e-9:
                    return False
                meta = json.loads(path.read_text()).get("evaluation", {})
                return (meta.get("limit") == (2.0 if args.smoke else None)
                        and meta.get("max_length") == 2048 and meta.get("num_fewshot") == 0)
            if not all(valid(task) for task in tasks):
                if seed == 1 and allocation == "fisher":
                    raise ValueError("Previous Fisher benchmark results are incomplete or incompatible")
                if not pair(seed, allocation):
                    return False
                for task in tasks:
                    if valid(task):
                        continue
                    success = False
                    for batch in (4, 2, 1):
                        key = f"eval-seed_{seed}-{allocation}-{'refined' if refined else 'palu'}-{task}-batch_{batch}"
                        command = [sys.executable, "-m", "aftermath_kv.evaluation.evaluate", "--model_path",
                                   str(model_dir(seed, allocation, refined)), "--model_type", "palu", "--tasks", task,
                                   "--cache_dir", str(Path.home() / ".cache/huggingface/hub"),
                                   "--max_length", "2048", "--batch_size", str(batch), "--num_fewshot", "0",
                                   "--device", "0", "--seed", "1", "--cpu_offload", "--gpu_memory_gib", "24",
                                   "--cpu_memory_gib", "64", "--output_path", str(results)]
                        if args.smoke:
                            command.extend(("--limit", "2"))
                        success = jobs.run(key, command, [results / f"results_{task}.json"], optional=True)
                        if success:
                            if not valid(task):
                                _save(root / "jobs" / f"{key}.json", {
                                    "status": "failed", "command": command, "returncode": 0,
                                    "reason": "invalid or incompatible evaluation metric",
                                })
                                success = False
                            break
                        log = root / "logs" / f"{key}.log"
                        with log.open("rb") as handle:
                            handle.seek(max(0, log.stat().st_size - 65536))
                            tail = handle.read().decode(errors="replace")
                        if "OutOfMemoryError" not in tail and "CUDA out of memory" not in tail:
                            break
                    if not success or not valid(task):
                        jobs.failures.append(f"eval-seed_{seed}-{allocation}-{refined}-{task}")
            values = {task: _metric(results / f"results_{task}.json", task)[0] for task in tasks if valid(task)}
            rows.append({"model": "phi4_14b", "allocation": allocation, "refined": refined,
                         "seed": seed, "requested_ratio": 0.7, "achieved_ratio": 0.7,
                         "result_source": str(results), **values})
            write_csv(root / "reports/method_overview.csv", rows,
                      ["model", "allocation", "refined", "seed", "requested_ratio", "achieved_ratio", "result_source", *tasks])
            return len(values) == len(tasks)

        if winner:
            for seed in seeds:
                for allocation in ("fisher", winner):
                    complete = [evaluate(seed, allocation, refined) for refined in (False, True)]
                    if all(complete) and not args.retain_models:
                        for refined in (False, True):
                            weights = model_dir(seed, allocation, refined) / "phi3_attention_state.pt"
                            if weights.is_file():
                                weights.unlink()
        summary = []
        for allocation in ("fisher", winner) if winner else ():
            for refined in (False, True):
                for task in tasks:
                    values = [row[task] for row in rows if row["allocation"] == allocation
                              and row["refined"] == refined and task in row]
                    if values:
                        summary.append({"allocation": allocation, "refined": refined, "task": task,
                                        "seeds_complete": len(values), "mean": statistics.mean(values),
                                        "sample_std": statistics.stdev(values) if len(values) > 1 else None})
        if summary:
            write_csv(root / "reports/summary.csv", summary)
        paired = []
        cells = {(row["seed"], row["allocation"], row["refined"]): row for row in rows}
        if winner:
            contrasts = (("allocation_after_refinement", winner, True, "fisher", True),
                         ("allocation_before_refinement", winner, False, "fisher", False),
                         ("refinement_on_selected_allocation", winner, True, winner, False))
            for contrast, candidate_allocation, candidate_refined, reference_allocation, reference_refined in contrasts:
                for seed in seeds:
                    candidate = cells.get((seed, candidate_allocation, candidate_refined), {})
                    reference = cells.get((seed, reference_allocation, reference_refined), {})
                    for task in tasks:
                        if task not in candidate or task not in reference:
                            continue
                        ppl = task in {"wikitext2", "c4"}
                        improvement = ((reference[task] - candidate[task]) / reference[task] * 100
                                       if ppl else (candidate[task] - reference[task]) * 100)
                        paired.append({"contrast": contrast, "seed": seed, "task": task,
                                       "candidate": candidate[task], "reference": reference[task],
                                       "improvement": improvement,
                                       "units": "relative PPL reduction (%)" if ppl else "accuracy percentage points"})
        if paired:
            write_csv(root / "reports/paired_deltas.csv", paired)
            paired_summary = []
            for contrast, task in sorted({(row["contrast"], row["task"]) for row in paired}):
                group = [row for row in paired if row["contrast"] == contrast and row["task"] == task]
                values = [row["improvement"] for row in group]
                paired_summary.append({"contrast": contrast, "task": task, "seeds_complete": len(values),
                                       "mean_improvement": statistics.mean(values),
                                       "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                                       "seeds_improved": sum(value > 0 for value in values), "units": group[0]["units"]})
            write_csv(root / "reports/paired_summary.csv", paired_summary)
        _save(root / "reports/conclusion.json", {
            "allocation_winner_on_development": winner, "failures": jobs.failures,
            "confirmation_complete": bool(winner) and len(rows) == len(seeds) * 4 and not jobs.failures,
            "stopping_rule": "No candidate passes development gate: retain current Phi recipe and stop allocation search.",
            "main_plots_or_recipe_changed": False, "test_scores_used_for_selection": False,
        })
        if not jobs.failures and not args.retain_models:
            for allocation in ALLOCATIONS:
                for seed in seeds:
                    for refined in (False, True):
                        weight = model_dir(seed, allocation, refined) / "phi3_attention_state.pt"
                        if weight.is_file():
                            weight.unlink()
        _save(root / "status.json", {"status": "complete_with_failures" if jobs.failures else "complete",
              "selected_allocation": winner, "failures": jobs.failures, "confirmation_rows": len(rows),
              "confirmation_skipped_by_gate": winner is None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/campaigns/phi4-allocation-v1"))
    parser.add_argument("--state-root", type=Path, default=Path("artifacts/campaigns/phi4-tuned-short-v1/state"))
    parser.add_argument("--prior", type=Path, default=Path("artifacts/campaigns/phi4-recovery-v1"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retain-models", action="store_true")
    parser.add_argument("--resume-after-code-change", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        _save(args.root / "last_error.json", {"error": repr(error), "time": time.time()})
        status_path = args.root / "status.json"
        if status_path.is_file():
            previous = json.loads(status_path.read_text())
            if previous.get("status") != "complete":
                _save(status_path, {**previous, "status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
