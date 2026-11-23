"""Bounded seed-1 Phi end-to-end factor-training pilot, no benchmark feedback."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path

import torch

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.campaign.phi_allocation import Jobs, write_csv
from aftermath_kv.paths import module_file, work_root
from aftermath_kv.research.common import TASKS, _metric, _save
from aftermath_kv.research.phi_grouping import expanded_gate, macro_scores
from aftermath_kv.research.phi_preservation import MODEL, REVISION


def run(args: argparse.Namespace) -> None:
    repo = work_root()
    root = args.root.resolve()
    prior = args.prior.resolve()
    state = args.state.resolve()
    tokens = prior / "tokens/seed_1/wiki_c4.pt"
    ranks = prior / "ranks/seed_1/g5.json"
    probes = prior / "probes"
    if json.loads((prior / "status.json").read_text())["status"] != "complete":
        raise ValueError("Require completed, compatible grouping controls")
    profile = json.loads(ranks.read_text())
    fisher = json.loads((state / "fisher.json").read_text())
    if (fisher["model"], fisher["revision"], fisher["seed"], fisher["nsamples"], fisher["seqlen"]) != (
            MODEL, REVISION, 1, 256, 1024):
        raise ValueError("Cached whitening/Fisher calibration does not match the pilot")
    if len(profile["layers"]) != 40 or abs(profile["actual_ratio"] - .7) > 1e-9:
        raise ValueError("Pilot requires fixed Phi-4 ratio-0.7 grouping-5 ranks")
    manifest = {"study": "phi-joint-distillation-v1", "model": MODEL, "revision": REVISION,
                "seed": 1, "ratio": .7, "group_size": 5, "steps": 2 if args.smoke else 64,
                "checkpoints": [2] if args.smoke else [16, 64], "joint_lr": 1e-6,
                "local_lrs": {"local": 1e-5, "local_lr1e6": 1e-6},
                "effective_batch": 4, "microbatch": 1, "training_mix": "3 text:1 authored instruction",
                "trainable": "all decoder layers K-down/up V-down folded-O; all native weights frozen",
                "objective": "full vocabulary KL, temperature 1, no CE or decoder auxiliary loss",
                "matched": "same initialization, examples, order, per-layer updates, AMP; local controls at joint LR and original LR; wall-clock/FLOPs not assumed equal",
                "smoke": args.smoke, "benchmark_selection": False,
                "retain_models": args.retain_models,
                "gate": "2% macro-KL improvement vs current AfterMath and BOTH matched local LRs; each macro <=1.05; NLL +.01; topic <=1.15",
                "inputs": {"tokens": sha256_file(tokens), "ranks": sha256_file(ranks),
                           "probes": sha256_file(probes / "teacher_probes.pt"),
                           "current_recipe": sha256_file(prior / "development/g5_old/development.json"),
                           "prior_manifest": sha256_file(prior / "manifest.json")},
                "source": {name: sha256_file(module_file(name)) for name in (
                    "aftermath_kv.research.phi_joint_distill", "aftermath_kv.campaign.phi_joint_distill",
                    "aftermath_kv.research.phi_preservation", "aftermath_kv.research.phi_hparam_screen",
                    "aftermath_kv.training.palu", "aftermath_kv.models.modeling_phi3_compressed",
                    "aftermath_kv.research.phi_streaming", "aftermath_kv.research.phi_fullrank_precision",
                    "aftermath_kv.decomposition.palu", "aftermath_kv.runtime.loading", "aftermath_kv.models.attention",
                    "aftermath_kv.training.losses", "aftermath_kv.evaluation.evaluate")}}
    print(json.dumps(manifest, indent=2), flush=True)
    if args.dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Source or settings changed: use a new root, not a silent mixed-code resume")
        _save(path, manifest)
        if ((root / "status.json").is_file()
                and json.loads((root / "status.json").read_text()).get("status") == "complete"):
            return
        jobs = Jobs(root, repo)

        def job(name, command, expected):
            if any(sha256_file(module_file(file)) != digest for file, digest in manifest["source"].items()):
                raise RuntimeError("Experiment source changed during the run; stop instead of mixing implementations")
            if not jobs.run(name, command, expected):
                raise RuntimeError(f"Pilot stopped at {name}; completed jobs and optimizer states retained")

        base = root / "models/palu"
        init_tokens = root / "initialization_tokens.pt"
        if not init_tokens.exists():
            torch.save(torch.load(tokens, weights_only=True)[:2, :128].clone(), init_tokens)
        # No fitting here: covariance/ranks are the original complete calibration.
        # Two input windows merely let the existing layerwise constructor run.
        job("base", [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "build",
            "--calibration-state", str(state), "--rank-config", str(ranks), "--variant", "palu",
            "--update-tokens", str(init_tokens), "--samples", "2", "--sequence-length", "128",
            "--output-dir", str(base)], [base / "phi3_attention_state.pt"])
        module = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_joint_distill"]
        command = [*module, "prepare", "--root", str(root), "--tokens", str(tokens)]
        if args.smoke:
            command.append("--smoke")
        job("prepare", command, [root / "data/manifest.json", root / "data/teacher_hidden.pt"])

        def train(kind, steps, *, case_name=None, learning_rate=None):
            command = [*module, "train", "--root", str(root), "--base", str(base), "--kind", kind,
                       "--total-steps", str(manifest["steps"]), "--until-step", str(steps),
                       "--learning-rate", str(learning_rate or manifest["joint_lr"])]
            name = case_name or kind
            command.extend(("--case-name", name))
            job(f"train-{name}-{steps}", command, [root / "models" / name / "phi3_attention_state.pt"])

        def score(name, model):
            output = root / "development" / name
            job(f"dev-{name}", [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "evaluate",
                "--base-artifact", str(model), "--probes", str(probes), "--output-dir", str(output)],
                [output / "development.json"])
            return json.loads((output / "development.json").read_text())

        development = {"palu": score("palu", base),
                       "current_recipe": json.loads((prior / "development/g5_old/development.json").read_text())}
        local_controls = {}
        for name, lr in manifest["local_lrs"].items():
            train("local", manifest["steps"], case_name=name, learning_rate=lr)
            label = "matched_" + name
            development[label] = score(label, root / "models" / name)
            local_controls[label] = root / "models" / name
            # Local per-layer restart files are redundant after successful export.
            for index in range(40):
                (root / "models" / name / f"layer_{index}.pt").unlink(missing_ok=True)
        candidates = []
        for steps in manifest["checkpoints"]:
            name = f"joint_{steps}"
            train("joint", steps)
            snapshot = root / "models" / name
            if not snapshot.exists():
                snapshot.mkdir()
                for file in (root / "models/joint").iterdir():
                    if file.name == "phi3_attention_state.pt":
                        os.link(file, snapshot / file.name)
                    elif file.is_file():
                        shutil.copy2(file, snapshot / file.name)
            development[name] = score(name, snapshot)
            passes = [expanded_gate(development[name], development[control])
                      for control in (*local_controls, "current_recipe")]
            if all(result[0] for result in passes):
                candidates.append((passes[0][1], name))
            rows = []
            for case, scores in development.items():
                macros = macro_scores(scores)
                rows.append({"case": case, "wiki_kl": macros["wiki_validation"]["kl"],
                             "instruction_kl": macros["instruction_continuations"]["kl"],
                             "wiki_nll": scores["wiki_validation"]["nll"]})
            write_csv(root / "reports/development.csv", rows)
        winner = min(candidates)[1] if candidates else None
        _save(root / "reports/selection.json", {"winner": winner, "candidates": candidates,
              "smoke_only": args.smoke, "benchmark_feedback_used": False,
              "note": "Seed-1 bounded pilot; even a passing result needs independent-seed confirmation"})
        if winner and not args.smoke:
            rows = []
            best_local = min(local_controls, key=lambda name: expanded_gate(
                development[name], development["current_recipe"])[1])
            for case, model in (("palu", base), (best_local, local_controls[best_local]),
                                (winner, root / "models" / winner)):
                output = root / "evaluations" / case
                values = {"case": case, "seed": 1, "ratio": .7}
                for task in TASKS:
                    file = output / f"results_{task}.json"
                    success = False
                    for batch in (2, 1):
                        command = [sys.executable, "-m", "aftermath_kv.evaluation.evaluate", "--model_path", str(model),
                            "--model_type", "palu", "--tasks", task, "--max_length", "2048", "--seed", "1",
                            "--batch_size", str(batch), "--num_fewshot", "0", "--device", "0", "--cpu_offload",
                            "--gpu_memory_gib", "24", "--cpu_memory_gib", "64", "--output_path", str(output)]
                        key = f"eval-{case}-{task}-b{batch}"
                        if jobs.run(key, command, [file], optional=True):
                            value, ratio = _metric(file, task)
                            if value is not None and ratio is not None and abs(ratio-.7) < 1e-9:
                                values[task] = value
                                success = True
                                break
                        if "out of memory" not in (root / "logs" / f"{key}.log").read_text().lower():
                            break
                    if not success:
                        jobs.failures.append(f"eval-{case}-{task}")
                rows.append(values)
                write_csv(root / "reports/method_overview.csv", rows,
                          ["case", "seed", "ratio", *TASKS])
        if not jobs.failures:
            # These are solely this pilot's generated Adam generations, never
            # calibration, user checkpoints or the original model cache.
            if (root / "optimizer").exists():
                shutil.rmtree(root / "optimizer")
            if not args.retain_models:
                for name in ("palu", *manifest["local_lrs"], "joint", *[f"joint_{s}" for s in manifest["checkpoints"]]):
                    (root / "models" / name / "phi3_attention_state.pt").unlink(missing_ok=True)
        _save(root / "status.json", {"status": "complete_with_failures" if jobs.failures else "complete",
              "winner": winner, "failures": jobs.failures, "benchmarks_skipped": not winner or args.smoke})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/campaigns/phi4-joint-distill-v1"))
    parser.add_argument("--prior", type=Path, default=Path("artifacts/campaigns/phi4-headgroups-v1"))
    parser.add_argument("--state", type=Path, default=Path("artifacts/campaigns/phi4-tuned-short-v1/state/seed_1"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retain-models", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        _save(args.root / "status.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
