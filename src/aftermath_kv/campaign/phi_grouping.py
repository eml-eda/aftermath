"""Adaptive Phi grouping, data/scope ablations and conditional block/tail-KL pilots."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.campaign.phi_allocation import Jobs, preflight, write_csv
from aftermath_kv.paths import module_file, work_root
from aftermath_kv.research.common import TASKS, _metric, _save
from aftermath_kv.research.phi_grouping import (
    development_prompts,
    expanded_gate,
    grouping_profile,
    macro_scores,
)
from aftermath_kv.research.phi_preservation import MODEL, REVISION


@dataclass(frozen=True)
class Case:
    group: int
    kind: str = "old"

    @property
    def name(self):
        return f"g{self.group}_{self.kind}"


def prepare_probes(root, source, jobs, smoke):
    probes = root / "probes"
    probes.mkdir(exist_ok=True)
    if source:
        meta = json.loads((source / "probe_manifest.json").read_text())
        if meta.get("model") != MODEL or meta.get("revision") != REVISION:
            raise ValueError("Smoke source probes must match the pinned Phi teacher")
        # Preserve whole cases and their native reference NLLs; never truncate
        # cached teacher scores, which would invalidate the NLL denominators.
        if ((probes / "teacher_probes.pt").is_file() and (probes / "probe_manifest.json").is_file()
                and json.loads((probes / "probe_manifest.json").read_text()).get("source_sha256")
                == sha256_file(source / "teacher_probes.pt")):
            return probes
        cases = torch.load(source / "teacher_probes.pt", map_location="cpu", weights_only=True)
        if not smoke:
            raise ValueError("External probe subsetting is allowed only for plumbing smoke tests")
        selected, counts = [], {}
        for case in cases:
            group = case["group"]
            limit = 2 if group == "wiki_validation" else 1
            if counts.get(group, 0) < limit:
                selected.append(case)
                counts[group] = counts.get(group, 0) + 1
        macro_scores({group: {"kl": 1, "nll": 1, "top1_agreement": 1} for group in counts})
        torch.save(selected, probes / "teacher_probes.pt")
        _save(probes / "probe_manifest.json", {"smoke": True, "source": str(source),
              "source_sha256": sha256_file(source / "teacher_probes.pt"), "counts": counts})
    elif not (probes / "teacher_probes.pt").is_file():
        (probes / "prompts.json").write_text(json.dumps(development_prompts(), indent=2) + "\n")
        command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "prepare",
                   "--output-dir", str(probes), "--prompts-file", str(probes / "prompts.json"),
                   "--validation-samples", "32"]
        if smoke:
            command.append("--smoke")
        if not jobs.run("prepare-probes", command, [probes / "teacher_probes.pt", probes / "probe_manifest.json"]):
            raise RuntimeError("Native development probes failed")
    cases = torch.load(probes / "teacher_probes.pt", map_location="cpu", weights_only=True)
    meta = json.loads((probes / "probe_manifest.json").read_text())
    if not smoke and (meta.get("model") != MODEL or meta.get("revision") != REVISION
                      or meta.get("instruction_prompts") != development_prompts()):
        raise ValueError("Cached probes disagree with the frozen teacher/development definition")
    counts = {}
    for case in cases:
        counts[case["group"]] = counts.get(case["group"], 0) + 1
    expected = 2 if smoke else 32
    if counts.get("wiki_validation") != expected or len(counts) != 9:
        raise ValueError(f"Unexpected development coverage: {counts}")
    if not smoke and any(count != 16 for name, count in counts.items() if name.startswith("instruction_")):
        raise ValueError("Every instruction topic must have 16 held-out prompts")
    return probes


def run(args):
    repo = work_root()
    root = args.root.expanduser().resolve()
    cached_profiles, fingerprints, _, seeds = preflight(args)
    profiles = {seed: {group: grouping_profile(cached_profiles[seed]["fisher"], group)
                       for group in (1, 2, 5)} for seed in seeds}
    identity = {"study": "phi-headgroups-data-scope-block-tail-kl-v1", "smoke": args.smoke,
                "seeds": seeds, "ratio": 0.7, "groups": [1, 2, 5], "rank_block": 1,
                "update": [2, 128] if args.smoke else [256, 2048],
                "validation": "32 Wiki validation windows and 128 authored prompts in 8 topics",
                "stages": ["head_grouping", "wiki_c4_and_scopes", "conditional_block2_and_tail_kl", "gated_3_seed_confirmation"],
                "gate": "mean macro KL <=0.98, each macro <=1.05, Wiki NLL <=control+0.01, each topic KL <=1.15",
                "selection_uses_benchmark_scores": False, "retain_models": args.retain_models}
    print(json.dumps(identity, indent=2), flush=True)
    if args.dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = Jobs(root, repo)
        probes = prepare_probes(root, args.probes_from, jobs, args.smoke)
        files = ("aftermath_kv.campaign.phi_grouping", "aftermath_kv.research.phi_grouping",
                 "aftermath_kv.research.phi_block_refine", "aftermath_kv.research.phi_preservation",
                 "aftermath_kv.training.palu", "aftermath_kv.research.phi_hparam_screen",
                 "aftermath_kv.research.phi_streaming", "aftermath_kv.research.phi_fullrank_precision",
                 "aftermath_kv.runtime.loading", "aftermath_kv.decomposition.palu", "aftermath_kv.evaluation.evaluate",
                 "aftermath_kv.models.modeling_phi3_compressed", "aftermath_kv.campaign.phi_allocation")
        manifest = json.loads(json.dumps({"config": identity, "calibration": fingerprints,
                   "profiles": profiles, "probes_sha256": sha256_file(probes / "teacher_probes.pt"),
                   "source_sha256": {file: sha256_file(module_file(file)) for file in files}}))
        path = root / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            previous = json.loads(path.read_text())
            same_inputs = all(previous[key] == manifest[key] for key in ("config", "calibration", "profiles", "probes_sha256"))
            if not args.resume_after_code_change or not same_inputs:
                raise ValueError("Study provenance changed; use a new root or audit a code-only resume")
            _save(root / "manifest_history" / f"{time.time_ns()}.json", previous)
        _save(path, manifest)
        if (root / "status.json").is_file() and json.loads((root / "status.json").read_text()).get("status") == "complete":
            return
        for seed in seeds:
            for group in (1, 2, 5):
                _save(root / "ranks" / f"seed_{seed}" / f"g{group}.json", profiles[seed][group])

        def tokens(seed, mixture=False):
            directory = root / "tokens" / f"seed_{seed}"
            file = directory / ("wiki_c4.pt" if mixture else "wiki.pt")
            if file.is_file() and (directory / "tokens_manifest.json").is_file():
                meta = json.loads((directory / "tokens_manifest.json").read_text())
                expected_hash = meta.get("mixture_sha256" if mixture else "wiki_sha256")
                if expected_hash is not None and sha256_file(file) != expected_hash:
                    raise ValueError("Update token cache checksum changed")
                if expected_hash is not None:
                    return file
            command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_grouping", "--output-dir", str(directory),
                       "--seed", str(seed), "--samples", "2" if args.smoke else "256",
                       "--sequence-length", "128" if args.smoke else "2048"]
            if mixture:
                command.append("--mixture")
            if not jobs.run(f"tokens-seed_{seed}-{'mixed' if mixture else 'wiki'}", command,
                            [file, directory / "tokens_manifest.json"]):
                return None
            return file

        def artifact(seed, case):
            return root / "models" / f"seed_{seed}" / case.name

        def build(seed, case):
            output = artifact(seed, case)
            state = output / "phi3_attention_state.pt"
            rank_path = root / "ranks" / f"seed_{seed}" / f"g{case.group}.json"
            status = root / "jobs" / f"build-seed_{seed}-{case.name}.json"
            if state.is_file() and status.is_file() and json.loads(status.read_text()).get("status") == "succeeded":
                return True
            base = Case(case.group, "palu")
            if case.kind != "palu" and not build(seed, base):
                return False
            if case.kind == "block2_kl" and not build(seed, Case(case.group, "block2")):
                return False
            data = tokens(seed, case.kind == "wiki_c4")
            if data is None:
                return False
            if case.kind.startswith("block2"):
                command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_block_refine",
                           "--rank-config", str(rank_path), "--base-artifact", str(artifact(seed, base)),
                           "--update-tokens", str(data), "--seed", str(seed), "--output-dir", str(output)]
                if case.kind == "block2_kl":
                    command.extend(("--kl-weight", "0.1", "--prefix-artifact", str(artifact(seed, Case(case.group, "block2")))))
            else:
                command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "build",
                           "--rank-config", str(rank_path), "--calibration-state", str(args.state_root.resolve() / f"seed_{seed}"),
                           "--seed", str(seed), "--output-dir", str(output), "--update-tokens", str(data),
                           "--samples", "2" if args.smoke else "256", "--sequence-length", "128" if args.smoke else "2048",
                           "--variant", "palu" if case.kind == "palu" else "old_recipe"]
                if case.kind != "palu":
                    command.extend(("--base-artifact", str(artifact(seed, base))))
                if case.kind in {"key", "encoders"}:
                    command.extend(("--train-scope", case.kind))
            if args.smoke:
                command.append("--smoke")
            if not jobs.run(f"build-seed_{seed}-{case.name}", command, [state, output / "palu_config.json"]):
                return False
            built = json.loads((output / "palu_config.json").read_text())
            if built["layers"] != profiles[seed][case.group]["layers"] or not math.isclose(built["actual_ratio"], 0.7):
                jobs.failures.append(f"invalid-ranks-seed_{seed}-{case.name}")
                return False
            _save(output / "experiment_case.json", {"case": asdict(case), "seed": seed,
                  "update_tokens_sha256": sha256_file(data), "cache_dimensions": 71680})
            return True

        development = {}

        def score(case):
            output = root / "development" / case.name
            metric_file = output / "development.json"
            status = root / "jobs" / f"dev-{case.name}.json"
            if not (metric_file.is_file() and status.is_file() and json.loads(status.read_text()).get("status") == "succeeded"):
                if not build(1, case):
                    return False
                command = [sys.executable, "-u", "-m", "aftermath_kv.research.phi_preservation", "evaluate",
                           "--base-artifact", str(artifact(1, case)), "--probes", str(probes), "--output-dir", str(output)]
                if not jobs.run(f"dev-{case.name}", command, [metric_file]):
                    return False
            development[case] = json.loads(metric_file.read_text())
            macro_scores(development[case])
            rows = [{"case": trial.name, "group_size": trial.group, "kind": trial.kind, "topic": topic, **values}
                    for trial, scores in development.items() for topic, values in scores.items()]
            write_csv(root / "reports/development.csv", rows)
            return True

        groups = (5, 1) if args.smoke else (5, 1, 2)
        for group in groups:
            for kind in ("palu", "old"):
                score(Case(group, kind))
        control = Case(5)
        if control not in development:
            _save(root / "status.json", {"status": "complete_with_failures", "failures": jobs.failures,
                                         "reason": "Head grouping screen incomplete; no winner promoted"})
            return
        def normalized(case):
            return expanded_gate(development[case], development[control])[1]
        admissible_groups = [control] + [Case(group) for group in groups if group != 5
                                        and Case(group) in development
                                        and expanded_gate(development[Case(group)], development[control])[0]]
        selected_group = min(admissible_groups, key=normalized).group
        _save(root / "reports/head_grouping.json", {"selected_group_on_development": selected_group,
              "scores": {case.name: {"normalized_macro_kl": normalized(case),
                        "passes_gate": expanded_gate(values, development[control])[0]}
                         for case, values in development.items()}, "benchmark_feedback_used": False})
        # Independent interventions: never combine a new corpus and scope in a
        # single trial before their individual contribution is established.
        for kind in (("key",) if args.smoke else ("wiki_c4", "key", "encoders")):
            score(Case(selected_group, kind))
        def eligible():
            return sorted((normalized(case), case.name, case) for case, scores in development.items()
                          if case != control and expanded_gate(scores, development[control])[0])
        if args.smoke or not eligible():
            score(Case(selected_group, "block2"))
            score(Case(selected_group, "block2_kl"))
        finalists = eligible()
        winner = finalists[0][2] if finalists else None
        if args.smoke:
            winner = Case(1)  # Test plumbing; not a scientific decision.
        _save(root / "reports/selection.json", {"winner": asdict(winner) if winner else None,
              "gate": identity["gate"], "ranked_candidates": [{"case": case.name, "normalized_macro_kl": value}
              for value, _, case in finalists], "smoke_only_override": args.smoke,
              "benchmark_feedback_used": False, "failures": jobs.failures})
        # If a direction failed, do not describe an incomplete adaptive screen
        # as evidence that all alternatives lost, or select an untested winner.
        if jobs.failures and winner is None:
            _save(root / "status.json", {"status": "complete_with_failures", "failures": jobs.failures})
            return
        rows = []
        tasks = ("piqa",) if args.smoke else TASKS
        confirmation = []
        if winner:
            cases = [control, Case(winner.group, "palu"), Case(winner.group), winner]
            if winner.kind == "block2_kl":
                cases.append(Case(winner.group, "block2"))
            confirmation = list(dict.fromkeys(cases))
        for seed in seeds if winner else ():
            for case in confirmation:
                results = root / "evaluations" / f"seed_{seed}" / case.name
                def valid(task, results=results):
                    path = results / f"results_{task}.json"
                    value, ratio = _metric(path, task)
                    if value is None or ratio is None or abs(float(ratio) - 0.7) > 1e-9:
                        return False
                    metadata = json.loads(path.read_text()).get("evaluation", {})
                    return (metadata.get("limit") == (2.0 if args.smoke else None)
                            and metadata.get("max_length") == 2048 and metadata.get("num_fewshot") == 0)
                if not all(valid(task) for task in tasks):
                    if not build(seed, case):
                        continue
                    for task in tasks:
                        if valid(task):
                            continue
                        success = False
                        for batch in (4, 2, 1):
                            key = f"eval-seed_{seed}-{case.name}-{task}-batch_{batch}"
                            command = [sys.executable, "-m", "aftermath_kv.evaluation.evaluate", "--model_path", str(artifact(seed, case)),
                                       "--model_type", "palu", "--tasks", task, "--cache_dir", str(Path.home() / ".cache/huggingface/hub"),
                                       "--max_length", "2048", "--batch_size", str(batch), "--num_fewshot", "0", "--seed", "1",
                                       "--device", "0", "--cpu_offload", "--gpu_memory_gib", "24", "--cpu_memory_gib", "64",
                                       "--output_path", str(results)]
                            if args.smoke:
                                command.extend(("--limit", "2"))
                            success = jobs.run(key, command, [results / f"results_{task}.json"], optional=True)
                            if success:
                                if not valid(task):
                                    _save(root / "jobs" / f"{key}.json", {"status": "failed", "reason": "invalid evaluation metadata or metric"})
                                    success = False
                                break
                            log = root / "logs" / f"{key}.log"
                            with log.open("rb") as handle:
                                handle.seek(max(0, log.stat().st_size - 65536))
                                tail = handle.read().decode(errors="replace")
                            if "OutOfMemoryError" not in tail and "CUDA out of memory" not in tail:
                                break
                        if not success:
                            jobs.failures.append(key)
                values = {task: _metric(results / f"results_{task}.json", task)[0] for task in tasks if valid(task)}
                rows.append({"model": "phi4_14b", "case": case.name, "group_size": case.group,
                             "kind": case.kind, "seed": seed, "requested_ratio": 0.7, "achieved_ratio": 0.7, **values})
                write_csv(root / "reports/method_overview.csv", rows,
                          ["model", "case", "group_size", "kind", "seed", "requested_ratio", "achieved_ratio", *tasks])
            if seed != 1 and not jobs.failures and not args.retain_models:
                for file in (root / "models" / f"seed_{seed}").glob("*/phi3_attention_state.pt"):
                    file.unlink()
        paired = []
        for case in confirmation:
            if case == control:
                continue
            for task in tasks:
                deltas = []
                for seed in seeds:
                    old = next((row for row in rows if row["case"] == control.name and row["seed"] == seed), {})
                    new = next((row for row in rows if row["case"] == case.name and row["seed"] == seed), {})
                    if task in old and task in new:
                        deltas.append((old[task] - new[task]) / old[task] * 100 if task in {"wikitext2", "c4"}
                                      else (new[task] - old[task]) * 100)
                if deltas:
                    paired.append({"case": case.name, "task": task, "seeds_complete": len(deltas),
                                   "mean_improvement": statistics.mean(deltas),
                                   "sample_std": statistics.stdev(deltas) if len(deltas) > 1 else None,
                                   "seeds_improved": sum(value > 0 for value in deltas),
                                   "units": "relative PPL reduction (%)" if task in {"wikitext2", "c4"} else "accuracy percentage points"})
        if paired:
            write_csv(root / "reports/paired_summary.csv", paired)
        if not jobs.failures and not args.retain_models:
            for file in (root / "models").glob("seed_*/*/phi3_attention_state.pt"):
                file.unlink()
        _save(root / "reports/conclusion.json", {"selected_case": asdict(winner) if winner else None,
              "confirmation_complete": bool(winner) and len(rows) == len(seeds)*len(confirmation) and not jobs.failures,
              "no_winner": winner is None, "failures": jobs.failures, "main_recipe_or_plots_changed": False,
              "tail_kl_scope": "last two layers only; not whole-model end-to-end distillation",
              "benchmark_feedback_used_for_selection": False})
        _save(root / "status.json", {"status": "complete_with_failures" if jobs.failures else "complete",
              "selected_case": winner.name if winner else None, "confirmation_rows": len(rows),
              "failures": jobs.failures, "confirmation_skipped_by_gate": winner is None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/campaigns/phi4-headgroups-v1"))
    parser.add_argument("--state-root", type=Path, default=Path("artifacts/campaigns/phi4-tuned-short-v1/state"))
    parser.add_argument("--prior", type=Path, default=Path("artifacts/campaigns/phi4-recovery-v1"))
    parser.add_argument("--probes-from", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retain-models", action="store_true")
    parser.add_argument("--resume-after-code-change", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        _save(args.root / "last_error.json", {"error": repr(error)})
        _save(args.root / "status.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
