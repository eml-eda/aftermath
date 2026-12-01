"""Portable, resumable paper recipes; no machine names or bundled results."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from aftermath_kv import methods as _methods  # noqa: F401
from aftermath_kv.artifacts import sha256_file
from aftermath_kv.campaign.cache_composition import toml_text
from aftermath_kv.campaign.short_benchmarks import _model_weights
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.environment import get_env
from aftermath_kv.evaluation.metrics import short_metric
from aftermath_kv.paths import config_path, python_command
from aftermath_kv.pipeline import create_context

SHORT_TASKS = ("hellaswag", "mmlu", "piqa", "wikitext2", "c4")
METHODS = ("baseline", "palu", "recalkv", "aftermath", "eigen")
DEFAULT_METHODS = METHODS


@dataclass(frozen=True)
class Job:
    key: str
    config: ExperimentConfig
    stage: str
    dependencies: tuple[str, ...]
    ratio: float | None = None
    evaluation_dtype: str | None = None


def _plan_one(profile: Path, root: Path, methods: tuple[str, ...], *,
              seed: int | None = None, ratios=None, tasks=SHORT_TASKS) -> list[Job]:
    """Preserve archived short-benchmark settings, including the PALU parent."""
    raw = tomllib.loads(profile.read_text())
    recipe = raw["paper"]
    base = ExperimentConfig.from_toml(profile.parent / recipe["model_config"])
    root = root.expanduser().resolve()
    ratios = tuple(recipe["ratios"] if ratios is None else ratios)
    if not ratios or any(not 0 < r <= 1 for r in ratios) or len(set(ratios)) != len(ratios):
        raise ValueError("Ratios must be distinct retained-cache fractions in (0, 1]")
    if not methods or set(methods) - set(METHODS):
        raise ValueError(f"Supported short-recipe methods: {METHODS}")
    name, seed = recipe["model"], int(recipe["seed"] if seed is None else seed)
    jobs = []
    def evaluation_jobs(key, config, dependencies, ratio=None):
        if not recipe.get("evaluate", True):
            return
        groups = {}
        for task in tasks:
            dtype = raw.get("evaluation", {}).get(f"{task}_dtype", config.model.dtype)
            for override in raw.get("evaluation", {}).get("overrides", []):
                if (override["method"] == label and override["ratio"] == ratio
                        and task in override["tasks"]):
                    dtype = override["dtype"]
            if dtype not in {"float16", "bfloat16", "float32"}:
                raise ValueError(f"Invalid evaluation precision: {dtype}")
            groups.setdefault(dtype, []).append(task)
        for dtype, selected_tasks in groups.items():
            suffix = "" if len(groups) == 1 else f"-{dtype}"
            selected = replace(config, evaluation=replace(config.evaluation, tasks=tuple(selected_tasks)))
            jobs.append(Job(key + "-evaluate" + suffix, selected, "evaluate", dependencies, ratio, dtype))
    needed = set(methods) | ({"palu"} if "aftermath" in methods else set())
    for label in METHODS:
        if label not in needed:
            continue
        method = "palu" if label == "aftermath" else label
        options = dict(base.options_for(method))
        options.update(target_kv_ratios=list(ratios))
        if method in {"palu", "recalkv"}:
            options.update(search="fisher_uniform", head_group_size=recipe["head_group_size"],
                           rank_block_size=8)
        if method == "eigen":
            options["selection"] = "decoder_output"
        if label == "aftermath":
            options.update(raw["refinement"])
            options.update(decoder_finetune=True,
                           shared_state_dir=str(root / "experiments" / f"{name}-seed_{seed}-palu" / "palu/state"))
        cfg = replace(base, name=f"{name}-seed_{seed}-{label}", seed=seed,
                      output_root=root / "experiments", methods=(method,), method_options={method: options},
                      evaluation=replace(base.evaluation, tasks=tuple(tasks), max_length=2048,
                                         batch_size=1, num_fewshot=0, limit=None))
        key = f"{name}-seed_{seed}-{label}"
        if label == "baseline":
            evaluation_jobs(key, cfg, ())
            continue
        if label not in {"aftermath"}:
            jobs.append(Job(key + "-fit", cfg, "fit", ()))
        for ratio in ratios:
            selected = replace(cfg, method_options={method: {**options, "target_kv_ratios": [ratio]}})
            parent = f"{name}-seed_{seed}-palu" if label == "aftermath" else key
            selection_key = f"{parent}-{ratio}-select"
            if label not in {"aftermath", "eigen"}:
                jobs.append(Job(selection_key, selected, "select", (key + "-fit",), ratio))
            if label == "eigen":
                selection_key = key + "-fit"
            if label in methods:
                build_key = f"{key}-{ratio}-build"
                jobs.append(Job(build_key, selected, "build", (selection_key,), ratio))
                evaluation_jobs(f"{key}-{ratio}", selected, (build_key,), ratio)
    return jobs


def make_plan(profile: Path, root: Path, methods: tuple[str, ...] = DEFAULT_METHODS) -> list[Job]:
    """Main seed plus only the additional seed/task cells actually in the paper."""
    jobs = _plan_one(profile, root, methods)
    extra = tomllib.loads(profile.read_text()).get("additional_seeds", {})
    for seed in extra.get("seeds", []):
        selected = tuple(m for m in methods if m in extra["methods"])
        if selected:
            jobs += _plan_one(profile, root, selected, seed=seed,
                              ratios=extra["ratios"], tasks=extra["tasks"])
    if len({job.key for job in jobs}) != len(jobs):
        raise ValueError("Repeated paper job; check additional seeds")
    return jobs


def evaluation_protocols(plan: list[Job]) -> dict[str, str]:
    """Explicit per-cell precision, including the documented 32B exceptions."""
    return {f"{job.config.name}/{job.ratio if job.ratio is not None else 'baseline'}/{task}":
            job.evaluation_dtype or job.config.model.dtype
            for job in plan if job.stage == "evaluate" for task in job.config.evaluation.tasks}


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _source_identity() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _input_identity() -> dict:
    """Freeze external data choices, including file contents rather than paths alone."""
    identity = {key: get_env(key) for key in (
        "AFTERMATH_WIKITEXT_REVISION", "AFTERMATH_C4_REVISION", "AFTERMATH_C4_VALIDATION_ARROW",
    )}
    for variable in ("AFTERMATH_PPL_INPUTS", "AFTERMATH_C4_VALIDATION_ARROW"):
        if get_env(variable):
            path = Path(get_env(variable)).expanduser().resolve()
            identity[variable] = {"path": str(path), "sha256": sha256_file(path)}
    if get_env("DATA_DIR"):
        root = Path(get_env("DATA_DIR")).expanduser().resolve()
        manifest = root / "data_manifest.json"
        for record in json.loads(manifest.read_text())["records"]:
            path = (root / record["file"]).resolve()
            if not path.is_relative_to(root) or sha256_file(path) != record["sha256"]:
                raise ValueError("Prepared data file is outside its root or failed its checksum")
        identity["AFTERMATH_DATA_DIR"] = {"path": str(root), "sha256": sha256_file(manifest)}
    return identity


def _outputs(job: Job) -> list[Path]:
    try:
        return _validated_outputs(job)
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _validated_outputs(job: Job) -> list[Path]:
    context = create_context(job.config, job.config.methods[0])
    state = context.paths.state
    method = job.config.methods[0]
    if job.stage == "fit":
        if method in {"palu", "recalkv"}:
            fisher = state / "fisher.json"
            if not fisher.is_file():
                return []
            # Count expected layers from the recorded Fisher profile, not directory
            # presence alone. The model loader also checks complete checkpoints.
            count = len(json.loads(fisher.read_text())["layers"])
            paths = [fisher, *(state / "covariance" / f"layer_{i}.pt" for i in range(count))]
            if not count:
                return []
            if method == "recalkv":
                paths += [state / "update_covariance/manifest.json",
                          *(state / "update_covariance" / f"layer_{i}.pt" for i in range(count))]
            return paths
        # Eigen decoder-budget selection does its work in build; fit/select are
        # explicit no-ops in that adapter and need no invented output files.
        return [job.config.source_path] if job.config.source_path else []
    if job.stage == "select":
        if method in {"palu", "recalkv"}:
            return [state / f"palu_config_target_{job.ratio}.json"]
        return [job.config.source_path] if job.config.source_path else []
    model = context.paths.models / f"target_kv_ratio_{job.ratio}"
    if job.stage == "build":
        return sorted(p for p in model.iterdir() if p.is_file()) if _model_weights(model) else []
    result = context.paths.results if method == "baseline" else context.paths.results / model.name
    paths = [result / f"results_{task}.json" for task in job.config.evaluation.tasks]
    for path, task in zip(paths, job.config.evaluation.tasks, strict=True):
        if not path.is_file():
            return []
        payload = json.loads(path.read_text())
        score = short_metric(payload, task)
        if score is None or not math.isfinite(float(score)):
            return []
    return paths


def run_short(profile: Path, root: Path, *, methods: tuple[str, ...] = DEFAULT_METHODS,
              dry_run: bool = False) -> None:
    root = root.expanduser().resolve()
    plan = make_plan(profile, root, methods)
    if dry_run:
        print(json.dumps({"profile": str(profile), "root": str(root), "jobs": [
            {"key": job.key, "stage": job.stage, "depends_on": job.dependencies,
             "config": job.config.to_dict()} for job in plan]}, indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"source": _source_identity(), "profile_sha256": sha256_file(profile),
                    "methods": list(methods), "data": _input_identity(),
                    "resolved_configs": {job.key: job.config.to_dict() for job in plan},
                    "evaluation_protocols": evaluation_protocols(plan)}
        manifest = root / "reproduction.json"
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError("Source or recipe changed; use a new output root. Existing provenance is immutable.")
        _atomic_json(manifest, identity)
        statuses, rerun = {}, set()
        for job in plan:
            record = root / "jobs" / f"{job.key}.json"
            if any(statuses.get(dep) != "succeeded" for dep in job.dependencies):
                statuses[job.key] = "blocked_dependency"
                continue
            paths = _outputs(job)
            if not rerun.intersection(job.dependencies) and record.is_file() and paths and all(p and p.is_file() and p.stat().st_size for p in paths):
                try:
                    old = json.loads(record.read_text())
                except ValueError:
                    old = {}
                # Content hashes catch altered models/data, not just missing files.
                if old.get("status") == "succeeded" and old.get("outputs") == {
                    str(p): [p.stat().st_size, sha256_file(p)] for p in paths
                }:
                    statuses[job.key] = "succeeded"
                    print(f"SKIP {job.key}", flush=True)
                    continue
            rerun.add(job.key)
            generated = root / "configs" / f"{job.key}.toml"
            generated.parent.mkdir(exist_ok=True)
            generated.write_text(toml_text(job.config.to_dict()))
            command = python_command("aftermath_kv.cli", job.stage, "--config", generated,
                                     "--method", job.config.methods[0])
            if job.stage == "evaluate":
                method = job.config.methods[0]
                context = create_context(job.config, method)
                model = job.config.model.model_id if method == "baseline" else str(context.paths.models / f"target_kv_ratio_{job.ratio}")
                results = context.paths.results if method == "baseline" else context.paths.results / f"target_kv_ratio_{job.ratio}"
                command = python_command("aftermath_kv.evaluation.evaluate", "--model_path", model, "--model_type", method,
                    "--revision", job.config.model.revision, "--seed", job.config.seed,
                    "--cache_dir", job.config.model.cache_dir, "--max_length", 2048,
                    "--batch_size", 1, "--num_fewshot", 0, "--device", job.config.runtime.device,
                    "--tasks", ",".join(job.config.evaluation.tasks), "--output_path", results)
                if job.evaluation_dtype:
                    command.extend(("--dtype", job.evaluation_dtype))
                if get_env("PPL_INPUTS"):
                    command.extend(("--ppl_inputs", get_env("PPL_INPUTS")))
            log = root / "logs" / f"{job.key}.log"
            log.parent.mkdir(exist_ok=True)
            _atomic_json(record, {"status": "running", "command": command})
            print(f"RUN {job.key}: {log}", flush=True)
            started = time.monotonic()
            with log.open("a") as output:
                environment = create_context(job.config, job.config.methods[0]).environment()
                result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT,
                                        env={**environment, "PYTHONUNBUFFERED": "1"}, check=False)
            paths = _outputs(job)
            succeeded = result.returncode == 0 and bool(paths) and all(p and p.is_file() and p.stat().st_size for p in paths)
            statuses[job.key] = "succeeded" if succeeded else "failed"
            _atomic_json(record, {"status": statuses[job.key], "command": command,
                "returncode": result.returncode, "elapsed_seconds": time.monotonic() - started,
                "outputs": {str(p): [p.stat().st_size, sha256_file(p)]
                            for p in paths if p and p.is_file()}})
            _atomic_json(root / "status.json", {"jobs": statuses, "complete": all(s == "succeeded" for s in statuses.values()) and len(statuses) == len(plan)})
        _atomic_json(root / "status.json", {"jobs": statuses, "complete": all(s == "succeeded" for s in statuses.values())})
        if any(s != "succeeded" for s in statuses.values()):
            raise RuntimeError(f"Some jobs failed or were blocked; inspect {root / 'status.json'} and rerun the same command")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    short = commands.add_parser("short", help="Run one exact short-benchmark paper profile")
    short.add_argument("--profile", default="paper/short/qwen3_8b.toml")
    short.add_argument("--output", type=Path, default=Path("artifacts/paper/short/qwen3_8b"))
    short.add_argument("--methods", nargs="+", choices=METHODS,
                       default=list(DEFAULT_METHODS),
                       help="Methods to run")
    short.add_argument("--dry-run", action="store_true")
    commands.add_parser("list", help="List pinned protocols and their scope")
    args = parser.parse_args(argv)
    if args.action == "list":
        from importlib.resources import files
        print(files("aftermath_kv.resources").joinpath("paper_manifest.json").read_text())
    else:
        run_short(config_path(args.profile), args.output, methods=tuple(args.methods), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
