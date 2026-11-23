"""Fixed-epsilon EigenAttention reruns, separate from fixed-rank comparisons."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from aftermath_kv.campaign import short_benchmarks as base
from aftermath_kv.campaign.eigen_decoder_output import MODELS
from aftermath_kv.campaign.state import CampaignState, utc_now
from aftermath_kv.campaign.tasks import TaskSpec
from aftermath_kv.config import ExperimentConfig, RuntimeConfig
from aftermath_kv.paths import config_path, module_file, source_key, work_root
from aftermath_kv.pipeline import create_context

PARTITIONS = {
    "local": ("llama2_7b", "qwen3_8b"),
    "rene0": ("qwen3_32b", "llama3_8b"),
    "rene1": ("phi4_14b", "qwen3_14b"),
}
EPSILONS = {model: ((0.025, 0.07, 0.09) if model == "llama2_7b" else (0.045, 0.06, 0.09))
            for model in MODELS}
REPO = work_root()
CALIBRATED_SELECTIONS: dict = {}


def load_calibrated_selections(root: Path) -> dict:
    """Validate measured epsilon inputs before updating a campaign schedule."""
    file = root / "calibrated_selections.json"
    if not file.exists():
        return {}
    bundle = json.loads(file.read_text())
    if bundle.get("schema_version") != 1 or not bundle.get("models"):
        raise ValueError("Invalid calibrated selection bundle")
    for model, entry in bundle["models"].items():
        config = configuration(root, model, 0.045).to_dict()
        original = entry["calibration_configuration"]
        if (config["calibration"] != original["calibration"]
                or config["experiment"]["seed"] != original["experiment"]["seed"]
                or any(config["model"][key] != original["model"][key]
                       for key in ("id", "revision", "dtype", "family"))):
            raise ValueError(f"Calibration configuration changed for {model}")
        points = entry["selection"]
        if [point["target_ratio"] for point in points] != [0.9, 0.75, 0.6]:
            raise ValueError(f"Expected three calibrated ratios for {model}")
        if len({point["epsilon"] for point in points}) != 3:
            raise ValueError(f"Duplicate calibrated epsilon for {model}")
        for point in points:
            if (not math.isfinite(point["epsilon"]) or point["epsilon"] <= 0
                    or abs(point["achieved_ratio"] - point["target_ratio"]) > 0.03
                    or not point["within_tolerance"]):
                raise ValueError(f"Unmatched calibration target for {model}")
            ranks = point["rank_config"]
            if len(ranks) != entry["layers"] or any(
                    len(pair) != 2 or any(not isinstance(r, int) or r <= 0 for r in pair)
                    for pair in ranks):
                raise ValueError(f"Invalid calibrated ranks for {model}")
            ratio = sum(map(sum, ranks)) / entry["full_cache_rank"]
            if not math.isclose(ratio, point["achieved_ratio"], abs_tol=1e-12):
                raise ValueError(f"Inconsistent calibration cache ratio for {model}")
        for name, expected in entry["numerical_source_sha256"].items():
            from aftermath_kv.paths import module_file
            actual = hashlib.sha256(module_file(name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Calibration numerical source changed: {name}")
    return bundle["models"]


def calibrated_point(model: str, epsilon: float) -> dict | None:
    entry = CALIBRATED_SELECTIONS.get(model)
    return next((point for point in entry["selection"] if point["epsilon"] == epsilon), None) if entry else None


def verify_calibrated_profile(profile: dict, model: str, epsilon: float) -> None:
    expected = calibrated_point(model, epsilon)
    if expected is None:
        if model in CALIBRATED_SELECTIONS:
            raise ValueError(f"Uncalibrated epsilon for {model}: {epsilon}")
        return
    if (profile["rank_config"] != expected["rank_config"] or not math.isclose(
            profile["achieved_ratio"], expected["achieved_ratio"], abs_tol=1e-12)):
        raise ValueError(f"Export/calibration rank mismatch for {model}, epsilon={epsilon}; "
                         f"expected ratio={expected['achieved_ratio']}, actual={profile['achieved_ratio']}. "
                         "Evaluation is blocked; inspect the saved rank profiles.")


def configuration(root: Path, model: str, epsilon: float) -> ExperimentConfig:
    """Use matched calibration data, not paper-specific larger calibration."""
    config = ExperimentConfig.from_toml(config_path(MODELS[model]))
    return replace(
        config, name=f"{model}-eigen-epsilon_{epsilon}", seed=1,
        output_root=root / "experiments", runtime=RuntimeConfig(device="0"),
        methods=("eigen",), stages=("fit", "evaluate"),
        method_options={"eigen": {"selection": "budget", "error_budgets": [epsilon]}},
        evaluation=replace(config.evaluation, tasks=base.SHORT_TASKS, batch_size=1,
                           num_fewshot=0, max_length=2048, limit=None),
    )


def paths(root: Path, model: str, epsilon: float):
    context = create_context(configuration(root, model, epsilon), "eigen")
    return context, context.paths.models / f"error_budget_{epsilon}", (
        context.paths.state / f"error_budget_{epsilon}.json")


def source_digest() -> str:
    digest = hashlib.sha256()
    package = module_file("aftermath_kv").parent
    for path in sorted(package.rglob("*.py")):
        digest.update(source_key(path).encode())
        digest.update(path.read_bytes())
    digest.update((module_file("aftermath_kv.commands.main_training")).read_bytes())
    return digest.hexdigest()


def command(root: Path, model: str, epsilon: float, task: str | None,
            fit_root: Path | None = None) -> list[str]:
    context, _, _ = paths(root, model, epsilon)
    _, model_dir, _ = paths(fit_root or root, model, epsilon)
    if task is None:
        return [sys.executable, "-m", "aftermath_kv.campaign.eigen_epsilon", "worker", "--root", str(root),
                "--model", model, "--epsilon", str(epsilon)]
    result = root / "reports" / model / f"epsilon_{epsilon}" / task
    config = context.config
    return [sys.executable, "-m", "aftermath_kv.evaluation.evaluate", "--model_path", str(model_dir),
            "--model_type", "eigen", "--revision", str(config.model.revision),
            "--cache_dir", str(config.model.cache_dir), "--dtype", evaluation_precision(model, task, config.model.dtype),
            "--tasks", task, "--device", "0", "--batch_size", "1", "--num_fewshot", "0",
            "--seed", "1", "--max_length", "2048", "--output_path", str(result)]


def evaluation_precision(model: str, task: str, default: str) -> str:
    # PIQA exposes a gated-MLP FP16 overflow in Qwen3-32B. Fitting and saved
    # factors remain unchanged; record this explicit evaluation-only policy.
    return "bfloat16" if model == "qwen3_32b" and task == "piqa" else default


def metrics(path: Path, task: str) -> dict[str, float]:
    payload = json.loads(path.read_text())
    if payload.get("evaluation", {}).get("limit") is not None:
        raise ValueError("Limited evaluation is not a full result")
    if task in {"wikitext2", "c4"}:
        value = payload["ppl"][task]
        result = {"perplexity": float(value)}
    else:
        result = {key: float(value) for key, value in payload["lm_eval"][task].items()
                  if key.split(",")[0] in {"acc", "acc_norm"}}
    if not result or not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Missing/non-finite evaluation metrics")
    return result


def valid_output(root: Path, model: str, epsilon: float, task: str | None,
                 fit_root: Path | None = None) -> bool:
    try:
        _, model_dir, profile_path = paths(fit_root or root, model, epsilon)
        profile = json.loads(profile_path.read_text())
        if (profile["selection"] != "decoder_output" or profile["error_budget"] != epsilon
                or not 0 < profile["achieved_ratio"] <= 1):
            return False
        verify_calibrated_profile(profile, model, epsilon)
        if task is None:
            artifact = json.loads((model_dir / "artifact.json").read_text())
            config = configuration(root, model, epsilon)
            return (base._model_weights(model_dir)
                    and artifact.get("model", {}).get("id") == config.model.model_id
                    and artifact.get("model", {}).get("revision") == config.model.revision
                    and artifact.get("rank_config") == profile["rank_config"])
        metrics(root / "reports" / model / f"epsilon_{epsilon}" / task / f"results_{task}.json", task)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fit_origin(root: Path, reuse_root: Path | None, model: str, epsilon: float) -> Path:
    if reuse_root is not None and not valid_output(root, model, epsilon, None):
        if valid_output(reuse_root, model, epsilon, None):
            return reuse_root
    return root


def execution_environment(context) -> dict[str, str]:
    env = context.environment()
    # Direct script execution otherwise imports the editable checkout rather
    # than the frozen snapshot. Keep both top-level scripts and -m invocations
    # pinned to this source tree, without mutating sys.path in application code.
    return env


def verify_reuse_source(reuse_root: Path) -> None:
    """Only inherit fits when their numerical implementation is unchanged."""
    manifest = reuse_root / "launch.json"
    if not manifest.is_file():
        raise RuntimeError("Inherited campaign has no provenance manifest")
    if json.loads(manifest.read_text()).get("code_sha256") != source_digest():
        raise RuntimeError("Inherited fit source changed; legacy-layout fits require explicit revalidation, not automatic reuse")


def run_job(root: Path, state: CampaignState, model: str, epsilon: float,
            task: str | None, code_hash: str, reuse_root: Path | None = None) -> bool:
    context, _, _ = paths(root, model, epsilon)
    origin = fit_origin(root, reuse_root, model, epsilon)
    identity = {"config": context.config.to_dict(), "epsilon": epsilon, "task": task,
                "code_sha256": code_hash, "protocol": "fixed_epsilon_decoder_output_v1"}
    if task is not None:
        identity["evaluation_dtype"] = evaluation_precision(model, task, context.config.model.dtype)
    if origin != root:
        identity["inherited_fit"] = {"root": str(origin), "source_sha256": json.loads(
            (origin / "launch.json").read_text())["code_sha256"]}
    name = f"{model}-epsilon_{epsilon}-{task or 'fit'}"
    log_dir = root / "tasks" / name
    marker = log_dir / "complete.json"
    fingerprint = base._digest(identity)
    job = TaskSpec(name=name, stage="evaluate" if task else "fit",
                   command=tuple(command(root, model, epsilon, task, origin)), work_dir=REPO,
                   output_dir=log_dir, metadata=identity)
    state.register_task(job)
    try:
        if json.loads(marker.read_text()).get("fingerprint") == fingerprint:
            if valid_output(root, model, epsilon, task, origin):
                return True
    except (OSError, ValueError):
        pass
    log_dir.mkdir(parents=True, exist_ok=True)
    if task is None and origin != root:
        state.claim(job.task_id)
        state.finish(job.task_id, "succeeded", message=f"Reused validated fit from {origin}")
        base._write_json(marker, {**identity, "fingerprint": fingerprint,
                                  "finished_at": utc_now(), "elapsed_seconds": 0})
        print(f"{utc_now()} REUSE {name} from {origin}", flush=True)
        return True
    for _ in range(2):
        attempt = state.claim(job.task_id)
        started = time.monotonic()
        print(f"{utc_now()} START {name} attempt={attempt}", flush=True)
        with (log_dir / f"attempt_{attempt}.log").open("w") as log:
            log.write("$ " + " ".join(job.command) + "\n")
            log.flush()
            try:
                # Leave room for the next checkpoint; do not delete older results.
                reserve_gib = 21 if model in {"llama2_7b", "llama3_8b", "qwen3_8b"} else 30
                if task is None and shutil.disk_usage(root).free < reserve_gib * 1024**3:
                    raise RuntimeError(f"Less than {reserve_gib} GiB free before checkpoint build")
                completed = subprocess.run(job.command, cwd=REPO, env=execution_environment(context),
                                           stdout=log, stderr=subprocess.STDOUT, check=False)
                success = completed.returncode == 0 and valid_output(root, model, epsilon, task, origin)
                message = "" if success else f"exit={completed.returncode}; output validation failed"
                return_code = completed.returncode if completed.returncode else (0 if success else 1)
            except Exception as error:
                success, return_code, message = False, 1, str(error)
                log.write(message + "\n")
        elapsed = time.monotonic() - started
        state.finish(job.task_id, status="succeeded" if success else "failed_recoverable",
                     elapsed_seconds=elapsed, return_code=return_code, message=message)
        print(f"{utc_now()} {'DONE' if success else 'FAILED'} {name}: {message}", flush=True)
        if success:
            base._write_json(marker, {**identity, "fingerprint": fingerprint,
                                      "elapsed_seconds": elapsed, "finished_at": utc_now()})
            return True
    return False


def report(root: Path, models: tuple[str, ...], reuse_root: Path | None = None) -> None:
    rows = []
    for model in models:
        for epsilon in EPSILONS[model]:
            origin = fit_origin(root, reuse_root, model, epsilon)
            _, _, profile_path = paths(origin, model, epsilon)
            if not profile_path.exists():
                continue
            profile = json.loads(profile_path.read_text())
            for task in base.SHORT_TASKS:
                result = root / "reports" / model / f"epsilon_{epsilon}" / task / f"results_{task}.json"
                marker = root / "tasks" / f"{model}-epsilon_{epsilon}-{task}" / "complete.json"
                if marker.exists() and valid_output(root, model, epsilon, task, origin):
                    for metric, value in metrics(result, task).items():
                        rows.append({"model": model, "method": "eigen", "epsilon": epsilon,
                                     "achieved_kv_ratio": profile["achieved_ratio"], "seed": 1,
                                     "target_kv_ratio": (calibrated_point(model, epsilon) or {}).get("target_ratio"),
                                     "evaluation_dtype": json.loads(result.read_text()).get("evaluation", {}).get("dtype"),
                                     "task": task, "metric": metric, "value": value})
    target = root / "reports" / "summary.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".tmp").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "method", "epsilon", "achieved_kv_ratio", "target_kv_ratio", "evaluation_dtype",
                                                   "seed", "task", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    target.with_suffix(".tmp").replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "dry-run", "worker"))
    parser.add_argument("--partition", choices=tuple(PARTITIONS))
    parser.add_argument("--model", choices=tuple(MODELS))
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reuse-fits-from", type=Path,
                        help="Read-only checkpoint reuse from an equivalent frozen campaign")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    selected = load_calibrated_selections(root)
    CALIBRATED_SELECTIONS.update(selected)
    for model, entry in selected.items():
        EPSILONS[model] = tuple(point["epsilon"] for point in entry["selection"])
    reuse_root = args.reuse_fits_from.expanduser().resolve() if args.reuse_fits_from else None
    if args.action == "worker":
        if args.model is None or args.epsilon not in EPSILONS[args.model]:
            parser.error("worker requires model and one of its configured epsilons")
        context, _, _ = paths(root, args.model, args.epsilon)
        context.paths.create()
        context.method.handlers["fit"](context)
        _, _, profile_path = paths(root, args.model, args.epsilon)
        verify_calibrated_profile(json.loads(profile_path.read_text()), args.model, args.epsilon)
        return
    if args.partition is None:
        parser.error("partition required")
    models = PARTITIONS[args.partition]
    description = {"partition": args.partition, "models": models,
                   "epsilons": {model: EPSILONS[model] for model in models},
                   "evaluations": len(models) * 3 * len(base.SHORT_TASKS), "seed": 1,
                   "calibration": "256 x 1024 WikiText2", "tasks": base.SHORT_TASKS,
                   "ratio_matching": False, "retains_checkpoints": True}
    if selected:
        if not all(model in selected for model in models):
            parser.error("Missing calibrated selection for a scheduled model")
        description["calibrated_selection_sha256"] = hashlib.sha256(
            (root / "calibrated_selections.json").read_bytes()).hexdigest()
        description["target_ratios"] = [0.9, 0.75, 0.6]
        description["require_exact_calibrated_ranks"] = True
    print(json.dumps(description, indent=2), flush=True)
    if args.action == "dry-run":
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = CampaignState(root / "campaign.sqlite3")
        try:
            state.recover_running()
            code_hash = source_digest()
            if reuse_root:
                verify_reuse_source(reuse_root)
            manifest = root / "launch.json"
            if manifest.exists():
                previous = json.loads(manifest.read_text())
                if (previous["code_sha256"] != code_hash or previous.get("calibrated_selection_sha256")
                        != description.get("calibrated_selection_sha256")):
                    raise RuntimeError("Frozen source or calibrated selection changed; use a new root")
            base._write_json(manifest, {**description, "code_sha256": code_hash,
                                      "reuse_fits_from": str(reuse_root) if reuse_root else None})
            for model in models:
                for epsilon in EPSILONS[model]:
                    base._write_json(root / "status.json", {"status": "running", "model": model,
                                     "epsilon": epsilon, "updated_at": utc_now(),
                                     "task_summary": state.summary()})
                    if not run_job(root, state, model, epsilon, None, code_hash, reuse_root):
                        continue
                    for task in base.SHORT_TASKS:
                        run_job(root, state, model, epsilon, task, code_hash, reuse_root)
                        report(root, models, reuse_root)
                        base._write_json(root / "status.json", {"status": "running", "model": model,
                            "epsilon": epsilon, "latest_task": task, "updated_at": utc_now(),
                            "task_summary": state.summary(), "planned_evaluations": len(models) * 15})
            summary = state.summary()
            base._write_json(root / "status.json", {"status": "completed" if summary.get(
                "succeeded", 0) == len(models) * 18 else "incomplete", "updated_at": utc_now(),
                "task_summary": summary})
        finally:
            state.close()


if __name__ == "__main__":
    main()
