"""Shared adapter helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from aftermath_kv.artifacts import load_rank_config, write_artifact_manifest
from aftermath_kv.environment import get_env
from aftermath_kv.pipeline import RunContext


def as_list(options: dict[str, Any], key: str, default: Iterable[Any]) -> list[Any]:
    value = options.get(key, default)
    if isinstance(value, str):
        value = value.split(",")
    return list(value)


def model_revision_args(context: RunContext) -> list[object]:
    if context.config.model.revision is None:
        return []
    return ["--revision", context.config.model.revision]


def rank_csv(options: dict[str, Any], key: str, default: Iterable[int]) -> str:
    return ",".join(str(int(value)) for value in as_list(options, key, default))


def model_variants(context: RunContext) -> list[Path]:
    if not context.paths.models.exists():
        return []
    return sorted(path for path in context.paths.models.iterdir() if path.is_dir())


def evaluate_model(context: RunContext, model_path: str | Path, result_dir: Path) -> None:
    args: list[object] = [
        "--model_path",
        model_path,
        *model_revision_args(context),
        "--model_type",
        context.method.method_id,
        "--tasks",
        ",".join(context.config.evaluation.tasks),
        "--cache_dir",
        context.config.model.cache_dir,
        "--max_length",
        context.config.evaluation.max_length,
        "--batch_size",
        context.config.evaluation.batch_size,
        "--num_fewshot",
        context.config.evaluation.num_fewshot,
        "--device",
        context.config.runtime.device,
        "--output_path",
        result_dir,
    ]
    if context.config.evaluation.limit is not None:
        args.extend(("--limit", context.config.evaluation.limit))
    if get_env("PPL_INPUTS"):
        args.extend(("--ppl_inputs", get_env("PPL_INPUTS")))
    if context.config.runtime.multi_gpu:
        args.append("--multigpu")
        args.extend(("--devices", ",".join(str(x) for x in context.config.runtime.devices)))
    context.run_python("aftermath_kv.evaluation.evaluate", *args)


def write_model_metadata(context: RunContext, model_dir: Path) -> None:
    # A build may replace a model in an existing directory. In that case the
    # artifact manifest describes the previous checkpoint until this function
    # rewrites it, so it must not take precedence over metadata emitted by the
    # build that just completed.
    learned_qr_config_path = model_dir / "learned_qr_config.json"
    if context.method.method_id == "learned_qr" and learned_qr_config_path.exists():
        ranks = [
            [int(rank_k), int(rank_v)]
            for rank_k, rank_v in json.loads(learned_qr_config_path.read_text())
        ]
    else:
        ranks = load_rank_config(model_dir)
    if ranks is not None:
        (model_dir / "rank_config.json").write_text(json.dumps(ranks, indent=2) + "\n")
    write_artifact_manifest(
        model_dir,
        artifact_type="compressed_model",
        method_id=context.method.method_id,
        model_id=context.config.model.model_id,
        model_revision=context.config.model.revision,
        rank_config=ranks,
    )
