"""Prepare all ratios from retained models; decomposition/training is never invoked."""

from __future__ import annotations

import json
from pathlib import Path

from palu_vllm.bundle import export_bundle
from palu_vllm.bundle import verify_bundle


def prepare(palu_root: Path, refined_root: Path, output: Path, ratios: list[float]) -> dict:
    if not ratios or len(set(ratios)) != len(ratios) or any(not 0 < ratio <= 1 for ratio in ratios):
        raise ValueError("Provide distinct cache ratios in (0, 1]")
    output = output.resolve()
    models = []
    baseline = None
    dtype = None
    for method, root in (("palu", palu_root), ("palu_plus_plus", refined_root)):
        for ratio in ratios:
            tag = f"{method}-{ratio:g}"
            source = root / f"target_kv_ratio_{ratio:g}"
            if not source.is_dir():
                raise FileNotFoundError(f"Missing retained model: {source}")
            bundle = output / "bundles" / tag
            manifest = verify_bundle(bundle) if bundle.exists() else export_bundle(source, bundle)
            if dtype is not None and dtype != manifest["storage_dtype"]:
                raise ValueError("All checkpoints in a comparison must use the same dtype")
            dtype = manifest["storage_dtype"]
            if Path(manifest["source"]) != source.resolve():
                raise ValueError(f"Existing bundle belongs to a different source: {bundle}")
            provenance = manifest.get("source_artifact")
            if not provenance or not provenance["model"].get("revision"):
                raise ValueError(
                    "Campaign preparation requires artifact.json with pinned model provenance"
                )
            origin = provenance["model"]
            if baseline is not None and origin != baseline:
                raise ValueError("PALU/AfterMath checkpoints must use identical base model revisions")
            baseline = origin
            palu = json.loads((bundle / "palu_config.json").read_text())
            if abs(float(palu["requested_ratio"]) - ratio) > 1e-6:
                raise ValueError(
                    f"Checkpoint rank metadata does not match requested ratio: {source}"
                )
            if method == "palu_plus_plus" and not palu.get("decoder_finetune", {}).get(
                "accepted_layers", 0
            ):
                raise ValueError(f"AfterMath checkpoint has no accepted refinement: {source}")
            models.append(
                {
                    "label": ("AfterMath" if method == "palu_plus_plus" else "PALU") + f" ({ratio:g})",
                    "method": method,
                    "model": str(bundle),
                    "validation": str(output / "validation" / tag / "validation.json"),
                }
            )
    models.insert(
        0,
        {
            "label": "Baseline",
            "method": "baseline",
            "model": baseline["id"],
            "revision": baseline["revision"],
        },
    )
    sections = [
        "[benchmark]",
        f"output = {json.dumps(str(output / 'benchmarks'))}",
        "prompt_lengths = [1024, 4096, 16384, 32768]",
        "concurrencies = [1, 4, 16, 32]",
        "output_tokens = 256",
        "requests = 30",
        "rounds = 3",
        "warmup_rounds = 2",
        f"dtype = {json.dumps(dtype)}",
        'backend = "sdpa"',
        'numerics = "hf"',
        "graphs = false",
        "seed = 1373",
        "gpu_memory_utilization = 0.85",
        "max_num_batched_tokens = 2048",
    ]
    for model in models:
        sections.extend(
            ["", "[[models]]", *[f"{key} = {json.dumps(value)}" for key, value in model.items()]]
        )
    config = output / "benchmark.toml"
    config.write_text("\n".join(sections) + "\n")
    return {"config": str(config), "models": models}
