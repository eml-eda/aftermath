"""Materialize matched calibration/update tokens and held-out PPL inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoTokenizer

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.data.evaluation import get_eval_loaders


def token_identity(name, nsamples, seed, seqlen, model, revision) -> dict:
    return {"dataset": name, "samples": nsamples, "seed": seed, "length": seqlen,
            "model": model, "revision": revision}


def token_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Override the base config seed (paper short profiles use 1)")
    parser.add_argument("--include-ppl", action="store_true")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = ExperimentConfig.from_toml(args.config)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    if not config.model.revision:
        raise ValueError("Data preparation requires a pinned model/tokenizer revision")
    plan = [("calibration", config.calibration, config.seed)]
    if config.update is not None:
        plan.append(("update", config.update, config.seed + config.update.seed_offset))
    identities = [(role, token_identity(spec.dataset, spec.num_samples, seed,
                  spec.sequence_length, config.model.model_id, config.model.revision))
                  for role, spec, seed in plan]
    if args.dry_run:
        print(json.dumps({"output": str(args.output), "splits": identities,
                          "ppl": args.include_ppl, "download_weights": args.download_model}, indent=2))
        return
    if (args.output / "data_manifest.json").exists():
        raise FileExistsError("A data manifest already exists; reuse it or choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for role, identity in identities:
        loader, _ = get_loaders(identity["dataset"], nsamples=identity["samples"], seed=identity["seed"],
            seqlen=identity["length"], model=identity["model"], revision=identity["revision"],
            cache_dir=str(config.model.cache_dir))
        tokens = torch.cat([pair[0] for pair in loader]).cpu().contiguous()
        key = token_key(identity)
        path = args.output / f"{key}.pt"
        torch.save(tokens, path)
        records.append({"role": role, "identity": identity, "file": path.name,
                        "sha256": sha256_file(path),
                        "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest()})
    if args.include_ppl:
        tokenizer = AutoTokenizer.from_pretrained(config.model.model_id,
            revision=config.model.revision, cache_dir=config.model.cache_dir)
        inputs, provenance = {}, {}
        for dataset in ("wikitext2", "c4"):
            loaded = get_eval_loaders(dataset, tokenizer, config.evaluation.max_length)
            tokens = loaded.input_ids
            usable = tokens.shape[1] // config.evaluation.max_length * config.evaluation.max_length
            inputs[dataset] = tokens[:, :usable].cpu().contiguous()
            provenance[dataset] = {"tokens_sha256": hashlib.sha256(inputs[dataset].numpy().tobytes()).hexdigest(),
                                   "tokens": usable, "source": getattr(loaded, "provenance", {})}
        path = args.output / "ppl_inputs.pt"
        torch.save(inputs, path)
        records.append({"role": "held_out_evaluation", "file": path.name,
                        "sha256": sha256_file(path), "datasets": provenance})
    (args.output / "data_manifest.json").write_text(json.dumps({
        "schema_version": 1, "records": records,
        "note": "Train/update use the training split; separate sampler seeds do not guarantee non-overlapping windows. PPL uses held-out splits.",
    }, indent=2) + "\n")
    if args.download_model:
        from huggingface_hub import snapshot_download
        snapshot_download(config.model.model_id, revision=config.model.revision,
                          cache_dir=config.model.cache_dir,
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])


if __name__ == "__main__":
    main()
