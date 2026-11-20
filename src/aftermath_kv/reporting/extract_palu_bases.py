#!/usr/bin/env python3
"""Extract grouped Palu projection factors from a saved checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open


def _weight_map(model_dir: Path) -> dict[str, Path]:
    index_files = sorted(model_dir.glob("*.safetensors.index.json"))
    if index_files:
        payload = json.loads(index_files[0].read_text())
        return {name: model_dir / filename for name, filename in payload["weight_map"].items()}

    checkpoint_files = sorted(model_dir.glob("*.safetensors"))
    if len(checkpoint_files) != 1:
        raise FileNotFoundError(f"Expected one safetensors checkpoint or an index in {model_dir}")
    checkpoint = checkpoint_files[0]
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        return {name: checkpoint for name in handle.keys()}


def _load_tensor(weight_map: dict[str, Path], name: str) -> torch.Tensor | None:
    checkpoint = weight_map.get(name)
    if checkpoint is None:
        return None
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def extract_palu_bases(model_dir: str | Path, output_dir: str | Path) -> Path:
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    config_path = model_dir / "palu_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing Palu configuration: {config_path}")
    palu_config = json.loads(config_path.read_text())
    layers = palu_config.get("layers")
    if not layers:
        raise ValueError(f"Invalid Palu configuration: {config_path}")

    weight_map = _weight_map(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, output_dir / "palu_config.json")

    for layer_idx, ranks in enumerate(layers):
        prefix = f"model.layers.{layer_idx}.self_attn"
        names = {
            "k_down": f"{prefix}.k_proj.down.weight",
            "k_up": f"{prefix}.k_proj.up",
            "k_bias": f"{prefix}.k_proj.bias",
            "v_down": f"{prefix}.v_proj.down.weight",
            "v_up": f"{prefix}.v_proj.up",
            "v_bias": f"{prefix}.v_proj.bias",
            "o_weight": f"{prefix}.o_proj.weight",
            "o_bias": f"{prefix}.o_proj.bias",
        }
        factors = {
            label: tensor
            for label, name in names.items()
            if (tensor := _load_tensor(weight_map, name)) is not None
        }
        required = {"k_down", "k_up", "v_down", "v_up", "o_weight"}
        missing = required - factors.keys()
        if missing:
            raise KeyError(f"Layer {layer_idx} is missing Palu tensors: {sorted(missing)}")

        layer_dir = output_dir / f"layer_{layer_idx}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        torch.save(factors, layer_dir / "palu_factors.pt")
        (layer_dir / "meta.json").write_text(
            json.dumps({"layer": layer_idx, "ranks": ranks}, indent=2, sort_keys=True) + "\n"
        )

    print(f"Extracted {len(layers)} Palu layers to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True, help="Saved Palu Hugging Face checkpoint")
    parser.add_argument("--output_dir", required=True, help="Destination for grouped factors")
    args = parser.parse_args()
    extract_palu_bases(args.model_dir, args.output_dir)


if __name__ == "__main__":
    main()
