"""Immutable checkpoint conversion and shape/storage accounting."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def layer_geometry(config: dict, layer: dict) -> dict[str, int]:
    heads, kv_heads = int(config["num_attention_heads"]), int(config["num_key_value_heads"])
    dim = int(config.get("head_dim") or config["hidden_size"] // heads)
    k, v = layer["k"], layer["v"]
    if any(type(rank) is not int for rank in [*k, *v]):
        raise ValueError("Ranks must be integers")
    if not k or not v or len(set(k)) != 1 or len(set(v)) != 1:
        raise ValueError("Uniform ranks within each K/V pathway are required")
    if heads % kv_heads or kv_heads % len(k) or kv_heads % len(v):
        raise ValueError("Invalid GQA or compression-group geometry")
    if not 0 < k[0] <= dim * kv_heads // len(k) or not 0 < v[0] <= dim * kv_heads // len(v):
        raise ValueError("Rank outside the group feature dimension")
    order = layer.get("k_head_order", list(range(kv_heads)))
    if order != list(range(kv_heads)):
        raise ValueError("Reordered heads are outside the first PALU engine release")
    return dict(
        heads=heads,
        kv_heads=kv_heads,
        dim=dim,
        groups_k=len(k),
        groups_v=len(v),
        rank_k=int(k[0]),
        rank_v=int(v[0]),
        width_k=sum(k),
        width_v=sum(v),
    )


def cache_accounting(
    config: dict, layers: list[dict], element_bytes: int = 2, block_size: int = 16
) -> dict:
    geometries = [layer_geometry(config, layer) for layer in layers]
    latent = element_bytes * sum(g["width_k"] + g["width_v"] for g in geometries)
    dense = element_bytes * sum(2 * g["kv_heads"] * g["dim"] for g in geometries)
    return {
        "latent_bytes_per_token": latent,
        "dense_bytes_per_token": dense,
        "logical_ratio": latent / dense,
        "logical_bytes_per_block": latent * block_size,
        "block_size": block_size,
        "output_projection_widths": [g["heads"] * g["rank_v"] for g in geometries],
    }


def export_bundle(checkpoint: Path, output: Path) -> dict:
    """Copy safetensors byte-for-byte; only engine configuration is translated."""
    checkpoint, output = checkpoint.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite engine bundle: {output}")
    source_config = json.loads((checkpoint / "config.json").read_text())
    palu = json.loads((checkpoint / "palu_config.json").read_text())
    family = source_config["model_type"]
    if family not in {"qwen3", "llama"} or palu.get("method") != "palu":
        raise ValueError("Only Qwen3/Llama PALU or AfterMath checkpoints are supported")
    layers = palu["layers"]
    if len(layers) != source_config["num_hidden_layers"]:
        raise ValueError("Rank metadata does not match the decoder layer count")
    geometries = [layer_geometry(source_config, layer) for layer in layers]
    shards = sorted(checkpoint.glob("model*.safetensors"))
    if not shards:
        raise FileNotFoundError(
            "A complete safetensors checkpoint is required; export never retrains"
        )
    from safetensors import safe_open
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if getattr(config, "sliding_window", None) or getattr(config, "quantization_config", None):
        raise ValueError("Sliding-window and quantized models are not supported")
    rope = config.rope_parameters
    if rope["rope_type"] not in {"default", "linear", "llama3"}:
        raise ValueError("Only static default, linear, or Llama3 RoPE is supported")
    if family == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as Rotary
    else:
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding as Rotary
    rotary = Rotary(config, device="cpu")
    shapes, dtypes = {}, set()
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in shapes:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                view = handle.get_slice(name)
                shapes[name] = view.get_shape()
                dtypes.add(view.get_dtype())
    for index, geo in enumerate(geometries):
        prefix = f"model.layers.{index}.self_attn."
        expected = {
            "q_proj.weight": [geo["heads"] * geo["dim"], config.hidden_size],
            "k_proj.down.weight": [geo["width_k"], config.hidden_size],
            "k_proj.up": [
                geo["groups_k"],
                geo["kv_heads"] // geo["groups_k"] * geo["dim"],
                geo["rank_k"],
            ],
            "v_proj.down.weight": [geo["width_v"], config.hidden_size],
            "o_proj.weight": [config.hidden_size, geo["heads"] * geo["rank_v"]],
        }
        for name, shape in expected.items():
            if shapes.get(prefix + name) != shape:
                raise ValueError(
                    f"Missing/mismatched active tensor {prefix + name}: expected {shape}"
                )
    if len(dtypes) != 1 or next(iter(dtypes)) not in {"F16", "BF16"}:
        raise ValueError(f"Expected a uniform FP16/BF16 checkpoint, got {sorted(dtypes)}")
    storage_dtype = "float16" if "F16" in dtypes else "bfloat16"
    engine_config = dict(source_config)
    engine_config["architectures"] = [
        "PaluQwen3ForCausalLM" if family == "qwen3" else "PaluLlamaForCausalLM"
    ]
    engine_config.pop("auto_map", None)
    engine_config["palu_engine"] = {
        "schema_version": 1,
        "layers": layers,
        "storage_dtype": storage_dtype,
        "inv_freq": rotary.inv_freq.float().tolist(),
        "attention_scaling": float(rotary.attention_scaling),
        "backend": "triton",
    }
    # Build transactionally so incomplete exports cannot be mistaken for valid bundles.
    import tempfile

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        copies = [
            p
            for p in checkpoint.iterdir()
            if p.is_file()
            and (
                p in shards
                or p.name == "model.safetensors.index.json"
                or p.name.startswith(
                    (
                        "tokenizer",
                        "special_tokens",
                        "added_tokens",
                        "vocab",
                        "merges",
                        "chat_template",
                    )
                )
                or p.name in {"generation_config.json", "palu_config.json", "artifact.json"}
            )
        ]
        hashes = {}
        for path in copies:
            shutil.copy2(path, temporary / path.name)
            hashes[path.name] = file_hash(path)
        (temporary / "config.json").write_text(json.dumps(engine_config, indent=2) + "\n")
        artifact = (
            json.loads((checkpoint / "artifact.json").read_text())
            if (checkpoint / "artifact.json").exists()
            else None
        )
        manifest = {
            "schema_version": 1,
            "source": str(checkpoint),
            "source_artifact": artifact,
            "source_config_sha256": file_hash(checkpoint / "config.json"),
            "copied_files_sha256": hashes,
            "tensor_shapes": shapes,
            "engine_config_sha256": file_hash(temporary / "config.json"),
            "storage_dtype": storage_dtype,
            "cache": cache_accounting(source_config, layers),
            "refinement": palu.get("decoder_finetune"),
        }
        manifest["bundle_id"] = canonical_hash(manifest)
        (temporary / "engine_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(temporary)
        raise


def verify_bundle(path: Path) -> dict:
    manifest = json.loads((path / "engine_manifest.json").read_text())
    expected = manifest["bundle_id"]
    payload = {k: v for k, v in manifest.items() if k != "bundle_id"}
    if canonical_hash(payload) != expected:
        raise ValueError("Engine manifest identity mismatch")
    for name, digest in manifest["copied_files_sha256"].items():
        if Path(name).name != name or file_hash(path / name) != digest:
            raise ValueError(f"Engine bundle checksum mismatch: {name}")
    if file_hash(path / "config.json") != manifest["engine_config_sha256"]:
        raise ValueError("Engine configuration checksum mismatch")
    return manifest
