"""Shared loading for exported low-rank causal language aftermath_kv.models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def model_family_from_config(config: Any) -> str:
    model_type = str(getattr(config, "model_type", "")).lower()
    if model_type == "qwen3":
        return "qwen3"
    if model_type == "llama":
        return "llama"
    if model_type == "phi3":
        return "phi3"
    raise ValueError(f"Unsupported model type: {model_type}")


def attention_head_dim(config: Any) -> int:
    """Return the configured attention head width, including explicit Qwen3 widths."""
    return int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))


def full_kv_rank(config: Any) -> int:
    """Return the uncompressed rank of one K or V projection."""
    return attention_head_dim(config) * int(config.num_key_value_heads)


def copy_compatible_model_weights(source: Any, target: Any) -> None:
    """Copy matching weights without retaining state-dict views during later moves."""
    target_state = target.state_dict()
    compatible = {
        name: value
        for name, value in source.state_dict().items()
        if name in target_state and target_state[name].shape == value.shape
    }
    target.load_state_dict(compatible, strict=False)
    # Both dictionaries leave scope here. Keeping them in a build function pins
    # old CPU storage when refinement moves layers to GPU/FP32 and back.


def low_rank_model_class(model_family: str):
    """Return the single serializable low-rank implementation for a model family."""
    if model_family == "llama":
        from aftermath_kv.models.modeling_llama_low_rank import LlamaLowRankForCausalLM

        return LlamaLowRankForCausalLM
    if model_family in {"qwen", "qwen3"}:
        from aftermath_kv.models.modeling_qwen3_low_rank import Qwen3LowRankForCausalLM

        return Qwen3LowRankForCausalLM
    raise ValueError(f"Unsupported model family: {model_family}")


def load_low_rank_model(
    model_path: str,
    *,
    rank_config: list[list[int]],
    config: Any,
    **kwargs: Any,
):
    if model_family_from_config(config) == "phi3":
        import torch
        from transformers import AutoModelForCausalLM

        from aftermath_kv.models.modeling_phi3_compressed import replace_with_low_rank

        path = Path(model_path)
        artifact_path = path / "artifact.json"
        base_id, base_revision = model_path, kwargs.get("revision")
        states = None
        if artifact_path.is_file():
            artifact = json.loads(artifact_path.read_text())
            base_id = artifact["model"]["id"]
            base_revision = artifact["model"].get("revision")
            states = torch.load(
                path / "phi3_attention_state.pt", map_location="cpu", weights_only=True
            )
        load_kwargs = dict(kwargs)
        if base_revision is not None:
            load_kwargs["revision"] = base_revision
        model = AutoModelForCausalLM.from_pretrained(base_id, config=config, **load_kwargs)
        replace_with_low_rank(model, rank_config, states)
        return model
    model_class = low_rank_model_class(model_family_from_config(config))
    return model_class.from_pretrained(
        model_path,
        config=config,
        rank_config=rank_config,
        **kwargs,
    )


def load_palu_model(model_path: str, *, config: Any, palu_config: dict[str, Any], **kwargs: Any):
    family = model_family_from_config(config)
    if family == "phi3":
        import torch
        from transformers import AutoModelForCausalLM

        from aftermath_kv.models.modeling_phi3_compressed import replace_with_palu

        path = Path(model_path)
        artifact = json.loads((path / "artifact.json").read_text())
        load_kwargs = dict(kwargs)
        revision = artifact["model"].get("revision")
        if revision is not None:
            load_kwargs["revision"] = revision
        requested_map = load_kwargs.pop("device_map", None)
        max_memory = load_kwargs.pop("max_memory", None)
        # Replace projections before attaching Accelerate hooks. Otherwise
        # offloaded native QKV weights may be meta tensors, and replacing
        # attention also discards its old device-placement hooks.
        model = AutoModelForCausalLM.from_pretrained(
            artifact["model"]["id"], config=config, device_map="cpu", **load_kwargs
        )
        states = torch.load(
            path / "phi3_attention_state.pt", map_location="cpu", weights_only=True
        )
        replace_with_palu(model, palu_config, states)
        del states
        if requested_map is not None:
            from accelerate import dispatch_model, infer_auto_device_map

            if isinstance(requested_map, str) and requested_map in {
                "auto", "balanced", "balanced_low_0", "sequential",
            }:
                requested_map = infer_auto_device_map(
                    model, max_memory=max_memory, no_split_module_classes=["Phi3DecoderLayer"],
                    dtype=next(model.parameters()).dtype,
                )
            elif not isinstance(requested_map, dict):
                requested_map = {"": requested_map}
            model = dispatch_model(model, device_map=requested_map)
        return model
    if family == "llama":
        from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM as model_class
    else:
        from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM as model_class

    return model_class.from_pretrained(
        model_path,
        config=config,
        palu_config=palu_config,
        **kwargs,
    )


def palu_model_for_export(config: Any, palu_config: dict[str, Any], dtype: Any):
    """Construct the family-specific Palu model using the checkpoint storage dtype."""
    import torch

    family = model_family_from_config(config)
    if family == "llama":
        from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM as model_class
    else:
        from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM as model_class
    # A 32B FP32 temporary can exhaust host RAM while the source model is resident.
    # Build directly in the storage dtype, restoring the process default afterward.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        return model_class(config, palu_config=palu_config)
    finally:
        torch.set_default_dtype(previous_dtype)
