"""Checkpoint loading for the MatryoshkaKV latent-cache runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from aftermath_kv.models.matryoshka_runtime import replace_attention_modules


def load_matryoshka_model(model_path: str, *, config: Any, **kwargs: Any):
    """Load the frozen base checkpoint and install compressed attention modules."""
    model = AutoModelForCausalLM.from_pretrained(model_path, config=config, **kwargs)
    state_path = Path(model_path) / "matryoshka_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing MatryoshkaKV runtime state: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    replace_attention_modules(model, state=state, trainable=False)
    return model
