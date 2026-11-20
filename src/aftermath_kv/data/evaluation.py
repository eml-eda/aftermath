"""Held-out perplexity inputs. Never used for fitting or layer selection."""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import datasets
import torch
from datasets import load_dataset

from aftermath_kv.data.calibration import load_wikitext_dataset
from aftermath_kv.environment import get_env


def c4_window_spec() -> dict:
    return json.loads(files("aftermath_kv.resources").joinpath("c4_windows.json").read_text())


def _c4_validation():
    """Retain the historical shard; refuse ambiguous legacy offline caches."""
    explicit = get_env("C4_VALIDATION_ARROW")
    if explicit:
        return datasets.Dataset.from_file(str(Path(explicit).expanduser()))
    cache = Path(datasets.config.HF_DATASETS_CACHE)
    candidates = sorted(cache.glob("allenai___c4/default-*/0.0.0/*/c4-validation.arrow"))
    if len(candidates) > 1:
        raise ValueError(
            "Multiple C4 validation caches found. Set AFTERMATH_C4_VALIDATION_ARROW to "
            "the exact en/c4-validation.00000-of-00008 shard used for your study, "
            "or use materialized --ppl_inputs. Refusing to silently choose a cache."
        )
    if candidates:
        return datasets.Dataset.from_file(str(candidates[0]))
    options = {}
    if get_env("C4_REVISION"):
        options["revision"] = get_env("C4_REVISION")
    return load_dataset(
        "allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation", cache_dir=str(cache), **options,
    )


def get_wikitext2(tokenizer, seqlen=2048):
    data = load_wikitext_dataset("wikitext-2-raw-v1", split="test")
    return tokenizer("\n\n".join(data["text"]), return_tensors="pt")


def get_c4(tokenizer, seqlen=2048):
    if seqlen <= 1:
        raise ValueError("Perplexity sequence length must exceed one token")
    data, spec = _c4_validation(), c4_window_spec()
    windows = []
    for document, offset in zip(spec["document_ids"], spec["token_offsets"], strict=True):
        tokens = tokenizer(data[document]["text"], return_tensors="pt").input_ids
        window = tokens[:, offset:offset + seqlen]
        if window.shape != (1, seqlen):
            raise ValueError(
                f"C4 document {document} is too short at fixed offset {offset}; "
                "check dataset, tokenizer and sequence length. Do not resample."
            )
        windows.append(window)
    tokens = torch.hstack(windows)
    return SimpleNamespace(input_ids=tokens, provenance={
        "dataset": "allenai/c4", "split": "validation", "shard": 0,
        "dataset_fingerprint": getattr(data, "_fingerprint", None),
        "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
        "sequence_length": seqlen, "windows": len(windows),
    })


def get_eval_loaders(name, tokenizer, seqlen=2048):
    if name == "wikitext2":
        return get_wikitext2(tokenizer, seqlen)
    if name == "c4":
        return get_c4(tokenizer, seqlen)
    raise ValueError(f"Unsupported perplexity dataset: {name}; expected wikitext2 or c4")
