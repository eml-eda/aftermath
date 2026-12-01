"""Forward-only gate replay and common-mask controls; no additional training."""

from __future__ import annotations

import gc
import math
from pathlib import Path

import torch

from aftermath_kv.campaign.cache_composition import atomic_json
from aftermath_kv.research.decoder_objective_ablation import (
    apply_state,
    atomic_torch,
    diagnostic,
    downstream,
    export,
    family,
    layer_records,
    load_native,
    parameter_signature,
    preflight,
    read,
    tensor_hash,
    write_table,
)
from aftermath_kv.training.learned_qr import _build_layer_kwargs, _forward_with_attention
from aftermath_kv.training.losses import reconstruction_loss
from aftermath_kv.training.palu import _capture_first_layer_inputs, _target_forward


def strict_gate(initial: float, candidate: float) -> bool:
    if not all(math.isfinite(v) and v >= 0 for v in (initial, candidate)):
        raise ValueError("Nonfinite or negative selection loss")
    return candidate < initial


def disjoint_windows(full: torch.Tensor, excluded: list[torch.Tensor], *, count=256,
                     length=2048, seed=20001) -> tuple[torch.Tensor, list[int]]:
    """Exclude every exact occurrence of each original window, then sample disjoint blocks."""
    full = full.flatten().long().cpu().contiguous()
    haystack = full.numpy().tobytes()
    intervals = []
    for windows in excluded:
        for window in windows.long().cpu().contiguous():
            needle = window.numpy().tobytes()
            start, found = 0, False
            while (position := haystack.find(needle, start)) >= 0:
                start = position + 1
                if position % 8 == 0:
                    intervals.append((position // 8, position // 8 + window.numel()))
                    found = True
            if not found:
                raise ValueError("Original training window not found in the tokenizer stream")
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    starts, cursor = [], 0
    for left, right in [*merged, (len(full), len(full))]:
        starts.extend(range(cursor, left - length + 1, length))
        cursor = right
    if len(starts) < count:
        raise ValueError("Insufficient mutually disjoint fresh training windows")
    order = torch.randperm(len(starts), generator=torch.Generator().manual_seed(seed))[:count]
    selected = [starts[int(i)] for i in order]
    return torch.stack([full[i:i+length] for i in selected]), selected


@torch.no_grad()
def tap_losses(target, inputs, decoder_refs, attention_refs, mask, positions, device, batch_size):
    losses = {"decoder": [], "attention": []}
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start+batch_size].to(device=device, dtype=torch.float32)
        tapped = []
        handle = target.self_attn.register_forward_hook(
            lambda _m, _a, output, tapped=tapped: tapped.append(output[0] if isinstance(output, tuple) else output))
        try:
            prediction = _target_forward(target, batch, mask, positions)
        finally:
            handle.remove()
        if len(tapped) != 1:
            raise ValueError("Expected one projected attention-output tap")
        for key, output, refs in (("decoder", prediction, decoder_refs),
                                  ("attention", tapped[0], attention_refs)):
            value = reconstruction_loss(refs[start:start+batch_size].to(device), output, "layer_normalized")
            losses[key].append(float(value))
    return {key: sum(values) / len(values) for key, values in losses.items()}


def replay(root, arm, tokens, native, *, fresh=False):
    from aftermath_kv.research.decoder_objective_ablation import load_compressed
    recipe = read(root / "resolved.json")
    model = load_compressed(root / "parents/palu")
    native.config._attn_implementation = model.config._attn_implementation = "eager"
    device = torch.device("cuda:0")
    inputs, mask, positions = _capture_first_layer_inputs(native, [(t[None], t[None]) for t in tokens],
                                                          num_samples=len(tokens), device=device)
    rows = []
    for i, (source, target) in enumerate(zip(native.model.layers, model.model.layers, strict=True)):
        state = torch.load(root / "arms" / arm / "layers" / f"layer_{i}.pt", map_location="cpu", weights_only=True)
        source.to(device=device, dtype=torch.float32)
        target.to(device=device, dtype=torch.float32)
        if parameter_signature(target) != state["initial_signature"]:
            raise ValueError("Gate replay initialization differs from the paired fit")
        decoder_refs = torch.empty_like(inputs, dtype=torch.float32)
        attention_refs = torch.empty_like(decoder_refs)
        with torch.no_grad():
            for j, sample in enumerate(inputs):
                batch = sample[None].to(device=device, dtype=torch.float32)
                kwargs = _build_layer_kwargs(source, batch, mask, positions, i, family(native), native.config)
                decoder, attention = _forward_with_attention(source, batch, kwargs)
                decoder_refs[j].copy_(decoder[0])
                attention_refs[j].copy_(attention[0])
        if not fresh and state["teacher_hashes"] != {"inputs": tensor_hash(inputs), "decoder_output": tensor_hash(decoder_refs)}:
            raise ValueError("Teacher inputs differ from the original fitting run")
        initial = tap_losses(target, inputs, decoder_refs, attention_refs, mask, positions, device, recipe["batch_size"])
        apply_state(target, state["candidate"])
        candidate = tap_losses(target, inputs, decoder_refs, attention_refs, mask, positions, device, recipe["batch_size"])
        accepted = {key: strict_gate(initial[key], candidate[key]) for key in initial}
        if not fresh and accepted["decoder"] != state["event"]["accepted"]:
            raise ValueError("Decoder-gate replay changed the selected mask")
        rows.append({"layer": i, **{f"{key}_{stage}": values[key]
            for stage, values in (("initial", initial), ("candidate", candidate)) for key in initial},
            **{f"{key}_accepted": value for key, value in accepted.items()}})
        atomic_json(root / "controls" / f"{arm}-{'fresh' if fresh else 'update'}.json", rows)
        inputs = decoder_refs
        source.to(device="cpu", dtype=torch.float16)
        target.to(device="cpu", dtype=torch.float16)
        del attention_refs, batch, decoder, attention, kwargs, state
        gc.collect()
        torch.cuda.empty_cache()
    native.config._attn_implementation = "sdpa"
    del model
    gc.collect()
    return {key: [r["layer"] for r in rows if r[f"{key}_accepted"]] for key in ("attention", "decoder")}


def assemble(root, arm, mask, label):
    from aftermath_kv.research.decoder_objective_ablation import load_compressed
    recipe = read(root / "resolved.json")
    states = layer_records(root, arm, recipe["layers"])
    original = [i for i, state in enumerate(states) if state["event"]["accepted"]]
    if mask == original:
        return root / "arms" / arm / "selected"
    if mask == list(range(recipe["layers"])):
        return root / "arms" / arm / "all_candidate"
    if len(set(mask)) != len(mask) or any(i not in range(recipe["layers"]) for i in mask):
        raise ValueError("Invalid common/gate mask")
    model = load_compressed(root / "parents/palu")
    for i in mask:
        state = torch.load(root / "arms" / arm / "layers" / f"layer_{i}.pt",
                           map_location="cpu", weights_only=True)
        apply_state(model.model.layers[i], state["candidate"])
    path = root / "controls/models" / f"{arm}_{label}"
    export(model, path, root, {"arm": arm, "mask": mask, "control": label, "training_steps": 0})
    del model, states
    gc.collect()
    return path


def controls(root: Path):
    from transformers import AutoTokenizer

    from aftermath_kv.data.calibration import load_wikitext_dataset

    recipe, tokens = preflight(root)
    if not recipe["parent_calibration"]["verified"]:
        raise ValueError("Fresh-gate exclusion requires a parent with verified calibration provenance")
    for arm in ("attention", "decoder"):
        if not (root / "arms" / arm / "complete.json").exists():
            raise ValueError("Both fitting arms must finish before forward-only controls")
    tokenizer = AutoTokenizer.from_pretrained(root / "parents/palu")
    data = load_wikitext_dataset("wikitext-2-raw-v1", split="train")
    full = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids
    fresh, starts = disjoint_windows(full, [tokens["calibration"], tokens["update"]])
    atomic_torch(root / "controls/fresh_tokens.pt", fresh)
    atomic_json(root / "controls/fresh_windows.json", {"starts": starts, "length": 2048,
        "seed": 20001, "tokens_sha256": tensor_hash(fresh), "excluded": ["calibration", "update"]})
    native = load_native(recipe)
    masks = {arm: replay(root, arm, tokens["update"], native) for arm in ("attention", "decoder")}
    fresh_masks = {arm: replay(root, arm, fresh, native, fresh=True)["decoder"] for arm in masks}
    atomic_json(root / "controls/masks.json", {"update": masks, "fresh_decoder": fresh_masks})
    plans = [(arm, gate + "_gate", masks[arm][gate]) for arm in masks for gate in ("attention", "decoder")]
    plans += [(arm, "common_decoder_mask", masks["decoder"]["decoder"]) for arm in masks]
    plans += [(arm, "fresh_decoder_gate", fresh_masks[arm]) for arm in masks]
    rows = []
    for arm, label, mask in plans:
        path = assemble(root, arm, mask, label)
        local = diagnostic(root, f"{arm}_{label}", path, native, tokens["diagnostic"], torch.device("cuda:0"))
        result = downstream(root, f"{arm}_{label}", path)
        rows.append({"arm": arm, "selection": label, "accepted_layers": len(mask),
            **local["means"], "wikitext2_ppl": result["ppl"].get("wikitext2"),
            "c4_ppl": result["ppl"].get("c4"), "status": result["status"]})
    write_table(root / "controls/summary", rows)
