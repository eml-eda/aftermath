#!/usr/bin/env python3
"""Compare EigenAttention, LearnedQR, and Palu on layer metrics."""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM

from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.decomposition.eigen_attn import _build_layer_kwargs, _extract_hidden_states
from aftermath_kv.models.decompose_modules import (
    LlamaEigenAttnDecoderLayer,
    Qwen3EigenAttnDecoderLayer,
)
from aftermath_kv.reporting.utils import set_style


def get_model_family(model_name_or_path: str, config) -> str:
    model_type = getattr(config, "model_type", "").lower()
    if "qwen" in model_type or "qwen" in model_name_or_path.lower():
        return "qwen"
    return "llama"


def parse_device_ids(device_str: str) -> list[int]:
    device_ids = []
    for part in str(device_str).split(","):
        part = part.strip()
        if part:
            device_ids.append(int(part))
    return device_ids


def build_max_memory(device_ids: list[int]) -> dict[int, str]:
    max_memory = {}
    for dev_id in device_ids:
        props = torch.cuda.get_device_properties(dev_id)
        total_gib = max(1, int(props.total_memory * 0.9 / (1024**3)))
        max_memory[dev_id] = f"{total_gib}GiB"
    return max_memory


def normalize_device_ref(device_ref):
    if device_ref in (None, "cpu", "disk"):
        return None
    if isinstance(device_ref, int):
        return torch.device(f"cuda:{device_ref}")
    if isinstance(device_ref, str):
        return torch.device(device_ref)
    if isinstance(device_ref, torch.device):
        return device_ref
    raise TypeError(f"Unsupported device map entry: {device_ref!r}")


def get_input_device(model, fallback_device: torch.device) -> torch.device:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for module_name in ("model.embed_tokens", "transformer.embed_tokens"):
            resolved = normalize_device_ref(hf_device_map.get(module_name))
            if resolved is not None:
                return resolved
        for device_name in hf_device_map.values():
            resolved = normalize_device_ref(device_name)
            if resolved is not None:
                return resolved
    return fallback_device


def get_layer_device(model, layer_idx: int) -> torch.device:
    return next(model.model.layers[layer_idx].parameters()).device


def load_model(args):
    config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir)
    model_family = get_model_family(args.model, config)

    if torch.cuda.is_available():
        if args.multigpu:
            device_ids = (
                parse_device_ids(args.devices)
                if args.devices
                else list(range(torch.cuda.device_count()))
            )
            if len(device_ids) < 2:
                raise ValueError("--multigpu requires at least two CUDA devices")
            fallback_device = torch.device(f"cuda:{device_ids[0]}")
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                config=config,
                torch_dtype=torch.float16,
                device_map="balanced",
                max_memory=build_max_memory(device_ids),
                cache_dir=args.cache_dir,
            )
        else:
            fallback_device = torch.device(f"cuda:{args.device}")
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                config=config,
                torch_dtype=torch.float16,
                device_map=str(fallback_device),
                cache_dir=args.cache_dir,
            )
    else:
        fallback_device = torch.device("cpu")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            config=config,
            torch_dtype=torch.float32,
            device_map="cpu",
            cache_dir=args.cache_dir,
        )
    model.eval()
    input_device = get_input_device(model, fallback_device)
    return model, config, model_family, input_device


def load_bases(svd_dir: str, learned_qr_dir: str, layer_idx: int, rank: int, num_kv_heads: int):
    layer_svd = Path(svd_dir) / f"layer_{layer_idx}"
    layer_learned_qr = Path(learned_qr_dir) / f"layer_{layer_idx}"
    rank_per_head = rank // num_kv_heads

    svd_k = torch.load(
        layer_svd / "KEYS" / "basis_kq_full.pt", map_location="cpu", weights_only=True
    )[:, :rank_per_head].float()
    svd_v = torch.load(
        layer_svd / "VALUES" / "basis_v_full.pt", map_location="cpu", weights_only=True
    )[:, :, :rank_per_head].float()

    learned_qr_k = torch.load(
        layer_learned_qr / "KEYS" / f"RANK_{rank}" / "basis_kq.pt", map_location="cpu", weights_only=True
    )[:, :rank_per_head].float()
    learned_qr_v_full = torch.load(
        layer_learned_qr / "VALUES" / f"RANK_{rank}" / "basis_v.pt",
        map_location="cpu",
        weights_only=True,
    ).float()
    if learned_qr_v_full.dim() == 2:
        learned_qr_v = learned_qr_v_full[:, :rank_per_head].unsqueeze(0).expand(num_kv_heads, -1, -1).clone()
    else:
        learned_qr_v = learned_qr_v_full[:, :, :rank_per_head]

    return {"svd_k": svd_k, "svd_v": svd_v, "learned_qr_k": learned_qr_k, "learned_qr_v": learned_qr_v}


def load_palu_layer(palu_dir, original_layer, layer_idx, model_family, config):
    palu_dir = Path(palu_dir)
    meta = json.loads((palu_dir / f"layer_{layer_idx}" / "meta.json").read_text())
    factors = torch.load(
        palu_dir / f"layer_{layer_idx}" / "palu_factors.pt",
        map_location="cpu",
        weights_only=True,
    )
    if model_family == "qwen":
        from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluDecoderLayer as decoder_cls
    else:
        from aftermath_kv.models.modeling_llama_palu import LlamaPaluDecoderLayer as decoder_cls

    dtype = next(original_layer.parameters()).dtype
    device = next(original_layer.parameters()).device
    compressed = decoder_cls(meta["ranks"], config, layer_idx).to(dtype=dtype)
    target_state = compressed.state_dict()
    compatible = {
        name: value.detach().cpu()
        for name, value in original_layer.state_dict().items()
        if name in target_state and target_state[name].shape == value.shape
    }
    compressed.load_state_dict(compatible, strict=False)
    attention = compressed.self_attn
    attention.k_proj.down.weight.data.copy_(factors["k_down"])
    attention.k_proj.up.data.copy_(factors["k_up"])
    attention.v_proj.down.weight.data.copy_(factors["v_down"])
    attention.v_proj.up.data.copy_(factors["v_up"])
    attention.o_proj.weight.data.copy_(factors["o_weight"])
    if attention.k_proj.bias is not None and "k_bias" in factors:
        attention.k_proj.bias.data.copy_(factors["k_bias"])
    if attention.v_proj.bias is not None and "v_bias" in factors:
        attention.v_proj.bias.data.copy_(factors["v_bias"])
    if attention.o_proj.bias is not None and "o_bias" in factors:
        attention.o_proj.bias.data.copy_(factors["o_bias"])
    return compressed.to(device=device).eval()


def compute_palu_metrics(layer, compressed, inp_cpu, layer_idx, model_family, config):
    layer_device = next(layer.parameters()).device
    dtype = next(layer.parameters()).dtype
    orig_attn_outs = []
    comp_attn_outs = []
    key_features = []
    value_features = []
    projection_inputs = []

    def capture_orig_attention(_module, _inputs, output):
        orig_attn_outs.append(_extract_hidden_states(output).detach().cpu())

    def capture_comp_attention(_module, _inputs, output):
        comp_attn_outs.append(_extract_hidden_states(output).detach().cpu())

    def capture_key(_module, inputs, output):
        projection_inputs.append(inputs[0].detach().cpu())
        key_features.append(output.detach().cpu())

    def capture_value(_module, _inputs, output):
        value_features.append(output.detach().cpu())

    handles = [
        layer.self_attn.register_forward_hook(capture_orig_attention),
        compressed.self_attn.register_forward_hook(capture_comp_attention),
        layer.self_attn.k_proj.register_forward_hook(capture_key),
        layer.self_attn.v_proj.register_forward_hook(capture_value),
    ]
    output_orig = []
    output_comp = []
    with torch.no_grad():
        for sample in inp_cpu:
            inp = sample.unsqueeze(0).to(layer_device, dtype=dtype)
            position_ids = torch.arange(inp.shape[1], device=layer_device).unsqueeze(0)
            kwargs_orig = _build_layer_kwargs(
                layer, inp, None, position_ids, layer_idx, model_family, config
            )
            kwargs_comp = _build_layer_kwargs(
                compressed, inp, None, position_ids, layer_idx, model_family, config
            )
            output_orig.append(_extract_hidden_states(layer(inp, **kwargs_orig)).detach().cpu())
            output_comp.append(
                _extract_hidden_states(compressed(inp, **kwargs_comp)).detach().cpu()
            )
    for handle in handles:
        handle.remove()

    projection_batch = torch.cat(projection_inputs).to(layer_device, dtype=dtype)
    with torch.no_grad():
        key_recon = compressed.self_attn.k_proj(projection_batch).detach().cpu()
        value_recon = compressed.self_attn.v_proj(projection_batch).detach().cpu()

    metrics = {
        "key_recon": frob_error(torch.cat(key_features), key_recon),
        "value_recon": frob_error(torch.cat(value_features), value_recon),
        "attn_frob": frob_error(torch.cat(orig_attn_outs), torch.cat(comp_attn_outs)),
        "layer_frob": frob_error(torch.cat(output_orig), torch.cat(output_comp)),
        "layer_cos": cosine_sim(torch.cat(output_orig), torch.cat(output_comp)),
    }
    del compressed, projection_batch, key_recon, value_recon
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def capture_first_layer_inputs(
    model, input_device, model_family, nsamples, seqlen, calib_dataset, seed, cache_dir, model_name
):
    dtype = next(model.parameters()).dtype
    layers = model.model.layers
    inps = torch.zeros((nsamples, seqlen, model.config.hidden_size), dtype=dtype)
    cache = {"i": 0}

    cache_dataloader = None
    if cache_dir:
        cache_dataloader = (
            f"{cache_dir}/dataloader_{model_family}_{calib_dataset}_{nsamples}_{seqlen}.cache"
        )
    if cache_dataloader and os.path.exists(cache_dataloader):
        dataloader = torch.load(cache_dataloader, weights_only=True)
    else:
        dataloader, _ = get_loaders(
            calib_dataset,
            nsamples=nsamples,
            seed=seed,
            seqlen=seqlen,
            model=model_name,
            cache_dir=cache_dir,
        )
        if cache_dataloader:
            os.makedirs(os.path.dirname(cache_dataloader), exist_ok=True)
            torch.save(dataloader, cache_dataloader)

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp.squeeze(0).detach().cpu().to(dtype)
            cache["i"] += 1
            if cache["i"] == 1:
                attention_mask = kwargs.get("attention_mask")
                position_ids = kwargs.get("position_ids")
                cache["attention_mask"] = (
                    attention_mask.detach().cpu() if attention_mask is not None else None
                )
                cache["position_ids"] = (
                    position_ids.detach().cpu() if position_ids is not None else None
                )
            raise ValueError

    layers[0] = Catcher(layers[0])
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Capturing inputs"):
            if cache["i"] >= nsamples:
                break
            try:
                model(batch[0].to(input_device))
            except ValueError:
                pass
    layers[0] = layers[0].module
    return inps, cache["attention_mask"], cache["position_ids"]


def frob_error(a, b):
    return (torch.norm(a.float() - b.float()) / torch.norm(a.float())).item()


def cosine_sim(a, b):
    a = a.float().reshape(-1, a.shape[-1])
    b = b.float().reshape(-1, b.shape[-1])
    a_n = a / (torch.norm(a, dim=1, keepdim=True) + 1e-8)
    b_n = b / (torch.norm(b, dim=1, keepdim=True) + 1e-8)
    return (a_n * b_n).sum(dim=1).mean().item()


def compute_layer_metrics(layer, inp_cpu, basis_k, basis_v, layer_idx, model_family, config):
    decoder_cls = (
        Qwen3EigenAttnDecoderLayer if model_family == "qwen" else LlamaEigenAttnDecoderLayer
    )
    layer_device = next(layer.parameters()).device
    dtype = next(layer.parameters()).dtype
    rank_kq = basis_k.shape[1] * config.num_key_value_heads
    rank_v = basis_v.shape[-1] * config.num_key_value_heads

    basis_k = basis_k.to(layer_device, dtype=dtype)
    basis_v = basis_v.to(layer_device, dtype=dtype)
    qlayer = decoder_cls(layer, None, basis_k, rank_kq, basis_v, rank_v, config, layer_idx).to(
        device=layer_device, dtype=dtype
    )
    qlayer.eval()

    orig_attn_outs = []
    comp_attn_outs = []

    def hook_orig(_module, _inp, output):
        orig_attn_outs.append(_extract_hidden_states(output).detach().cpu())

    def hook_comp(_module, _inp, output):
        comp_attn_outs.append(_extract_hidden_states(output).detach().cpu())

    h_orig = layer.self_attn.register_forward_hook(hook_orig)
    h_comp = qlayer.self_attn.register_forward_hook(hook_comp)

    output_orig = []
    output_comp = []
    with torch.no_grad():
        for j in range(inp_cpu.shape[0]):
            inp = inp_cpu[j].unsqueeze(0).to(layer_device, dtype=dtype)
            position_ids = torch.arange(inp.shape[1], device=layer_device).unsqueeze(0)
            kwargs_orig = _build_layer_kwargs(
                layer, inp, None, position_ids, layer_idx, model_family, config
            )
            kwargs_comp = _build_layer_kwargs(
                qlayer, inp, None, position_ids, layer_idx, model_family, config
            )
            output_orig.append(_extract_hidden_states(layer(inp, **kwargs_orig)).detach().cpu())
            output_comp.append(_extract_hidden_states(qlayer(inp, **kwargs_comp)).detach().cpu())

    h_orig.remove()
    h_comp.remove()

    attn_orig = torch.cat(orig_attn_outs, dim=0)
    attn_comp = torch.cat(comp_attn_outs, dim=0)
    output_orig = torch.cat(output_orig, dim=0)
    output_comp = torch.cat(output_comp, dim=0)

    key_feats = []
    value_feats = []

    def hook_k(_module, _inp, output):
        key_feats.append(output.detach().cpu())

    def hook_v(_module, _inp, output):
        value_feats.append(output.detach().cpu())

    hk = layer.self_attn.k_proj.register_forward_hook(hook_k)
    hv = layer.self_attn.v_proj.register_forward_hook(hook_v)
    with torch.no_grad():
        for j in range(inp_cpu.shape[0]):
            inp = inp_cpu[j].unsqueeze(0).to(layer_device, dtype=dtype)
            position_ids = torch.arange(inp.shape[1], device=layer_device).unsqueeze(0)
            kwargs_orig = _build_layer_kwargs(
                layer, inp, None, position_ids, layer_idx, model_family, config
            )
            layer(inp, **kwargs_orig)
    hk.remove()
    hv.remove()

    key_feats = (
        torch.cat(key_feats, dim=0)
        .float()
        .view(-1, config.num_key_value_heads, config.hidden_size // config.num_attention_heads)
    )
    value_feats = (
        torch.cat(value_feats, dim=0)
        .float()
        .view(-1, config.num_key_value_heads, config.hidden_size // config.num_attention_heads)
    )
    basis_k_cpu = basis_k.float().cpu()
    basis_v_cpu = basis_v.float().cpu()
    key_recon = torch.einsum("thd,dr,er->the", key_feats, basis_k_cpu, basis_k_cpu)
    value_recon = torch.einsum("thd,hdr,her->the", value_feats, basis_v_cpu, basis_v_cpu)

    del qlayer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "key_recon": frob_error(key_feats, key_recon),
        "value_recon": frob_error(value_feats, value_recon),
        "attn_frob": frob_error(attn_orig, attn_comp),
        "layer_frob": frob_error(output_orig, output_comp),
        "layer_cos": cosine_sim(output_orig, output_comp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B")
    parser.add_argument("--svd_bases_dir", type=str, default="eigen_bases_512_2048")
    parser.add_argument("--learned_qr_bases_dir", type=str, default="decomposed_bases_512_2048")
    parser.add_argument(
        "--palu_bases_dir",
        type=str,
        default=None,
        help="Extracted Palu factors; omit to compare only Eigen and LearnedQR",
    )
    parser.add_argument("--rank", type=int, default=512)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--multigpu", action="store_true", help="Shard the model across multiple GPUs"
    )
    parser.add_argument(
        "--devices", type=str, default="", help="Comma-separated GPU ids for multi-GPU mode"
    )
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--calib_dataset", type=str, default="wikitext2")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--metric_batch_size",
        type=int,
        default=4,
        help="Samples per layer used for metric comparison",
    )
    parser.add_argument("--output_dir", type=str, default="images/basis_analysis")
    args = parser.parse_args()

    colors = set_style()
    model, config, model_family, input_device = load_model(args)
    inps, attention_mask, position_ids = capture_first_layer_inputs(
        model,
        input_device,
        model_family,
        args.nsamples,
        args.seqlen,
        args.calib_dataset,
        args.seed,
        args.cache_dir,
        args.model,
    )
    layers = model.model.layers
    print(
        f"Loaded model={args.model}, family={model_family}, "
        f"config_layers={config.num_hidden_layers}, actual_layers={len(layers)}"
    )
    info = {
        "num_heads": config.num_attention_heads,
        "num_kv_heads": config.num_key_value_heads,
        "head_dim": config.hidden_size // config.num_attention_heads,
    }

    # Collect metrics
    results = {
        "layer": [],
        "svd_attn": [],
        "learned_qr_attn": [],
        "svd_layer": [],
        "learned_qr_layer": [],
        "svd_cos": [],
        "learned_qr_cos": [],
    }
    if args.palu_bases_dir:
        results.update({"palu_attn": [], "palu_layer": [], "palu_cos": []})
        palu_config = json.loads((Path(args.palu_bases_dir) / "palu_config.json").read_text())
        expected_ratio = args.rank / (info["num_kv_heads"] * info["head_dim"])
        actual_ratio = palu_config.get("actual_ratio", palu_config.get("target_ratio"))
        if actual_ratio is not None and not np.isclose(actual_ratio, expected_ratio, atol=1e-3):
            print(
                f"Warning: Eigen/LearnedQR retain {expected_ratio:.1%} of each KV projection, "
                f"but Palu reports a {actual_ratio:.1%} global ratio."
            )
    skipped_layers = []

    for idx in tqdm(range(len(layers)), desc="Analyzing layers"):
        try:
            bases = load_bases(
                args.svd_bases_dir, args.learned_qr_bases_dir, idx, args.rank, info["num_kv_heads"]
            )
        except FileNotFoundError as exc:
            skipped_layers.append((idx, str(exc)))
            continue

        metric_inps = inps[: min(args.metric_batch_size, args.nsamples)]
        svd = compute_layer_metrics(
            layers[idx], metric_inps, bases["svd_k"], bases["svd_v"], idx, model_family, config
        )
        learned_qr = compute_layer_metrics(
            layers[idx], metric_inps, bases["learned_qr_k"], bases["learned_qr_v"], idx, model_family, config
        )
        if args.palu_bases_dir:
            try:
                palu_layer = load_palu_layer(
                    args.palu_bases_dir, layers[idx], idx, model_family, config
                )
            except FileNotFoundError as exc:
                skipped_layers.append((idx, str(exc)))
                continue
            palu = compute_palu_metrics(
                layers[idx], palu_layer, metric_inps, idx, model_family, config
            )

        results["layer"].append(idx)
        results["svd_attn"].append(svd["attn_frob"])
        results["learned_qr_attn"].append(learned_qr["attn_frob"])
        results["svd_layer"].append(svd["layer_frob"])
        results["learned_qr_layer"].append(learned_qr["layer_frob"])
        results["svd_cos"].append(svd["layer_cos"])
        results["learned_qr_cos"].append(learned_qr["layer_cos"])
        if args.palu_bases_dir:
            results["palu_attn"].append(palu["attn_frob"])
            results["palu_layer"].append(palu["layer_frob"])
            results["palu_cos"].append(palu["layer_cos"])

        next_inps = torch.empty_like(inps)
        layer = layers[idx]
        layer_device = get_layer_device(model, idx)
        dtype = next(layer.parameters()).dtype
        with torch.no_grad():
            for j in range(args.nsamples):
                inp = inps[j].unsqueeze(0).to(layer_device, dtype=dtype)
                kwargs = _build_layer_kwargs(
                    layer, inp, attention_mask, position_ids, idx, model_family, config
                )
                out = _extract_hidden_states(layer(inp, **kwargs))
                next_inps[j] = out.squeeze(0).detach().cpu()
        inps = next_inps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not results["layer"]:
        raise RuntimeError(
            "No comparable layers were analyzed. Check that the requested rank exists in both "
            f"'{args.svd_bases_dir}' and '{args.learned_qr_bases_dir}'."
        )
    if skipped_layers:
        skipped = ", ".join(str(layer_idx) for layer_idx, _ in skipped_layers)
        print(f"Skipped layers with missing basis files: {skipped}")
        for layer_idx, reason in skipped_layers[:5]:
            print(f"  layer {layer_idx}: {reason}")
        if len(skipped_layers) > 5:
            print(f"  ... {len(skipped_layers) - 5} more")
    print(
        f"Analyzed layers: {results['layer'][0]}..{results['layer'][-1]} ({len(results['layer'])} total)"
    )

    # Plot
    os.makedirs(args.output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    x = np.array(results["layer"])

    # 1. Attention Output Error
    ax = axes[0]
    ax.plot(
        x,
        results["svd_attn"],
        marker="o",
        label="EigenAttention",
        color=colors["palette"][3],
        linewidth=2,
        markersize=4,
        alpha=0.9,
    )
    ax.plot(
        x,
        results["learned_qr_attn"],
        marker="^",
        label="LearnedQR",
        color=colors["palette"][1],
        linewidth=2,
        markersize=4,
        alpha=0.9,
    )
    if args.palu_bases_dir:
        ax.plot(
            x,
            results["palu_attn"],
            marker="s",
            label="Palu",
            color=colors["palette"][4],
            linewidth=2,
            markersize=4,
            alpha=0.9,
        )
    ax.set_xlabel("Layer", fontsize=13, labelpad=10)
    ax.set_ylabel("Reconstruction Error", fontsize=13, labelpad=10)
    ax.set_title("Attention Output", fontsize=14, fontweight="bold", pad=15)
    ax.legend(fontsize=11, frameon=False, loc="lower right")
    ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(labelsize=12)

    # 2. Full Layer Output Error
    ax = axes[1]
    ax.fill_between(
        x, results["svd_layer"], alpha=0.3, color=colors["palette"][3], label="EigenAttention"
    )
    ax.plot(
        x,
        results["svd_layer"],
        marker="o",
        color=colors["palette"][3],
        linewidth=2,
        markersize=4,
        alpha=0.9,
    )
    ax.fill_between(
        x, results["learned_qr_layer"], alpha=0.3, color=colors["palette"][1], label="LearnedQR"
    )
    ax.plot(
        x,
        results["learned_qr_layer"],
        marker="^",
        color=colors["palette"][1],
        linewidth=2,
        markersize=4,
        alpha=0.9,
    )
    if args.palu_bases_dir:
        ax.fill_between(
            x, results["palu_layer"], alpha=0.25, color=colors["palette"][4], label="Palu"
        )
        ax.plot(
            x,
            results["palu_layer"],
            marker="s",
            color=colors["palette"][4],
            linewidth=2,
            markersize=4,
            alpha=0.9,
        )
    ax.set_xlabel("Layer", fontsize=13, labelpad=10)
    ax.set_ylabel("Reconstruction Error", fontsize=13, labelpad=10)
    ax.set_title("Decoder-Layer Output", fontsize=14, fontweight="bold", pad=15)
    ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(labelsize=12)

    # 3. Cosine Similarity
    ax = axes[2]
    ax.scatter(
        x,
        results["svd_cos"],
        s=30,
        label="EigenAttention",
        color=colors["palette"][3],
        marker="o",
        alpha=0.9,
        zorder=3,
    )
    ax.plot(
        x, results["svd_cos"], linestyle="--", color=colors["palette"][3], alpha=0.6, linewidth=1.5
    )
    ax.scatter(
        x,
        results["learned_qr_cos"],
        s=30,
        label="LearnedQR",
        color=colors["palette"][1],
        marker="^",
        alpha=0.9,
        zorder=3,
    )
    ax.plot(
        x,
        results["learned_qr_cos"],
        linestyle="--",
        color=colors["palette"][1],
        alpha=0.6,
        linewidth=1.5,
    )
    if args.palu_bases_dir:
        ax.scatter(
            x,
            results["palu_cos"],
            s=30,
            label="Palu",
            color=colors["palette"][4],
            marker="s",
            alpha=0.9,
            zorder=3,
        )
        ax.plot(
            x,
            results["palu_cos"],
            linestyle="--",
            color=colors["palette"][4],
            alpha=0.6,
            linewidth=1.5,
        )
    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.set_xlabel("Layer", fontsize=13, labelpad=10)
    ax.set_ylabel("Cosine Similarity", fontsize=13, labelpad=10)
    ax.set_title("Decoder-Layer Output Similarity", fontsize=14, fontweight="bold", pad=15)
    ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(labelsize=12)

    plt.tight_layout()
    fig.subplots_adjust(wspace=0.3)
    output_base = Path(args.output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_base / "basis_comparison.png", dpi=300, bbox_inches="tight", facecolor="white"
    )
    plt.savefig(
        output_base / "basis_comparison.pdf", dpi=300, bbox_inches="tight", facecolor="white"
    )
    plt.close()

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY (averaged across all layers)")
    print("=" * 70)
    for name, suffix in [
        ("Attention Output", "attn"),
        ("Decoder-Layer Output", "layer"),
        ("Decoder-Layer Output Similarity", "cos"),
    ]:
        values = [
            f"Eigen: {np.mean(results[f'svd_{suffix}']):.4f}",
            f"LearnedQR: {np.mean(results[f'learned_qr_{suffix}']):.4f}",
        ]
        if args.palu_bases_dir:
            values.append(f"Palu: {np.mean(results[f'palu_{suffix}']):.4f}")
        print(f"{name:<34} " + ", ".join(values))
    print("=" * 70)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
