import gc
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from aftermath_kv.models.decompose_modules import (
    LlamaLearnedQRAttnDecoderLayer,
    Phi3LearnedQRAttnDecoderLayer,
    Qwen3LearnedQRAttnDecoderLayer,
)
from aftermath_kv.runtime.loading import full_kv_rank

# Cache for rotary embeddings
_rotary_emb_cache = {}


def _get_module_device(module):
    """Return the device that owns a module's parameters."""
    return next(module.parameters()).device


def _move_to_device(tensor, device):
    """Move an optional tensor to the target device."""
    if tensor is None:
        return None
    return tensor.to(device)


def _empty_cuda_cache():
    """Free cached CUDA memory when CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_position_embeddings_for_layer(layer, hidden_states, position_ids, model_family, config=None):
    """
    Compute position embeddings for standalone layer calls.
    Required for BOTH Llama and Qwen3 in transformers 5.x.
    """
    # Try to get rotary_emb from the layer's self_attn
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'rotary_emb'):
        rotary_emb = layer.self_attn.rotary_emb
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    # If not found, create one using the config
    if config is not None:
        config_id = id(config)
        
        if config_id not in _rotary_emb_cache:
            if model_family == "qwen":
                from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
                _rotary_emb_cache[config_id] = Qwen3RotaryEmbedding(config=config)
            elif model_family == "phi3":
                from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
                _rotary_emb_cache[config_id] = Phi3RotaryEmbedding(config=config)
            else:
                from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
                _rotary_emb_cache[config_id] = LlamaRotaryEmbedding(config=config)
        
        rotary_emb = _rotary_emb_cache[config_id]
        rotary_emb = rotary_emb.to(hidden_states.device)
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    return None


def _extract_hidden_states(output):
    """Extract hidden_states from layer output (handles both plain tensor and tuple returns)."""
    if isinstance(output, torch.Tensor):
        return output
    return output[0]


def build_layer_kwargs(inp, layer, attention_mask, position_ids, layer_idx, model_family, config):
    """Build kwargs for layer forward calls."""
    device = inp.device
    layer_attention_mask = _move_to_device(attention_mask, device)
    layer_position_ids = _move_to_device(position_ids, device)
    kwargs = {
        "attention_mask": layer_attention_mask,
        "position_ids": layer_position_ids,
        "layer_idx": layer_idx,
    }
    position_embeddings = _get_position_embeddings_for_layer(
        layer, inp, layer_position_ids, model_family, config
    )
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    return kwargs


def print_grid_search_summary(all_errors_dict, rank_k_list, rank_v_list, logger):
    """Print a formatted summary table of grid search results."""
    logger.info("\n=== Grid Search Summary ===")
    logger.info(f"{'Layer':<8} {'Best (rank_k, rank_v)':<25} {'Min Error':<12} {'Max Error':<12} {'Mean Error':<12}")
    logger.info("-" * 70)
    
    for layer_idx, errors in sorted(all_errors_dict.items()):
        valid_mask = ~np.isnan(errors)
        if not valid_mask.any():
            continue
        min_idx = np.unravel_index(np.nanargmin(errors), errors.shape)
        best_k = sorted(rank_k_list, reverse=True)[min_idx[0]]
        best_v = sorted(rank_v_list)[min_idx[1]]
        logger.info(f"{layer_idx:<8} ({best_k}, {best_v}){'':15} {np.nanmin(errors):<12.4f} {np.nanmax(errors):<12.4f} {np.nanmean(errors):<12.4f}")
    
    return None


def _select_rank_under_budget(errors, rank_k_list, rank_v_list, error_budget, full_rank):
    """Select the smallest total rank satisfying the layer error budget."""
    best = None
    best_total_rank = float("inf")
    best_error = float("inf")
    fallback_error = float("inf")

    for ik, rank_k in enumerate(rank_k_list):
        for iv, rank_v in enumerate(rank_v_list):
            err = errors[ik, iv]
            if not np.isfinite(err):
                continue

            if err < fallback_error:
                fallback_error = float(err)

            if err <= error_budget:
                total_rank = rank_k + rank_v
                if total_rank < best_total_rank or (
                    total_rank == best_total_rank and err < best_error
                ):
                    best = (rank_k, rank_v)
                    best_total_rank = total_rank
                    best_error = float(err)

    if best is not None:
        return int(best[0]), int(best[1]), best_error, False

    # Conservative fallback: if the local budget cannot be met, keep the layer exact.
    return int(full_rank), int(full_rank), fallback_error, True


def _rank_cost_ratio(rank_k, rank_v, full_rank):
    return float(rank_k + rank_v) / float(2 * full_rank)


def _select_rank_for_target(errors, rank_k_list, rank_v_list, full_rank, layer_target_ratio):
    """Select the lowest-error pair that fits the remaining per-layer KV target."""
    best = None
    best_error = float("inf")
    fallback = None
    fallback_cost = float("inf")
    fallback_error = float("inf")

    for ik, rank_k in enumerate(rank_k_list):
        for iv, rank_v in enumerate(rank_v_list):
            err = errors[ik, iv]
            if not np.isfinite(err):
                continue

            cost = _rank_cost_ratio(rank_k, rank_v, full_rank)
            if cost <= layer_target_ratio and err < best_error:
                best = (rank_k, rank_v, cost)
                best_error = float(err)

            if cost < fallback_cost or (cost == fallback_cost and err < fallback_error):
                fallback = (rank_k, rank_v, cost)
                fallback_cost = cost
                fallback_error = float(err)

    if best is not None:
        return int(best[0]), int(best[1]), best_error, float(best[2]), False

    if fallback is not None:
        return int(fallback[0]), int(fallback[1]), fallback_error, float(fallback[2]), True

    return int(full_rank), int(full_rank), float("inf"), 1.0, True


def _progressive_results_dir(save_dir, error_budget):
    return os.path.join(save_dir, f"results_progressive_budget_{error_budget}")


def _progressive_target_results_dir(save_dir, target_kv_ratio):
    return os.path.join(save_dir, f"results_progressive_target_{target_kv_ratio}")


def _teacher_forced_results_dir(save_dir):
    return os.path.join(save_dir, "results")


def _finite_json_float(value):
    return float(value) if np.isfinite(value) else None


def _grid_search_common(
    lm,
    args,
    dataloader,
    bases_dir,
    logger,
    model_family,
):
    """Common implementation for grid search across model families."""
    logger.info(f"Starting grid search for {model_family.upper()}...")

    # Get batch size from args (default to 4 for grid search)
    batch_size = getattr(args, 'batch_size_grid_search', 4)
    logger.info(f"Using batch size: {batch_size}")
    grid_search_mode = getattr(args, "grid_search_mode", "teacher_forced")
    if grid_search_mode not in {"teacher_forced", "progressive", "progressive_target"}:
        raise ValueError(f"Unknown grid_search_mode: {grid_search_mode}")
    progressive_mode = grid_search_mode in {"progressive", "progressive_target"}
    progressive_target_mode = grid_search_mode == "progressive_target"
    logger.info(f"Grid search mode: {grid_search_mode}")
    if progressive_target_mode:
        logger.info(f"Progressive target KV ratio: {args.target_kv_ratio}")
    elif progressive_mode:
        logger.info(f"Progressive error budget: {args.error_budget}")

    model = lm.model
    dev = lm.device
    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers
    num_layers = len(layers)
    
    if model_family == "llama":
        DecoderLayer = LlamaLearnedQRAttnDecoderLayer
    elif model_family == "qwen":
        DecoderLayer = Qwen3LearnedQRAttnDecoderLayer
    elif model_family == "phi3":
        DecoderLayer = Phi3LearnedQRAttnDecoderLayer
    else:
        raise ValueError(f"Unknown model family: {model_family}")

    # Use the model's native dtype (bfloat16 or float16) instead of hardcoding
    dtype = next(model.parameters()).dtype
    hidden_size = model.config.hidden_size
    full_rank = full_kv_rank(model.config)
    start_layer = max(0, getattr(args, "start_layer", 0))
    end_layer = getattr(args, "end_layer", num_layers)
    if model_family == "qwen" and end_layer == 32:
        # Preserve the legacy CLI default for Llama, but expand Qwen to its real layer count.
        end_layer = num_layers
    end_layer = min(end_layer, num_layers)
    if start_layer >= end_layer:
        raise ValueError(f"Invalid layer range: start_layer={start_layer}, end_layer={end_layer}")

    # ================================================================
    # Phase 1: Capture inputs to the first layer only. We then propagate
    # original layer outputs forward one layer at a time on CPU, which
    # avoids allocating an input tensor for every layer simultaneously.
    # ================================================================
    logger.info("Phase 1: Capturing first-layer inputs from the original model...")
    inps = torch.zeros((args.nsamples, lm.seqlen, hidden_size), dtype=dtype)
    captured = {"count": 0, "attention_mask": None, "position_ids": None}

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    class Catcher(nn.Module):
        def __init__(self, module, inputs):
            super().__init__()
            self.module = module
            self.inputs = inputs
            if hasattr(module, "attention_type"):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            sample_idx = captured["count"]
            if sample_idx < args.nsamples:
                self.inputs[sample_idx] = inp.squeeze(0).detach().cpu().to(dtype)
            if captured["attention_mask"] is None:
                attention_mask = kwargs.get("attention_mask")
                position_ids = kwargs.get("position_ids")
                captured["attention_mask"] = attention_mask.detach().cpu() if attention_mask is not None else None
                captured["position_ids"] = position_ids.detach().cpu() if position_ids is not None else None
            raise ValueError

    layers[0] = Catcher(layers[0], inps)

    with torch.no_grad():
        for batch in dataloader:
            if captured["count"] >= args.nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
            captured["count"] += 1

    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    _empty_cuda_cache()

    attention_mask = captured["attention_mask"]
    position_ids = captured["position_ids"]

    logger.info(f"Captured first-layer inputs for {captured['count']} samples.")

    # ================================================================
    # Phase 2: Propagate original outputs layer-by-layer, evaluating the
    # requested range without keeping inputs for every layer in memory.
    # ================================================================
    rank_k_list = args.rank_k_list if hasattr(args, 'rank_k_list') and args.rank_k_list else [920, 816, 712, 608, 512]
    rank_v_list = args.rank_v_list if hasattr(args, 'rank_v_list') and args.rank_v_list else [920, 816, 712, 608, 512]
    rank_k_list_sorted = sorted(rank_k_list, reverse=True)
    rank_v_list_sorted = sorted(rank_v_list)
    num_batches = (args.nsamples + batch_size - 1) // batch_size

    all_errors_dict = {}
    selected_config = [[int(full_rank), int(full_rank)] for _ in range(num_layers)] if progressive_mode else None
    selected_errors = {} if progressive_mode else None
    selected_costs = {} if progressive_mode else None

    evaluated_layers = max(0, end_layer - start_layer)
    fixed_full_rank_layers = num_layers - evaluated_layers
    target_total_ratio = getattr(args, "target_kv_ratio", 1.0) * num_layers
    remaining_target_ratio = target_total_ratio - fixed_full_rank_layers
    if progressive_target_mode:
        if remaining_target_ratio <= 0:
            logger.warning(
                f"Target KV ratio {args.target_kv_ratio:.4f} is impossible with "
                f"{fixed_full_rank_layers} layers outside the searched range kept full-rank. "
                "The selector will use the smallest available ranks in searched layers."
            )
        else:
            logger.info(
                f"Progressive target budget over searched layers: "
                f"{remaining_target_ratio:.4f} ratio-points for {evaluated_layers} layers"
            )

    for i in range(end_layer):
        layer = layers[i].to(dev)
        layer_device = _get_module_device(layer)
        evaluate_layer = i >= start_layer
        save_dir = f"{bases_dir}/layer_{i}"
        need_next_inputs = i < end_layer - 1
        next_inps = torch.empty_like(inps) if need_next_inputs else None
        propagate_original_outputs = need_next_inputs and (not progressive_mode or not evaluate_layer)

        basis_entries = []
        numerator_sq = {}
        denominator_sq = 0.0
        hr_has_nan = False
        nonfinite_lr_logged = set()
        input_norm_sq = 0.0
        errors = None

        if evaluate_layer:
            os.makedirs(save_dir, exist_ok=True)
            errors = np.full((len(rank_k_list_sorted), len(rank_v_list_sorted)), np.nan, dtype=float)
            for ik, rank_k in enumerate(rank_k_list_sorted):
                for iv, rank_v in enumerate(rank_v_list_sorted):
                    rank_dir_keys = f"{save_dir}/KEYS/RANK_{rank_k}"
                    rank_dir_values = f"{save_dir}/VALUES/RANK_{rank_v}"
                    key_path = f"{rank_dir_keys}/basis_kq.pt"
                    value_path = f"{rank_dir_values}/basis_v.pt"
                    if rank_k == full_rank:
                        basis_kq = torch.eye(full_rank // lm.model.config.num_key_value_heads)
                    elif os.path.exists(key_path):
                        basis_kq = torch.load(key_path, weights_only=True)
                    else:
                        logger.warning(f"Layer {i}: rank_k={rank_k} does not exist. Skipping...")
                        continue
                    if rank_v == full_rank:
                        head_dim = full_rank // lm.model.config.num_key_value_heads
                        basis_v = torch.eye(head_dim).repeat(lm.model.config.num_key_value_heads, 1, 1)
                    elif os.path.exists(value_path):
                        basis_v = torch.load(value_path, weights_only=True)
                    else:
                        logger.warning(f"Layer {i}: rank_v={rank_v} does not exist. Skipping...")
                        continue
                    basis_entries.append((ik, iv, rank_k, rank_v, basis_kq, basis_v))
                    numerator_sq[(ik, iv)] = 0.0

            logger.info(f"Layer {i}: Computing reference outputs and reconstruction errors...")

        with torch.no_grad():
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, args.nsamples)

                inp_batch = inps[start_idx:end_idx].to(layer_device, dtype=dtype)
                kwargs_hr = build_layer_kwargs(
                    inp_batch, layer, attention_mask, position_ids,
                    i, model_family, lm.model.config
                )
                output_hr_batch = _extract_hidden_states(layer(inp_batch, **kwargs_hr))

                if propagate_original_outputs:
                    next_inps[start_idx:end_idx] = output_hr_batch.detach().cpu()

                if evaluate_layer:
                    input_norm_sq += inp_batch.float().square().sum().item()
                    hr_has_nan = hr_has_nan or torch.isnan(output_hr_batch).any().item()
                    output_hr_batch_f32 = output_hr_batch.float()
                    denominator_sq += output_hr_batch_f32.square().sum().item()

                    for ik, iv, rank_k, rank_v, basis_kq, basis_v in basis_entries:
                        qlayer = DecoderLayer(
                            layer, args, basis_kq, rank_k, basis_v, rank_v, lm.model.config, i,
                            logger=logger
                        ).to(layer_device).to(dtype)
                        kwargs_lr = build_layer_kwargs(
                            inp_batch, qlayer, attention_mask, position_ids,
                            i, model_family, lm.model.config
                        )
                        output_lr_batch = _extract_hidden_states(qlayer(inp_batch, **kwargs_lr))
                        if not torch.isfinite(output_lr_batch).all():
                            key = (rank_k, rank_v)
                            if key not in nonfinite_lr_logged:
                                logger.warning(
                                    f"Layer {i}: compressed output is non-finite for "
                                    f"rank_k={rank_k}, rank_v={rank_v}, batch={batch_idx}"
                                )
                                nonfinite_lr_logged.add(key)
                        diff = output_hr_batch_f32 - output_lr_batch.float()
                        numerator_sq[(ik, iv)] += diff.square().sum().item()

                        del qlayer, kwargs_lr, output_lr_batch, diff
                        _empty_cuda_cache()

                    del output_hr_batch_f32

                del kwargs_hr, output_hr_batch, inp_batch

        if evaluate_layer:
            hr_norm = denominator_sq ** 0.5
            input_norm = input_norm_sq ** 0.5
            logger.info(
                f"Layer {i}: HR output norm={hr_norm:.4f}, has_nan={hr_has_nan}, input_norm={input_norm:.4f}"
            )

            for ik, iv, rank_k, rank_v, basis_kq, basis_v in basis_entries:
                if denominator_sq > 0:
                    err = (numerator_sq[(ik, iv)] ** 0.5) / (denominator_sq ** 0.5)
                else:
                    err = float("nan")
                errors[ik, iv] = float(err)
                logger.info(f"Layer {i}: rank_k={rank_k}, rank_v={rank_v}, error={err:.6f}")
                del basis_kq, basis_v

            all_errors_dict[i] = errors.copy()
            basis_entries.clear()

            if progressive_mode:
                if progressive_target_mode:
                    remaining_layers = max(1, end_layer - i)
                    layer_target_ratio = remaining_target_ratio / remaining_layers
                    selected_rank_k, selected_rank_v, selected_error, selected_cost, used_fallback = _select_rank_for_target(
                        errors,
                        rank_k_list_sorted,
                        rank_v_list_sorted,
                        full_rank,
                        layer_target_ratio,
                    )
                    remaining_target_ratio -= selected_cost
                    selected_costs[i] = selected_cost
                    if used_fallback:
                        logger.warning(
                            f"Layer {i}: no finite rank pair fit target ratio {layer_target_ratio:.4f}; "
                            f"selected smallest available cost rank_k={selected_rank_k}, "
                            f"rank_v={selected_rank_v}, cost={selected_cost:.4f}, error={selected_error:.6f}"
                        )
                    else:
                        logger.info(
                            f"Layer {i}: selected target ranks rank_k={selected_rank_k}, "
                            f"rank_v={selected_rank_v}, cost={selected_cost:.4f}, "
                            f"target={layer_target_ratio:.4f}, error={selected_error:.6f}"
                        )
                else:
                    selected_rank_k, selected_rank_v, selected_error, used_full_rank = _select_rank_under_budget(
                        errors,
                        rank_k_list_sorted,
                        rank_v_list_sorted,
                        args.error_budget,
                        full_rank,
                    )
                    selected_cost = _rank_cost_ratio(selected_rank_k, selected_rank_v, full_rank)
                    selected_costs[i] = selected_cost
                    if used_full_rank:
                        logger.warning(
                            f"Layer {i}: no finite rank pair satisfied budget {args.error_budget:.6f}; "
                            f"propagating full-rank output (best finite error={selected_error:.6f})"
                        )
                    else:
                        logger.info(
                            f"Layer {i}: selected progressive ranks "
                            f"rank_k={selected_rank_k}, rank_v={selected_rank_v}, error={selected_error:.6f}"
                        )
                selected_config[i] = [selected_rank_k, selected_rank_v]
                selected_errors[i] = selected_error

                if need_next_inputs:
                    if selected_rank_k == full_rank and selected_rank_v == full_rank:
                        logger.info(f"Layer {i}: propagating original full-rank outputs")
                        with torch.no_grad():
                            for batch_idx in range(num_batches):
                                start_idx = batch_idx * batch_size
                                end_idx = min((batch_idx + 1) * batch_size, args.nsamples)
                                inp_batch = inps[start_idx:end_idx].to(layer_device, dtype=dtype)
                                kwargs_hr = build_layer_kwargs(
                                    inp_batch, layer, attention_mask, position_ids,
                                    i, model_family, lm.model.config
                                )
                                output_hr_batch = _extract_hidden_states(layer(inp_batch, **kwargs_hr))
                                next_inps[start_idx:end_idx] = output_hr_batch.detach().cpu()
                                del kwargs_hr, output_hr_batch, inp_batch
                    else:
                        rank_dir_keys = f"{save_dir}/KEYS/RANK_{selected_rank_k}"
                        rank_dir_values = f"{save_dir}/VALUES/RANK_{selected_rank_v}"
                        basis_kq = torch.load(f"{rank_dir_keys}/basis_kq.pt", weights_only=True)
                        basis_v = torch.load(f"{rank_dir_values}/basis_v.pt", weights_only=True)
                        qlayer = DecoderLayer(
                            layer, args, basis_kq, selected_rank_k, basis_v, selected_rank_v,
                            lm.model.config, i, logger=logger
                        ).to(layer_device).to(dtype)
                        qlayer.eval()
                        logger.info(f"Layer {i}: propagating selected compressed outputs")
                        with torch.no_grad():
                            for batch_idx in range(num_batches):
                                start_idx = batch_idx * batch_size
                                end_idx = min((batch_idx + 1) * batch_size, args.nsamples)
                                inp_batch = inps[start_idx:end_idx].to(layer_device, dtype=dtype)
                                kwargs_lr = build_layer_kwargs(
                                    inp_batch, qlayer, attention_mask, position_ids,
                                    i, model_family, lm.model.config
                                )
                                output_lr_batch = _extract_hidden_states(qlayer(inp_batch, **kwargs_lr))
                                next_inps[start_idx:end_idx] = output_lr_batch.detach().cpu()
                                del kwargs_lr, output_lr_batch, inp_batch
                        del qlayer, basis_kq, basis_v
                        _empty_cuda_cache()

        if need_next_inputs:
            del inps
            inps = next_inps

        layers[i] = layer.cpu()
        del layer
        _empty_cuda_cache()

    # Compute global min/max for consistent color scaling
    global_min = np.inf
    global_max = -np.inf
    for layer_errors in all_errors_dict.values():
        valid_errors = layer_errors[~np.isnan(layer_errors)]
        if len(valid_errors) > 0:
            global_min = min(global_min, np.min(valid_errors))
            global_max = max(global_max, np.max(valid_errors))

    logger.info(f"Global error range: [{global_min:.6f}, {global_max:.6f}]")
    if not np.isfinite(global_min) or not np.isfinite(global_max):
        logger.warning("No finite grid-search errors found; using fallback heatmap range [0, 1]")
        global_min, global_max = 0.0, 1.0

    # Save heatmaps with consistent color scale
    for i in range(len(layers)):
        if i not in all_errors_dict:
            continue
            
        errors = all_errors_dict[i]
        rank_k_list_sorted = sorted(rank_k_list, reverse=True)
        rank_v_list_sorted = sorted(rank_v_list)
        save_dir = f"{bases_dir}/layer_{i}"
        if progressive_target_mode:
            results_dir = _progressive_target_results_dir(save_dir, args.target_kv_ratio)
        elif progressive_mode:
            results_dir = _progressive_results_dir(save_dir, args.error_budget)
        else:
            results_dir = _teacher_forced_results_dir(save_dir)
        os.makedirs(results_dir, exist_ok=True)

        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            im = ax.imshow(errors, aspect='auto', cmap='YlOrRd', vmin=global_min, vmax=global_max)
            ax.set_xticks(range(len(rank_v_list_sorted)))
            ax.set_xticklabels(rank_v_list_sorted)
            ax.set_yticks(range(len(rank_k_list_sorted)))
            ax.set_yticklabels(rank_k_list_sorted)
            ax.set_xlabel('Rank V')
            ax.set_ylabel('Rank K')
            ax.set_title(f'Layer {i} - LearnedQR Reconstruction Error')
            plt.colorbar(im, ax=ax, label='Relative Error')

            for ik in range(len(rank_k_list_sorted)):
                for iv in range(len(rank_v_list_sorted)):
                    val = errors[ik, iv]
                    if not np.isnan(val):
                        ax.text(iv, ik, f'{val:.4f}', ha='center', va='center', fontsize=8)

            plt.tight_layout()
            heatmap_path = os.path.join(results_dir, "error_heatmap.png")
            plt.savefig(heatmap_path, bbox_inches='tight', dpi=150)
            plt.close('all')

            npy_path = os.path.join(results_dir, "errors.npy")
            np.save(npy_path, errors)

            meta_path = os.path.join(results_dir, "meta.json")
            meta = {
                'rank_k_list': rank_k_list,
                'rank_v_list': rank_v_list,
                'heatmap': heatmap_path,
                'npy': npy_path,
                'global_min': float(global_min),
                'global_max': float(global_max),
                'grid_search_mode': grid_search_mode,
            }
            if progressive_mode:
                selected_rank_k, selected_rank_v = selected_config[i]
                meta.update({
                    'selected_rank_k': int(selected_rank_k),
                    'selected_rank_v': int(selected_rank_v),
                    'selected_error': _finite_json_float(selected_errors.get(i, float("nan"))),
                    'selected_cost_ratio': _finite_json_float(selected_costs.get(i, float("nan"))),
                })
                if progressive_target_mode:
                    meta['target_kv_ratio'] = float(args.target_kv_ratio)
                else:
                    meta['error_budget'] = float(args.error_budget)
            with open(meta_path, 'w') as fh:
                json.dump(meta, fh, indent=2)

            logger.info(f"Saved learned_qr error heatmap and results to {results_dir}")
        except Exception as e:
            logger.error(f"Failed to save results for layer {i}: {e}")

    print_grid_search_summary(all_errors_dict, rank_k_list, rank_v_list, logger)

    # Export comprehensive results to JSON
    results_summary = {
        "model": args.net,
        "model_family": model_family,
        "grid_search_mode": grid_search_mode,
        "rank_k_list": [int(rank) for rank in rank_k_list_sorted],
        "rank_v_list": [int(rank) for rank in rank_v_list_sorted],
        "global_error_range": [float(global_min), float(global_max)],
        "layers": {}
    }
    if progressive_mode:
        if progressive_target_mode:
            results_summary["target_kv_ratio"] = float(args.target_kv_ratio)
        else:
            results_summary["error_budget"] = float(args.error_budget)
        results_summary["selected_config"] = selected_config
        results_summary["selected_costs"] = {
            str(k): _finite_json_float(v) for k, v in selected_costs.items()
        }
        results_summary["actual_kv_ratio"] = float(
            sum(_rank_cost_ratio(rank_k, rank_v, full_rank) for rank_k, rank_v in selected_config) / num_layers
        )

    for i, errors in all_errors_dict.items():
        valid_mask = ~np.isnan(errors)
        if not valid_mask.any():
            continue
        min_idx = np.unravel_index(np.nanargmin(errors), errors.shape)
        results_summary["layers"][int(i)] = {
            "best_rank_k": int(sorted(rank_k_list, reverse=True)[min_idx[0]]),
            "best_rank_v": int(sorted(rank_v_list)[min_idx[1]]),
            "min_error": float(np.nanmin(errors)),
            "max_error": float(np.nanmax(errors)),
            "mean_error": float(np.nanmean(errors)),
            "errors_matrix": errors.tolist()
        }

    if progressive_target_mode:
        summary_suffix = f"_progressive_target_{args.target_kv_ratio}"
    elif progressive_mode:
        summary_suffix = f"_progressive_budget_{args.error_budget}"
    else:
        summary_suffix = ""
    summary_path = f"{bases_dir}/grid_search_summary{summary_suffix}_{args.net.replace('/', '_')}.json"
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    logger.info(f"Saved comprehensive summary to {summary_path}")

    if progressive_mode:
        if progressive_target_mode:
            config_base = os.path.join(bases_dir, f"progressive_config_target_{args.target_kv_ratio}")
        else:
            config_base = os.path.join(bases_dir, f"progressive_config_budget_{args.error_budget}")
        torch.save(selected_config, f"{config_base}.pt")
        actual_kv_ratio = sum(
            _rank_cost_ratio(rank_k, rank_v, full_rank) for rank_k, rank_v in selected_config
        ) / num_layers
        with open(f"{config_base}.json", "w") as f:
            payload = {
                "model": args.net,
                "model_family": model_family,
                "grid_search_mode": grid_search_mode,
                "rank_config": selected_config,
                "actual_kv_ratio": float(actual_kv_ratio),
                "selected_errors": {
                    str(k): _finite_json_float(v) for k, v in selected_errors.items()
                },
                "selected_costs": {
                    str(k): _finite_json_float(v) for k, v in selected_costs.items()
                },
            }
            if progressive_target_mode:
                payload["target_kv_ratio"] = float(args.target_kv_ratio)
            else:
                payload["error_budget"] = float(args.error_budget)
            json.dump(payload, f, indent=2)
        logger.info(f"Saved progressive rank config to {config_base}.pt/.json")

    model.config.use_cache = use_cache
    del inps
    _empty_cuda_cache()
    gc.collect()
    return


def grid_search_llama(lm, args, dataloader, bases_dir, logger=None):
    """Grid search for Llama aftermath_kv.models."""
    if "llama" not in args.net.lower():
        raise ValueError(f"Expected Llama model. Got: {args.net}")
    return _grid_search_common(lm, args, dataloader, bases_dir, logger, model_family="llama")


def grid_search_qwen(lm, args, dataloader, bases_dir, logger=None):
    """Grid search for Qwen3 aftermath_kv.models."""
    if "qwen" not in args.net.lower():
        raise ValueError(f"Expected Qwen model. Got: {args.net}")
    return _grid_search_common(lm, args, dataloader, bases_dir, logger, model_family="qwen")


def grid_search_phi3(lm, args, dataloader, bases_dir, logger=None):
    """Grid search for Phi-3-family models, including Phi-4."""
    return _grid_search_common(lm, args, dataloader, bases_dir, logger, model_family="phi3")


def grid_search(lm, args, dataloader, bases_dir, logger=None):
    """Legacy interface - auto-detects model family."""
    if "llama" in args.net.lower():
        return grid_search_llama(lm, args, dataloader, bases_dir, logger)
    elif "qwen" in args.net.lower():
        return grid_search_qwen(lm, args, dataloader, bases_dir, logger)
    elif "phi" in args.net.lower():
        return grid_search_phi3(lm, args, dataloader, bases_dir, logger)
    else:
        raise ValueError(f"Unknown model family for: {args.net}")
