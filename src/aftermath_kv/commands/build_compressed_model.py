"""
Build and save compressed LearnedQR model after grid search.

Supports multiple rank selection strategies:
1. uniform: Same fixed rank for all layers (user specifies rank_k and rank_v)
2. budget: Find best ranks per layer under error budget threshold
3. weighted_budget: Layer position-aware budget (early/late layers get tighter budgets)
4. pareto: Select from Pareto-optimal (error, rank) frontier per layer

This script:
1. Loads error matrices from grid_search results (for budget/adaptive/target)
2. Selects optimal ranks per layer based on chosen strategy
3. Loads trained bases from decomposed_bases/
4. Builds the shared low-rank causal language model
5. Saves it as a HuggingFace model

After running this, use eval/evaluate.py to evaluate the saved model.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig

import aftermath_kv.utils as utils
from aftermath_kv.decomposition.factors import load_factor
from aftermath_kv.models.attention_layout import projection_views
from aftermath_kv.runtime.loading import attention_head_dim, full_kv_rank

torch.backends.cudnn.benchmark = True


def find_best_ranks(errors, rank_k_list, rank_v_list, budget, logger, layer_idx,
                    weight_k=1.0, weight_v=1.0,
                    fallback_to_full_rank=False,
                    full_rank_k=None, full_rank_v=None):
    """Find best rank combination under error budget."""
    best_rank_k, best_rank_v = None, None
    min_weighted_rank = float('inf')
    fallback_rank_k, fallback_rank_v, fallback_error = None, None, float('inf')
    
    for ik, rank_k in enumerate(rank_k_list):
        for iv, rank_v in enumerate(rank_v_list):
            err = errors[ik, iv]
            if np.isnan(err):
                continue
            
            if err < fallback_error:
                fallback_error = err
                fallback_rank_k = rank_k
                fallback_rank_v = rank_v
            
            if err <= budget:
                weighted_rank = weight_k * rank_k + weight_v * rank_v
                if weighted_rank < min_weighted_rank:
                    min_weighted_rank = weighted_rank
                    best_rank_k = rank_k
                    best_rank_v = rank_v
    
    if best_rank_k is None:
        if fallback_to_full_rank:
            if full_rank_k is None or full_rank_v is None:
                raise ValueError("Full-rank fallback requested but full ranks are not provided")
            logger.warning(
                f"Layer {layer_idx}: No combination under budget {budget:.4f}. "
                f"Using full-rank fallback (rank_k={full_rank_k}, rank_v={full_rank_v})"
            )
            return full_rank_k, full_rank_v

        logger.warning(
            f"Layer {layer_idx}: No combination under budget {budget:.4f}. "
            f"Using best available (error={fallback_error:.4f})"
        )
        return fallback_rank_k, fallback_rank_v
    
    return best_rank_k, best_rank_v


def build_learned_qr_config_uniform(rank_k, rank_v, num_layers, logger):
    """Uniform: same fixed rank for all layers."""
    logger.info(f"Uniform strategy: rank_k={rank_k}, rank_v={rank_v} for all {num_layers} layers")
    learned_qr_config = [[rank_k, rank_v] for _ in range(num_layers)]
    return learned_qr_config


def build_learned_qr_config_budget(bases_dir, error_budget, num_layers, logger,
                               fallback_to_full_rank=False,
                               full_rank_k=None, full_rank_v=None):
    """Budget: find best ranks per layer under error budget threshold."""
    learned_qr_config = []
    
    for i in range(num_layers):
        save_dir = f"{bases_dir}/layer_{i}"
        results_dir = os.path.join(save_dir, "results")
        npy_path = os.path.join(results_dir, "errors.npy")
        meta_path = os.path.join(results_dir, "meta.json")
        
        if not os.path.exists(npy_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(f"Grid search results not found for layer {i}.")
        
        errors = np.load(npy_path)
        with open(meta_path) as fh:
            meta = json.load(fh)
        
        rank_k_list = sorted(meta['rank_k_list'], reverse=True)
        rank_v_list = sorted(meta['rank_v_list'])
        
        best_rank_k, best_rank_v = find_best_ranks(
            errors, rank_k_list, rank_v_list, error_budget, logger, i,
            fallback_to_full_rank=fallback_to_full_rank,
            full_rank_k=full_rank_k,
            full_rank_v=full_rank_v,
        )
        learned_qr_config.append([best_rank_k, best_rank_v])
        logger.info(f"Layer {i}: rank_k={best_rank_k}, rank_v={best_rank_v}")
    
    return learned_qr_config


def build_learned_qr_config_weighted_budget(bases_dir, error_budget, num_layers, logger,
                                        fallback_to_full_rank=False,
                                        full_rank_k=None, full_rank_v=None):
    """
    Weighted budget: Layer position-aware error budget.
    
    Early layers (0-4) and late layers (28-31) get tighter budgets (less compression)
    because they tend to be more sensitive. Middle layers get looser budgets.
    
    This is based on empirical observations that first and last layers
    have outsized impact on model quality.
    """
    # Create layer weights (higher = tighter budget = less compression)
    layer_weights = np.ones(num_layers)
    
    # Early layers: tighter budget (weight 1.5-2.0)
    for i in range(min(4, num_layers)):
        layer_weights[i] = 2.0 - (i * 0.25)  # 2.0, 1.75, 1.5, 1.25
    
    # Late layers: tighter budget
    for i in range(max(0, num_layers - 4), num_layers):
        dist_from_end = num_layers - 1 - i
        layer_weights[i] = 2.0 - (dist_from_end * 0.25)
    
    # Normalize so average weight is 1
    layer_weights = layer_weights / layer_weights.mean()
    
    # Compute per-layer budgets (inverse relationship: higher weight = lower budget)
    layer_budgets = error_budget / layer_weights
    
    logger.info("Weighted budget allocation (early/late layers get tighter budgets):")
    for i, (w, b) in enumerate(zip(layer_weights, layer_budgets, strict=False)):
        logger.info(f"  Layer {i}: weight={w:.2f}, budget={b:.4f}")
    
    learned_qr_config = []
    for i in range(num_layers):
        results_dir = f"{bases_dir}/layer_{i}/results"
        errors = np.load(f"{results_dir}/errors.npy")
        with open(f"{results_dir}/meta.json") as f:
            meta = json.load(f)
        
        rank_k_list = sorted(meta['rank_k_list'], reverse=True)
        rank_v_list = sorted(meta['rank_v_list'])
        
        best_k, best_v = find_best_ranks(
            errors, rank_k_list, rank_v_list, layer_budgets[i], logger, i,
            fallback_to_full_rank=fallback_to_full_rank,
            full_rank_k=full_rank_k,
            full_rank_v=full_rank_v,
        )
        learned_qr_config.append([best_k, best_v])
    
    return learned_qr_config


def build_learned_qr_config_pareto(bases_dir, error_budget, num_layers, logger):
    """
    Pareto: Select from Pareto-optimal frontier per layer.
    
    For each layer, compute the Pareto frontier of (error, total_rank) pairs,
    then select the point on the frontier that's just under the error budget.
    
    This is more principled than just minimizing rank - it considers
    the tradeoff between error and compression.
    """
    logger.info(f"Pareto strategy with error budget {error_budget}")
    learned_qr_config = []
    
    for i in range(num_layers):
        results_dir = f"{bases_dir}/layer_{i}/results"
        errors = np.load(f"{results_dir}/errors.npy")
        with open(f"{results_dir}/meta.json") as f:
            meta = json.load(f)
        
        rank_k_list = sorted(meta['rank_k_list'], reverse=True)
        rank_v_list = sorted(meta['rank_v_list'])
        
        # Collect all valid (error, rank_k, rank_v, total_rank) points
        points = []
        for ik, rk in enumerate(rank_k_list):
            for iv, rv in enumerate(rank_v_list):
                err = errors[ik, iv]
                if not np.isnan(err):
                    points.append({
                        'error': err,
                        'rank_k': rk,
                        'rank_v': rv,
                        'total_rank': rk + rv
                    })
        
        # Compute Pareto frontier: keep points where no other point
        # has both lower error AND lower total_rank
        pareto = []
        for p in points:
            is_dominated = False
            for q in points:
                if q['error'] < p['error'] and q['total_rank'] < p['total_rank']:
                    is_dominated = True
                    break
            if not is_dominated:
                pareto.append(p)
        
        # Sort Pareto frontier by error (ascending)
        pareto.sort(key=lambda x: x['error'])
        
        # Find the point on Pareto frontier just under budget with min rank
        best = None
        for p in pareto:
            if p['error'] <= error_budget:
                if best is None or p['total_rank'] < best['total_rank']:
                    best = p
        
        if best is None:
            # No point under budget, use lowest error point
            best = min(pareto, key=lambda x: x['error'])
            logger.warning(f"Layer {i}: No Pareto point under budget, using min error")
        
        learned_qr_config.append([best['rank_k'], best['rank_v']])
        logger.info(f"Layer {i}: rank_k={best['rank_k']}, rank_v={best['rank_v']}, "
                   f"error={best['error']:.4f} (Pareto frontier size: {len(pareto)})")
    
    return learned_qr_config


def build_learned_qr_config_progressive(bases_dir, error_budget, num_layers, logger):
    """Load ranks selected by progressive grid search for a specific budget."""
    config_pt = Path(bases_dir) / f"progressive_config_budget_{error_budget}.pt"
    config_json = Path(bases_dir) / f"progressive_config_budget_{error_budget}.json"

    if config_pt.exists():
        learned_qr_config = torch.load(config_pt, map_location="cpu", weights_only=True)
    elif config_json.exists():
        with open(config_json) as f:
            payload = json.load(f)
        learned_qr_config = payload.get("rank_config", payload)
    else:
        raise FileNotFoundError(
            f"Progressive grid-search config not found for budget {error_budget}. "
            f"Expected {config_pt} or {config_json}."
        )

    if len(learned_qr_config) != num_layers:
        raise ValueError(
            f"Progressive config has {len(learned_qr_config)} layers, but model expects {num_layers}"
        )

    learned_qr_config = [[int(rank_k), int(rank_v)] for rank_k, rank_v in learned_qr_config]
    logger.info(f"Loaded progressive rank config from {config_pt if config_pt.exists() else config_json}")
    for i, (rank_k, rank_v) in enumerate(learned_qr_config):
        logger.info(f"Layer {i}: rank_k={rank_k}, rank_v={rank_v}")
    return learned_qr_config


def build_learned_qr_config_progressive_target(
    bases_dir, target_kv_ratio, num_layers, logger, full_rank
):
    """Load ranks selected by progressive target-ratio grid search."""
    target_kv_ratio_str = f"{float(target_kv_ratio):g}"
    config_pt = Path(bases_dir) / f"progressive_config_target_{target_kv_ratio_str}.pt"
    config_json = Path(bases_dir) / f"progressive_config_target_{target_kv_ratio_str}.json"

    if config_pt.exists():
        learned_qr_config = torch.load(config_pt, map_location="cpu", weights_only=True)
    elif config_json.exists():
        with open(config_json) as f:
            payload = json.load(f)
        learned_qr_config = payload.get("rank_config", payload)
    else:
        raise FileNotFoundError(
            f"Progressive target grid-search config not found for target_kv_ratio {target_kv_ratio}. "
            f"Expected {config_pt} or {config_json}."
        )

    if len(learned_qr_config) != num_layers:
        raise ValueError(
            f"Progressive target config has {len(learned_qr_config)} layers, but model expects {num_layers}"
        )

    learned_qr_config = [[int(rank_k), int(rank_v)] for rank_k, rank_v in learned_qr_config]
    actual_ratio = sum(rank_k + rank_v for rank_k, rank_v in learned_qr_config) / (
        2 * full_rank * num_layers
    )
    if config_json.exists():
        with open(config_json) as f:
            recorded_ratio = json.load(f).get("actual_kv_ratio")
        if recorded_ratio is not None and not np.isclose(recorded_ratio, actual_ratio):
            raise ValueError(
                "Progressive target config was selected with incompatible model dimensions: "
                f"recorded ratio={recorded_ratio:.4f}, recomputed ratio={actual_ratio:.4f}. "
                "Rerun the LearnedQR select stage before building."
            )
    logger.info(f"Loaded progressive target rank config from {config_pt if config_pt.exists() else config_json}")
    for i, (rank_k, rank_v) in enumerate(learned_qr_config):
        logger.info(f"Layer {i}: rank_k={rank_k}, rank_v={rank_v}")
    return learned_qr_config


def build_learned_qr_config(bases_dir, args, num_layers, logger,
                        full_rank_k=None, full_rank_v=None):
    """Select optimal ranks based on strategy."""
    strategy = args.strategy
    
    if strategy == "uniform":
        return build_learned_qr_config_uniform(
            args.rank_k, args.rank_v, num_layers, logger
        )
    elif strategy == "budget":
        return build_learned_qr_config_budget(
            bases_dir,
            args.error_budget,
            num_layers,
            logger,
            fallback_to_full_rank=args.full_rank_fallback,
            full_rank_k=full_rank_k,
            full_rank_v=full_rank_v,
        )
    elif strategy == "weighted_budget":
        return build_learned_qr_config_weighted_budget(
            bases_dir,
            args.error_budget,
            num_layers,
            logger,
            fallback_to_full_rank=args.full_rank_fallback,
            full_rank_k=full_rank_k,
            full_rank_v=full_rank_v,
        )
    elif strategy == "pareto":
        return build_learned_qr_config_pareto(
            bases_dir, args.error_budget, num_layers, logger
        )
    elif strategy == "progressive":
        return build_learned_qr_config_progressive(
            bases_dir, args.error_budget, num_layers, logger
        )
    elif strategy == "progressive_target":
        return build_learned_qr_config_progressive_target(
            bases_dir, args.target_kv_ratio, num_layers, logger, full_rank_k
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def force_full_rank_keys(learned_qr_config, full_rank_k, logger):
    """Override the selected config so keys stay uncompressed in every layer."""
    logger.info(
        f"Full-rank keys enabled: forcing rank_k={full_rank_k} for all {len(learned_qr_config)} layers "
        "while keeping the selected value ranks."
    )
    return [[full_rank_k, rank_v] for _, rank_v in learned_qr_config]


def parse_layer_indices(layer_list_str):
    """Parse a comma-separated layer index list into sorted unique integers."""
    if not layer_list_str:
        return []

    indices = set()
    for part in str(layer_list_str).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            idx = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid layer index '{part}' in --full_rank_layers") from exc
        if idx < 0:
            raise ValueError(f"Layer indices must be non-negative, got {idx}")
        indices.add(idx)
    return sorted(indices)


def force_full_rank_layers(learned_qr_config, full_rank_k, full_rank_v, layer_indices, logger):
    """Override selected layers so both K and V stay uncompressed."""
    if not layer_indices:
        return learned_qr_config

    config = [list(layer_cfg) for layer_cfg in learned_qr_config]
    valid_indices = []
    for idx in layer_indices:
        if idx >= len(config):
            logger.warning(
                f"Ignoring full-rank override for layer {idx}: model has only {len(config)} layers"
            )
            continue
        config[idx] = [full_rank_k, full_rank_v]
        valid_indices.append(idx)

    if valid_indices:
        logger.info(
            "Full-rank layer override enabled for layers: "
            f"{valid_indices} (forcing rank_k={full_rank_k}, rank_v={full_rank_v})"
        )
    return config


def save_learned_qr_model(model_path, bases_dir, learned_qr_config, save_dir, cache_dir, logger, revision=None):
    """
    Build and save the LearnedQRAttn model for the requested architecture.
    
    When rank equals full dimension, uses identity projection (original weights).
    Otherwise, loads trained bases and applies compression.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    logger.info(f"Building LearnedQRAttn model with config: {learned_qr_config}")
    logger.info("Building model on CPU (will be loaded to GPU during evaluation)")
    
    # Load original model on CPU
    logger.info(f"Loading original model from {model_path}")
    original_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=(torch.bfloat16 if "phi" in model_path.lower() else torch.float16),
        device_map='cpu',
        cache_dir=cache_dir,
        revision=revision,
    )
    
    config = AutoConfig.from_pretrained(
        model_path,
        attn_implementation="eager",
        cache_dir=cache_dir,
        revision=revision,
    )

    storage_dtype = torch.bfloat16 if config.model_type == "phi3" else torch.float16

    from aftermath_kv.runtime.loading import load_low_rank_model

    model = load_low_rank_model(
        model_path,
        config=config,
        rank_config=learned_qr_config,
        device_map='cpu',
        torch_dtype=storage_dtype,
        cache_dir=cache_dir,
        revision=revision,
    )
    
    layers = model.model.layers
    orig_layers = original_model.model.layers
    bias = bool(getattr(config, "attention_bias", False))
    
    # Get model dimensions
    num_key_value_heads = config.num_key_value_heads
    num_attention_heads = config.num_attention_heads
    num_key_value_groups = num_attention_heads // num_key_value_heads
    head_dim = attention_head_dim(config)
    
    logger.info(f"Model config: num_kv_heads={num_key_value_heads}, "
                f"num_attn_heads={num_attention_heads}, groups={num_key_value_groups}, "
                f"head_dim={head_dim}")
    logger.info("Building compressed weights from bases...")
    
    # Full rank = no compression
    full_rank = head_dim * num_key_value_heads
    logger.info(f"Full rank (no compression): {full_rank}")
    
    # Track how many layers use identity projection
    identity_k_count = 0
    identity_v_count = 0
    
    # Load trained bases and build compressed layers
    for i in range(len(layers)):
        rank_k, rank_v = learned_qr_config[i]
        
        # Get original layer weights
        orig_layer = orig_layers[i]
        source_views = projection_views(orig_layer.self_attn)
        org_weight_k = source_views.k_weight.data.cpu().to(storage_dtype)
        org_bias_k = source_views.k_bias.data.cpu().to(storage_dtype) if source_views.k_bias is not None else None
        org_weight_v = source_views.v_weight.data.cpu().to(storage_dtype)
        org_bias_v = source_views.v_bias.data.cpu().to(storage_dtype) if source_views.v_bias is not None else None
        org_weight_out = orig_layer.self_attn.o_proj.weight.data.cpu().to(storage_dtype)
        org_bias_out = orig_layer.self_attn.o_proj.bias.data.cpu().to(storage_dtype) if bias else None
        
        k_per_head = rank_k // num_key_value_heads
        v_per_head = rank_v // num_key_value_heads
        
        # ===== K PROJECTION =====
        if rank_k == full_rank:
            # Full rank: use original weights with identity projection
            identity_k_count += 1
            layers[i].self_attn.k_proj_low.weight.data = org_weight_k.clone()
            if bias and org_bias_k is not None:
                layers[i].self_attn.k_proj_low.bias.data = org_bias_k.clone()
            # k_proj_up is identity: [head_dim, head_dim]
            layers[i].self_attn.k_proj_up.weight.data = torch.eye(
                head_dim, dtype=storage_dtype, device='cpu'
            )
        else:
            # Load basis and apply compression
            layer_dir = f"{bases_dir}/layer_{i}"
            key_factor = load_factor(
                f"{layer_dir}/KEYS/RANK_{rank_k}/basis_kq.pt", rank=k_per_head
            ).to(dtype=storage_dtype)
            if key_factor.encoder.ndim != 2:
                raise ValueError("The low-rank runtime currently requires one shared key factor")
            key_encoder = key_factor.encoder
            key_decoder = key_factor.decoder
            
            for h in range(num_key_value_heads):
                layers[i].self_attn.k_proj_low.weight.data[h*k_per_head:(h+1)*k_per_head, :] = torch.matmul(
                    key_encoder.t(), org_weight_k[h*head_dim:(h+1)*head_dim, :]
                )
                if bias and org_bias_k is not None:
                    layers[i].self_attn.k_proj_low.bias.data[h*k_per_head:(h+1)*k_per_head] = torch.matmul(
                        key_encoder.t(), org_bias_k[h*head_dim:(h+1)*head_dim]
                    )
            layers[i].self_attn.k_proj_up.weight.data = key_decoder.t().contiguous()
        
        # ===== V PROJECTION =====
        if rank_v == full_rank:
            # Full rank: use original weights with identity projection
            identity_v_count += 1
            layers[i].self_attn.v_proj_low.weight.data = org_weight_v.clone()
            if bias and org_bias_v is not None:
                layers[i].self_attn.v_proj_low.bias.data = org_bias_v.clone()
            # o_proj_up is just the original o_proj (no basis transformation needed)
            layers[i].self_attn.o_proj_up.weight.data = org_weight_out.clone()
            if bias and org_bias_out is not None:
                layers[i].self_attn.o_proj_up.bias.data = org_bias_out.clone()
        else:
            # Load basis and apply compression
            layer_dir = f"{bases_dir}/layer_{i}"
            value_factor = load_factor(
                f"{layer_dir}/VALUES/RANK_{rank_v}/basis_v.pt", rank=v_per_head
            ).to(dtype=storage_dtype)
            if value_factor.encoder.ndim == 2:
                value_factor.encoder = value_factor.encoder.unsqueeze(0).expand(num_key_value_heads, -1, -1)
                value_factor.decoder = value_factor.decoder.unsqueeze(0).expand(num_key_value_heads, -1, -1)
            
            for h in range(num_key_value_heads):
                value_encoder = value_factor.encoder[h]
                
                # v_proj_low: compress V using per-head basis
                layers[i].self_attn.v_proj_low.weight.data[h*v_per_head:(h+1)*v_per_head, :] = torch.matmul(
                    value_encoder.t(), org_weight_v[h*head_dim:(h+1)*head_dim, :]
                )
                if bias and org_bias_v is not None:
                    layers[i].self_attn.v_proj_low.bias.data[h*v_per_head:(h+1)*v_per_head] = torch.matmul(
                        value_encoder.t(), org_bias_v[h*head_dim:(h+1)*head_dim]
                    )
            
            # O projection with basis transformation
            for h in range(num_key_value_heads):
                value_decoder_t = value_factor.decoder[h].t()
                for g in range(num_key_value_groups):
                    idx = h * num_key_value_groups + g
                    layers[i].self_attn.o_proj_up.weight.data[:, idx*v_per_head:(idx+1)*v_per_head] = torch.matmul(
                        org_weight_out[:, head_dim*idx:(idx+1)*head_dim], value_decoder_t
                    )
            
            if bias and org_bias_out is not None:
                layers[i].self_attn.o_proj_up.bias.data = org_bias_out
        
        if (i + 1) % 8 == 0:
            logger.info(f"  Processed {i+1}/{len(layers)} layers")
    
    logger.info(f"Completed building all {len(layers)} layers")
    logger.info(f"Layers with identity K projection (full rank): {identity_k_count}/{len(layers)}")
    logger.info(f"Layers with identity V projection (full rank): {identity_v_count}/{len(layers)}")
    
    # Clean up
    del original_model, orig_layers
    torch.cuda.empty_cache()
    
    # Save model
    logger.info(f"Saving model to {save_dir}")
    if config.model_type == "phi3":
        from aftermath_kv.models.modeling_phi3_compressed import attention_states

        config.save_pretrained(save_dir)
        torch.save(attention_states(model), Path(save_dir) / "phi3_attention_state.pt")
    else:
        model.save_pretrained(save_dir)
    
    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir, revision=revision)
    tokenizer.save_pretrained(save_dir)
    
    # Save learned_qr config
    torch.save(learned_qr_config, os.path.join(save_dir, 'learned_qr_config.pt'))
    
    # Also save as JSON for readability
    config_json_path = os.path.join(save_dir, 'learned_qr_config.json')
    with open(config_json_path, 'w') as f:
        json.dump(learned_qr_config, f, indent=2)
    
    logger.info(f"LearnedQRAttn model saved to {save_dir}")
    logger.info("Model will be loaded to GPU during evaluation by eval/evaluate.py")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build compressed LearnedQR model from grid search results"
    )
    
    parser.add_argument("--model", type=str, required=True,
                        help="Original model path")
    parser.add_argument("--revision", type=str, default=None, help="Pinned Hugging Face revision")
    parser.add_argument("--net", type=str, default=None, help="Short model name for logging")
    parser.add_argument("--bases_dir", type=str, default="decomposed_bases",
                        help="Directory with trained bases")
    parser.add_argument("--save_dir", type=str, required=True,
                        help="Directory to save compressed model")
    parser.add_argument("--cache_dir", type=str, default="./HF_cache")
    parser.add_argument("--output_dir", type=str, default="log")
    parser.add_argument("--num_layers", type=int, default=32,
                        help="Number of layers. If left at the legacy default 32, the value will be inferred from the model config.")
    parser.add_argument("--seed", type=int, default=2)
    
    # Rank selection strategy
    parser.add_argument("--strategy", type=str, default="budget",
                        choices=["uniform", "budget", "weighted_budget", "pareto", "progressive", "progressive_target"],
                        help="Rank selection strategy: "
                             "uniform (fixed rank for all layers), "
                             "budget (min rank under error threshold), "
                             "weighted_budget (early/late layers get tighter budgets), "
                             "pareto (select from Pareto frontier), "
                             "progressive (load ranks selected by progressive grid search), "
                             "progressive_target (load ranks selected by target-ratio progressive grid search)")
    parser.add_argument("--rank_k", type=int, default=512,
                        help="Fixed rank for keys (for uniform strategy)")
    parser.add_argument("--rank_v", type=int, default=512,
                        help="Fixed rank for values (for uniform strategy)")
    parser.add_argument("--error_budget", type=float, default=0.025,
                        help="Per-layer error budget (for budget/weighted_budget/pareto/progressive)")
    parser.add_argument("--target_kv_ratio", type=float, default=0.55,
                        help="Target average KV-cache ratio for progressive_target")
    parser.add_argument(
        "--full_rank_fallback",
        action="store_true",
        help=(
            "For budget/weighted_budget: if no (rank_k, rank_v) satisfies the budget "
            "for a layer, keep that layer uncompressed at full rank"
        ),
    )
    parser.add_argument(
        "--full_rank_keys",
        action="store_true",
        help=(
            "Diagnostic mode: keep keys at full rank in every layer and only compress values. "
            "Useful for isolating whether end-to-end degradation comes from the key path."
        ),
    )
    parser.add_argument(
        "--full_rank_layers",
        type=str,
        default="",
        help=(
            "Comma-separated layer indices to leave completely uncompressed. "
            "Example: '32,33,34,35'"
        ),
    )
    parser.add_argument("--target_ratio", type=float, default=0.6,
                        help="Target compression ratio, e.g. 0.6 = 60%% of original size "
                             "(for target/fast_target strategies)")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Setup directories
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Setup logger
    logger = utils.create_logger(Path(args.output_dir))
    logger.info(f"Arguments: {args}")
    
    if args.net is None:
        args.net = args.model.split('/')[-1]
    
    logger.info(f"=== Building compressed model with strategy: {args.strategy} ===")
    logger.info(f"Bases directory: {args.bases_dir}")
    
    if args.strategy == "uniform":
        logger.info(f"Fixed ranks: rank_k={args.rank_k}, rank_v={args.rank_v}")
    elif args.strategy in ["budget", "weighted_budget", "pareto", "progressive"]:
        logger.info(f"Error budget: {args.error_budget}")
    elif args.strategy == "progressive_target":
        logger.info(f"Target KV ratio: {args.target_kv_ratio}")

    base_config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir, revision=args.revision)
    config_num_layers = getattr(base_config, "num_hidden_layers", args.num_layers)
    if args.num_layers == 32 and config_num_layers != 32:
        logger.info(
            f"Overriding legacy --num_layers=32 with config value {config_num_layers} "
            f"for model {args.model}"
        )
        args.num_layers = config_num_layers

    full_rank = full_kv_rank(base_config)
    logger.info(f"Detected full rank per projection from model config: {full_rank}")

    if args.strategy in ["budget", "weighted_budget"] and args.full_rank_fallback:
        logger.info("Full-rank fallback enabled for layers that do not satisfy the error budget")
    
    # Select optimal ranks based on strategy
    learned_qr_config = build_learned_qr_config(
        args.bases_dir,
        args,
        args.num_layers,
        logger,
        full_rank_k=full_rank,
        full_rank_v=full_rank,
    )

    if args.full_rank_keys:
        learned_qr_config = force_full_rank_keys(learned_qr_config, full_rank, logger)

    full_rank_layers = parse_layer_indices(args.full_rank_layers)
    if full_rank_layers:
        learned_qr_config = force_full_rank_layers(
            learned_qr_config,
            full_rank,
            full_rank,
            full_rank_layers,
            logger,
        )

    # Compute compression stats
    total_rank = sum(c[0] + c[1] for c in learned_qr_config)
    # Get full rank from config (or use default)
    max_rank = full_rank * 2 * args.num_layers
    compression = total_rank / max_rank
    
    logger.info(f"Compression ratio: {compression:.1%} of original KV cache")
    logger.info(f"Total rank: {total_rank}, Max rank: {max_rank}")
    logger.info(f"Selected config: {learned_qr_config}")
    
    # Build and save model
    save_learned_qr_model(
        args.model,
        args.bases_dir,
        learned_qr_config,
        args.save_dir,
        args.cache_dir,
        logger,
        revision=args.revision,
    )
    
    logger.info("=== Model building complete ===")
    logger.info(f"Saved to: {args.save_dir}")

if __name__ == "__main__":
    main()
