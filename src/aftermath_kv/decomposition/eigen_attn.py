import gc

import torch
import torch.nn as nn

from aftermath_kv.decomposition.svd import (
    decompose_llama_layer,
    decompose_phi3_layer,
    decompose_qwen_layer,
)
from aftermath_kv.models.decompose_modules import (
    LlamaEigenAttnDecoderLayer,
    Phi3LearnedQRAttnDecoderLayer,
    Qwen3EigenAttnDecoderLayer,
)


def _extract_hidden_states(output):
    """Extract hidden states from layer output (handles both transformers 4.x tuple and 5.x tensor)."""
    if isinstance(output, torch.Tensor):
        return output
    return output[0]


# Cache for rotary embeddings
_rotary_emb_cache = {}


def _move_to_device(tensor, device):
    """Move an optional tensor to the target device."""
    if tensor is None:
        return None
    return tensor.to(device)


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


def _build_layer_kwargs(layer, hidden_states, attention_mask, position_ids, layer_idx, model_family, config=None):
    """Build kwargs for standalone layer calls on the correct device."""
    device = hidden_states.device
    layer_position_ids = _move_to_device(position_ids, device)
    mask = _move_to_device(attention_mask, device)
    if mask is None:
        # Modern HF SDPA may omit a mask and infer causality internally;
        # legacy Eigen candidate layers use explicit attention matmuls instead.
        length = hidden_states.shape[1]
        mask = torch.full((length, length), torch.finfo(hidden_states.dtype).min,
                          dtype=hidden_states.dtype, device=device).triu(1)[None, None]
    kwargs = {
        "attention_mask": mask,
        "position_ids": layer_position_ids,
        "layer_idx": layer_idx,
    }
    position_embeddings = _get_position_embeddings_for_layer(
        layer, hidden_states, layer_position_ids, model_family, config
    )
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    return kwargs


def _eigenattn_common(
    lm,
    args,
    dataloader,
    logger,
    model_family,
):
    """Common implementation for eigenattn across model families."""
    logger.info(f"Starting EigenAttention for {model_family.upper()}...")

    # Move embedding layer and first layer to target device
    model = lm.model
    dev = lm.device
    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    
    # Select decoder layer class and decompose function based on model family
    if model_family == "llama":
        DecoderLayer = LlamaEigenAttnDecoderLayer
        decompose_layer = decompose_llama_layer
    elif model_family == "qwen":
        DecoderLayer = Qwen3EigenAttnDecoderLayer
        decompose_layer = decompose_qwen_layer
    elif model_family == "phi3":
        DecoderLayer = Phi3LearnedQRAttnDecoderLayer
        decompose_layer = decompose_phi3_layer
    else:
        raise ValueError(f"Unknown model family: {model_family}")
        
    layers[0] = layers[0].to(dev)
    dtype = next(model.parameters()).dtype
    inps = torch.zeros(
        (args.nsamples, lm.seqlen, model.config.hidden_size), dtype=dtype
    )
    cache = {"i": 0}

    # Catch the first layer input
    class Catcher(nn.Module):
        def __init__(self, module, captured_inputs):
            super().__init__()
            self.module = module
            self.captured_inputs = captured_inputs
            # Copy attention_type attribute if it exists (needed for Qwen3 in transformers 4.57+)
            if hasattr(module, 'attention_type'):
                self.attention_type = module.attention_type

        def forward(self, inp, **kwargs):
            self.captured_inputs[cache["i"]] = inp.squeeze(0).detach().cpu().to(dtype)
            cache["i"] += 1
            if cache["i"] == 1:
                attention_mask = kwargs.get("attention_mask")
                position_ids = kwargs.get("position_ids")
                cache["attention_mask"] = attention_mask.detach().cpu() if attention_mask is not None else None
                cache["position_ids"] = position_ids.detach().cpu() if position_ids is not None else None
            raise ValueError

    layers[0] = Catcher(layers[0], inps)
    
    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= args.nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    
    # Move embedding layer and first layer to cpu
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Same input of first layer for fp model and quant model
    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]

    args.eigen_layer_reports = []
    curve_path = getattr(args, "eigen_error_curve_report", None)
    curve_layers = []
    for i in range(len(layers)):
        layer = layers[i].to(dev)
        config = lm.model.config

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype, enabled=dev.type == "cuda"):
                args.eigen_attn_params['threshold'] = 1.0
                error = 0.0
                num_heads = lm.model.config.num_key_value_heads
                basis_kq, eval_kq, basis_v, eval_v = decompose_layer(
                    layer, inps, args, num_heads, i, attention_mask, position_ids,
                    model_family=model_family
                )

                max_rank_kq = model.config.num_key_value_heads * getattr(
                    model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads
                )
                max_rank_v = max_rank_kq

                output_hr = torch.empty_like(inps)
                hr_norm_sq = 0.0
                for j in range(args.nsamples):
                    inp = inps[j].unsqueeze(0).to(dev, dtype=dtype)
                    kwargs = _build_layer_kwargs(
                        layer, inp, attention_mask, position_ids, i, model_family, config
                    )
                    out_hr = _extract_hidden_states(layer(inp, **kwargs))
                    output_hr[j] = out_hr.squeeze(0).detach().cpu()
                    hr_norm_sq += out_hr.float().square().sum().item()
                
                rank_kq = max_rank_kq
                rank_v = max_rank_v
                min_thresh = 0.45
                curve_points = []
                
                while (curve_path or error < args.error_budget) and (rank_kq > min_thresh * max_rank_kq) and (rank_v > min_thresh * max_rank_v):
                    rank_kq = num_heads * ((torch.cumsum(eval_kq, dim=0) < args.eigen_attn_params['threshold']).sum())
                    rank_v = num_heads * torch.amax((torch.cumsum(eval_v, dim=1) < args.eigen_attn_params['threshold']).sum(1))

                    qlayer = DecoderLayer(layer, args, basis_kq, rank_kq, basis_v, rank_v, lm.model.config, i).to(dev)

                    lr_error_sq = 0.0
                    for j in range(args.nsamples):
                        inp = inps[j].unsqueeze(0).to(dev, dtype=dtype)
                        kwargs = _build_layer_kwargs(
                            qlayer, inp, attention_mask, position_ids, i, model_family, config
                        )
                        out_lr = _extract_hidden_states(qlayer(inp, **kwargs))
                        out_hr = output_hr[j].unsqueeze(0).to(dev, dtype=dtype)
                        diff = out_hr.float() - out_lr.float()
                        lr_error_sq += diff.square().sum().item()
                    error = (lr_error_sq ** 0.5) / (hr_norm_sq ** 0.5)
                    if curve_path:
                        # Record exactly the ranks the original rollback would
                        # select if this trial stopped the epsilon search.
                        rollback = (args.eigen_attn_params['threshold'] - 0.02) + 0.04
                        rollback_k = num_heads * (torch.cumsum(eval_kq, dim=0) < rollback).sum()
                        rollback_v = num_heads * (torch.cumsum(eval_v, dim=1) < rollback).sum(1).amax()
                        curve_points.append({
                            "threshold": float(args.eigen_attn_params['threshold']),
                            "rank_k": int(rank_kq), "rank_v": int(rank_v),
                            "relative_decoder_output_error": float(error),
                            "rollback_threshold": float(rollback),
                            "rollback_rank_k": int(rollback_k), "rollback_rank_v": int(rollback_v),
                        })
                    args.eigen_attn_params['threshold'] -= 0.02
                    del qlayer
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                args.eigen_attn_params['threshold'] += 0.04
                rank_v = num_heads * torch.amax((torch.cumsum(eval_v, dim=1) < args.eigen_attn_params['threshold']).sum(1))
                rank_kq = num_heads * ((torch.cumsum(eval_kq, dim=0) < args.eigen_attn_params['threshold']).sum())
                qlayer = DecoderLayer(layer, args, basis_kq, rank_kq, basis_v, rank_v, lm.model.config, i).to(dev)

                del basis_kq, basis_v, eval_kq, eval_v
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                lr_error_sq = 0.0
                for j in range(args.nsamples):
                    inp = inps[j].unsqueeze(0).to(dev, dtype=dtype)
                    kwargs = _build_layer_kwargs(
                        qlayer, inp, attention_mask, position_ids, i, model_family, config
                    )
                    out_lr = _extract_hidden_states(qlayer(inp, **kwargs))
                    out_hr = output_hr[j].unsqueeze(0).to(dev, dtype=dtype)
                    diff = out_hr.float() - out_lr.float()
                    lr_error_sq += diff.square().sum().item()
                
                error = (lr_error_sq ** 0.5) / (hr_norm_sq ** 0.5)

                # Propagate original layer outputs to the next layer on CPU.
                inps = output_hr

        args.eigen_layer_reports.append({
            "layer": i, "relative_decoder_output_error": float(error),
            "threshold": float(args.eigen_attn_params['threshold']),
            "rank_k": int(rank_kq), "rank_v": int(rank_v),
        })
        if curve_path:
            from aftermath_kv.decomposition.eigen_budget import atomic_json

            curve_layers.append({"layer": i, "full_rank_k": max_rank_kq,
                                 "full_rank_v": max_rank_v, "points": curve_points})
            atomic_json(curve_path, {
                "schema_version": 1, "selection": "original_decoder_error_curves",
                "status": "complete" if i + 1 == len(layers) else "running",
                "model": args.model, "revision": args.revision, "seed": args.seed,
                "calibration_samples": args.nsamples, "sequence_length": lm.seqlen,
                "layers_expected": len(layers), "minimum_rank_guard": min_thresh,
                "threshold_step": 0.02, "layers": curve_layers,
            })
        logger.info(
            f"layer {i} error:{error} threshold:{args.eigen_attn_params['threshold']} "
            f"rank_kq: {rank_kq} rank_v: {rank_v} "
            f"max memory_allocated {torch.cuda.max_memory_allocated(dev) / 1024**2 if dev.type == 'cuda' else 0} "
        )

        qlayer.to(dtype=dtype)
        layers[i] = qlayer.to("cpu")
        del layer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    del inps
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()                    
    return model


def eigenattn_llama(lm, args, dataloader, logger=None):
    """EigenAttention for Llama aftermath_kv.models."""
    if "llama" not in args.net.lower():
        raise ValueError(f"Expected Llama model. Got: {args.net}")
    return _eigenattn_common(lm, args, dataloader, logger, model_family="llama")


def eigenattn_qwen(lm, args, dataloader, logger=None):
    """EigenAttention for Qwen3 aftermath_kv.models."""
    if "qwen" not in args.net.lower():
        raise ValueError(f"Expected Qwen model. Got: {args.net}")
    return _eigenattn_common(lm, args, dataloader, logger, model_family="qwen")


def eigenattn_phi3(lm, args, dataloader, logger=None):
    """EigenAttention for Phi-3-family models, including Phi-4."""
    return _eigenattn_common(lm, args, dataloader, logger, model_family="phi3")


# Legacy interface - auto-detects model family
def eigenattn(lm, args, dataloader, logger=None):
    """Legacy interface - auto-detects model family."""
    if "llama" in args.net.lower():
        return eigenattn_llama(lm, args, dataloader, logger)
    elif "qwen" in args.net.lower():
        return eigenattn_qwen(lm, args, dataloader, logger)
    elif "phi" in args.net.lower():
        return eigenattn_phi3(lm, args, dataloader, logger)
    else:
        raise ValueError(f"Unknown model family for: {args.net}")
