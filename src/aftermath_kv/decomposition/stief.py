"""
StiefAttention: Stief MLP-based KV cache compression.

This module trains stief projection bases for each layer.
The bases are saved to disk for later use by grid_search and evaluation.
Supports both Llama and Qwen3 architectures.
"""

import gc

import torch
import torch.nn as nn

from aftermath_kv.training.stief import train_stief_layer

# Cache for rotary embeddings
_rotary_emb_cache = {}


def _extract_hidden_states(output):
    """Extract hidden_states from layer output (handles both plain tensor and tuple returns)."""
    if isinstance(output, torch.Tensor):
        return output
    return output[0]


def _get_module_device(module):
    """Return the device that owns a module's parameters."""
    return next(module.parameters()).device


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


def _build_layer_kwargs(layer, hidden_states, attention_mask, position_ids, model_family, config=None):
    """Build kwargs for standalone layer calls on the correct device."""
    device = hidden_states.device
    layer_position_ids = _move_to_device(position_ids, device)
    kwargs = {
        "attention_mask": _move_to_device(attention_mask, device),
        "position_ids": layer_position_ids,
    }

    position_embeddings = _get_position_embeddings_for_layer(
        layer, hidden_states, layer_position_ids, model_family, config=config
    )
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings

    return kwargs


def _stief_common(lm, args, dataloader, logger, model_family):
    """Common implementation for StiefAttention training."""
    # Get bases_dir from args
    bases_dir = getattr(args, 'bases_dir', 'decomposed_bases')
    
    logger.info(f"Starting StiefAttention for {model_family.upper()}...")
    logger.info(f"Training bases for ranks K={args.rank_k_list}, V={args.rank_v_list}")
    logger.info(f"Bases will be saved to: {bases_dir}")

    model = lm.model
    dev = lm.device
    num_heads = lm.model.config.num_key_value_heads
    config = lm.model.config  # Store config for position embeddings

    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    # Use the model's native dtype (bfloat16 or float16) instead of hardcoding
    dtype = next(model.parameters()).dtype
    captured_inputs = []
    cache = {"i": 0}

    # Catch the first layer input
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            # Copy attention_type attribute if it exists (needed for Qwen3 in transformers 4.57+)
            if hasattr(module, 'attention_type'):
                self.attention_type = module.attention_type
        
        def forward(self, inp, **kwargs):
            captured_inputs.append(inp.squeeze(0).detach().cpu())
            cache["i"] += 1
            if cache["i"] == 1:
                attention_mask = kwargs.get("attention_mask")
                position_ids = kwargs.get("position_ids")
                cache["attention_mask"] = attention_mask.detach().cpu() if attention_mask is not None else None
                cache["position_ids"] = position_ids.detach().cpu() if position_ids is not None else None
            raise ValueError
    
    layers[0] = Catcher(layers[0])
    
    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= args.nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    torch.cuda.empty_cache()

    inps = torch.stack(captured_inputs)

    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]

    all_layer_bases = {}

    end_layer = min(args.end_layer, len(layers))
    if args.start_layer >= end_layer:
        raise ValueError(f"Invalid layer range: {args.start_layer=} {end_layer=}")
    for i in range(args.start_layer, end_layer):
        layer = layers[i]
        layer = layer.to(dev)

        layer_device = _get_module_device(layer)
        
        logger.info(f"=== Training Layer {i}/{len(layers)-1} ===")
        logger.info(f"Layer {i} device: {layer_device}")
        
        with torch.autograd.set_detect_anomaly(True):
            layer_bases = train_stief_layer(
                layer, inps, args, num_heads, i, 
                attention_mask, position_ids, 
                ori_model_config=config, 
                model_family=model_family,
                logger=logger
            )
        
        all_layer_bases[i] = layer_bases
        
        with torch.no_grad():
            next_inps = torch.empty_like(inps)
            for j in range(args.nsamples):
                inp = inps[j].unsqueeze(0).to(layer_device, dtype=dtype)
                kwargs = _build_layer_kwargs(
                    layer, inp, attention_mask, position_ids, model_family, config=config
                )
                output = _extract_hidden_states(layer(inp, **kwargs))
                next_inps[j] = output.squeeze(0).detach().cpu()
            inps = next_inps

        layers[i] = layer.cpu()
        del layer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    del inps
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    return all_layer_bases


def stief_llama(lm, args, dataloader, logger=None):
    """StiefAttention training for Llama aftermath_kv.models."""
    if "llama" not in args.net.lower():
        raise ValueError(f"Expected Llama model. Got: {args.net}")
    return _stief_common(lm, args, dataloader, logger, model_family="llama")


def stief_qwen(lm, args, dataloader, logger=None):
    """StiefAttention training for Qwen3 aftermath_kv.models."""
    if "qwen" not in args.net.lower():
        raise ValueError(f"Expected Qwen model. Got: {args.net}")
    return _stief_common(lm, args, dataloader, logger, model_family="qwen")


def stief_phi3(lm, args, dataloader, logger=None):
    """StiefAttention training for Phi-3-family models, including Phi-4."""
    return _stief_common(lm, args, dataloader, logger, model_family="phi3")


# Backward compatibility
def stief(lm, args, dataloader, logger=None):
    """Legacy interface - auto-detects model family."""
    if "llama" in args.net.lower():
        return stief_llama(lm, args, dataloader, logger)
    elif "qwen" in args.net.lower():
        return stief_qwen(lm, args, dataloader, logger)
    elif "phi" in args.net.lower():
        return stief_phi3(lm, args, dataloader, logger)
    else:
        raise ValueError(f"Unknown model family for: {args.net}")
