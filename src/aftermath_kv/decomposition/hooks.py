"""
Forward hook utilities for extracting attention activations.

This module provides functions to capture intermediate activations
(K, Q, V projections) from transformer layers using PyTorch forward hooks.
Supports both Llama and Qwen3 architectures.
"""

from functools import partial

import torch

from aftermath_kv.models.attention_layout import projection_input_module, projection_views

# Cache for rotary embeddings to avoid recreating them
_rotary_emb_cache = {}


def _get_module_device(module):
    """Return the device that owns a module's parameters."""
    return next(module.parameters()).device


def _get_position_embeddings(layer, hidden_states, position_ids, model_family, config=None):
    """
    Get position embeddings for the layer.
    
    In transformers 5.x, position embeddings are computed at the model level
    and passed to each layer. We need to compute them here for standalone layer calls.
    
    For both Llama and Qwen3 in transformers 5.x, this is REQUIRED.
    """
    # Try to get rotary_emb from the layer's self_attn
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'rotary_emb'):
        rotary_emb = layer.self_attn.rotary_emb
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    # If not found, we need to create one using the config
    # This happens in transformers 4.57+/5.x where RoPE is computed at model level
    if config is not None:
        config_id = id(config)
        
        if model_family == "qwen":
            if config_id not in _rotary_emb_cache:
                from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
                _rotary_emb_cache[config_id] = Qwen3RotaryEmbedding(config=config)
        elif model_family == "phi3":
            if config_id not in _rotary_emb_cache:
                from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
                _rotary_emb_cache[config_id] = Phi3RotaryEmbedding(config=config)
        else:
            if config_id not in _rotary_emb_cache:
                from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
                _rotary_emb_cache[config_id] = LlamaRotaryEmbedding(config=config)
        
        rotary_emb = _rotary_emb_cache[config_id]
        # Move to same device as hidden_states
        rotary_emb = rotary_emb.to(hidden_states.device)
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    # Last resort: try to get config from layer
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'config'):
        layer_config = layer.self_attn.config
        if model_family == "qwen":
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
            rotary_emb = Qwen3RotaryEmbedding(config=layer_config)
        elif model_family == "phi3":
            from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
            rotary_emb = Phi3RotaryEmbedding(config=layer_config)
        else:
            from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
            rotary_emb = LlamaRotaryEmbedding(config=layer_config)
        rotary_emb = rotary_emb.to(hidden_states.device)
        cos, sin = rotary_emb(hidden_states, position_ids)
        return (cos, sin)
    
    raise RuntimeError(
        f"Cannot compute position embeddings for {model_family}: "
        "layer.self_attn.rotary_emb not found and no config provided. "
        "Please pass config= parameter."
    )


@torch.no_grad()
def get_kqv(layer, fp_inps, args, attention_mask, position_ids, model_family="llama", config=None):
    """
    Extract K, Q, V activations from a decoder layer using forward hooks.
    
    Unified interface for both Llama and Qwen3 aftermath_kv.models.
    """
    avg_k = []
    k = {}
    avg_q = []
    q = {}
    avg_v = []
    v = {}
    
    avg_dim = 0
    layer_device = _get_module_device(layer)
    layer_dtype = next(layer.parameters()).dtype

    def forward_hook_k(m, x, y, name):
        if isinstance(y, tuple):
            y = y[0]
        if isinstance(x, tuple):
            x = x[0]
        y_size = y.shape

        if name in k.keys():
            k[name] += [y.view(-1, y_size[-1])]
        else:
            k[name] = [y.view(-1, y_size[-1])]
        
        dim = len(k[name])
        if dim >= avg_dim:
            Y = torch.stack(k.pop(name)).mean(dim=0).detach().cpu()
            avg_k.append(Y)
    
    def forward_hook_q(m, x, y, name):
        if isinstance(y, tuple):
            y = y[0]
        if isinstance(x, tuple):
            x = x[0]
        y_size = y.shape

        if name in q.keys():
            q[name] += [y.view(-1, y_size[-1])]
        else:
            q[name] = [y.view(-1, y_size[-1])]
        
        dim = len(q[name])
        if dim >= avg_dim:
            Y = torch.stack(q.pop(name)).mean(dim=0).detach().cpu()
            avg_q.append(Y)
    
    def forward_hook_v(m, x, y, name):
        if isinstance(y, tuple):
            y = y[0]
        if isinstance(x, tuple):
            x = x[0]
        y_size = y.shape

        if name in v.keys():
            v[name] += [y.view(-1, y_size[-1])]
        else:
            v[name] = [y.view(-1, y_size[-1])]
        
        dim = len(v[name])
        if dim >= avg_dim:
            Y = torch.stack(v.pop(name)).mean(dim=0).detach().cpu()
            avg_v.append(Y)

    # Phi-3/Phi-4 exposes one fused QKV projection. Split its output into the
    # same logical tensors used by separate-projection aftermath_kv.models.
    hooks = []
    if hasattr(layer.self_attn, "qkv_proj"):
        views = projection_views(layer.self_attn)
        sizes = tuple(weight.shape[0] for weight in (views.q_weight, views.k_weight, views.v_weight))

        def forward_hook_qkv(_module, _inputs, output):
            q_out, k_out, v_out = output.split(sizes, dim=-1)
            avg_q.append(q_out.reshape(-1, sizes[0]).detach().cpu())
            avg_k.append(k_out.reshape(-1, sizes[1]).detach().cpu())
            avg_v.append(v_out.reshape(-1, sizes[2]).detach().cpu())

        hooks.append(projection_input_module(layer.self_attn).register_forward_hook(forward_hook_qkv))
    for n, m in layer.named_modules():
        if isinstance(m, torch.nn.Linear):
            if 'qkv_proj' in n:
                continue
            if '.k_proj' in n and 'up' not in n and 'low' not in n:
                hooks.append(
                    m.register_forward_hook(partial(forward_hook_k, name=n))
                )
            elif '.q_proj' in n and 'up' not in n and 'low' not in n:
                hooks.append(
                    m.register_forward_hook(partial(forward_hook_q, name=n))
                )
            elif '.v_proj' in n and 'up' not in n and 'low' not in n:
                hooks.append(
                    m.register_forward_hook(partial(forward_hook_v, name=n))
                )

    # Run forward passes to capture activations
    for j in range(args.nsamples):
        inp = fp_inps[j].unsqueeze(0).to(layer_device, dtype=layer_dtype)
        
        # Build kwargs for the layer forward call
        kwargs = {
            "attention_mask": attention_mask.to(layer_device) if attention_mask is not None else None,
            "position_ids": position_ids.to(layer_device) if position_ids is not None else None,
        }
        
        # In transformers 5.x, BOTH Llama and Qwen3 require position_embeddings
        position_embeddings = _get_position_embeddings(
            layer, inp, kwargs["position_ids"], model_family, config=config
        )
        kwargs["position_embeddings"] = position_embeddings
        
        layer(inp, **kwargs)

    # Clean up hooks
    for hook in hooks:
        hook.remove()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return torch.stack(avg_k), torch.stack(avg_q), torch.stack(avg_v)


# Backward compatibility aliases
def get_kqv_llama(layer, fp_inps, args, attention_mask, position_ids, config=None):
    """Extract K, Q, V from Llama layer."""
    return get_kqv(layer, fp_inps, args, attention_mask, position_ids, model_family="llama", config=config)


def get_kqv_qwen(layer, fp_inps, args, attention_mask, position_ids, config=None):
    """Extract K, Q, V from Qwen3 layer."""
    return get_kqv(layer, fp_inps, args, attention_mask, position_ids, model_family="qwen", config=config)


def get_kqv_phi3(layer, fp_inps, args, attention_mask, position_ids, config=None):
    """Extract logical K, Q, V tensors from the fused Phi-3/Phi-4 projection."""
    return get_kqv(layer, fp_inps, args, attention_mask, position_ids, model_family="phi3", config=config)
