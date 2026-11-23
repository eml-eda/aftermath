"""
SVD-based decomposition functions for attention layers.

This module provides functions to compute SVD basis vectors for 
compressing attention keys and values using PCA-based methods.
"""

import numpy as np
import torch


def generate_basis_vectors_per_head(feat, threshold, num_heads, args=None, layer_id=None):
    """
    Generate SVD basis vectors per attention head.
    
    Performs SVD decomposition separately for each attention head,
    returning head-specific basis vectors and singular values.
    
    Args:
        feat: Input feature tensor [total_tokens, num_heads * head_dim]
        threshold: Cumulative variance threshold (unused, kept for API compatibility)
        num_heads: Number of attention heads
        args: Configuration arguments (optional)
        layer_id: Index of current layer (optional, for logging)
    
    Returns:
        tuple: (U, S) where:
            - U: Basis vectors [num_heads, head_dim, head_dim]
            - S: Normalized singular values [num_heads, head_dim]
    """
    U_list = []
    S_list = []
    
    # Reshape: [total_tokens, num_heads, head_dim]
    X = torch.transpose(feat.reshape(feat.shape[0], num_heads, -1), 0, 1)
    device = X.device
    X = X.to(torch.float32)

    for i in range(num_heads):
        # SVD on transposed data: X[i].t() is [head_dim, seq_len]
        u, s, v = torch.svd(X[i].t())
        u = u.to(device)

        # Normalize singular values
        s_val = s.cpu().numpy()
        s_val = s_val / np.sum(s_val)
        
        S_list.append(torch.tensor(s_val))
        U_list.append(u)
    
    return torch.stack(U_list), torch.stack(S_list)


def generate_basis_vectors_per_layer(feat, threshold, num_heads, args=None, layer_id=None):
    """
    Generate SVD basis vectors shared across all heads in a layer.
    
    Performs SVD decomposition on the concatenated features from all heads,
    producing a single basis that is shared across all attention heads.
    
    Args:
        feat: Input feature tensor [total_tokens, num_heads * head_dim]
        threshold: Cumulative variance threshold (unused, kept for API compatibility)
        num_heads: Number of attention heads
        args: Configuration arguments (optional)
        layer_id: Index of current layer (optional, for logging)
    
    Returns:
        tuple: (U, S) where:
            - U: Basis vectors [head_dim, head_dim]
            - S: Normalized singular values [head_dim]
    """
    X = feat
    # Reshape: [num_heads, total_tokens, head_dim]
    X = torch.transpose(X.reshape(X.shape[0], num_heads, -1), 0, 1)
    # Flatten across heads: [num_heads * total_tokens, head_dim]
    X = X.reshape(-1, X.shape[-1])
    
    dtype = X.dtype
    device = X.device
    X = X.to(torch.float32)
    
    # SVD on transposed data
    u, s, v = torch.svd(X.t())
    u = u.to(device)

    # Normalize singular values
    s_val = s.cpu().numpy()
    s_val = s_val / np.sum(s_val)
    
    return u.to(dtype), torch.tensor(s_val)


def decompose_llama_layer(layer, fp_inps, args, num_heads, layer_id, attention_mask, position_ids, model_family="llama"):
    """
    Decompose a LLaMA layer using SVD to find basis vectors for K, Q, V projections.
    
    This is the main entry point for PCA-based decomposition used by eigen-attention.
    
    Args:
        layer: The LLaMA decoder layer to decompose
        fp_inps: Full precision input samples [nsamples, seq_len, hidden_dim]
        args: Configuration arguments (must include eigen_attn_params['threshold'])
        num_heads: Number of KEY-VALUE heads (not query heads!)
        layer_id: Index of the current layer
        attention_mask: Attention mask tensor
        position_ids: Position IDs tensor
        model_family: Model family (should be "llama")
    
    Returns:
        tuple: (basis_kq, eval_kq, basis_v, eval_v)
            - basis_kq: SVD basis vectors for keys (shared) [head_dim, head_dim]
            - eval_kq: Normalized singular values for keys [head_dim]
            - basis_v: SVD basis vectors for values (per head) [num_heads, head_dim, head_dim]
            - eval_v: Normalized singular values for values [num_heads, head_dim]
    """
    from aftermath_kv.decomposition.hooks import get_kqv
    
    # Extract K, Q, V activations using forward hooks
    feat_k, feat_q, feat_v = get_kqv(
        layer, fp_inps, args, attention_mask, position_ids, model_family="llama"
    )
    
    threshold = args.eigen_attn_params['threshold']
    
    # Keys use a shared basis across all heads (per-layer)
    # Note: For GQA models, we only use feat_k (not concatenating with feat_q)
    # because K and Q have different dimensions
    basis_kq, eval_kq = generate_basis_vectors_per_layer(
        feat_k.view(-1, feat_k.shape[-1]), 
        threshold, 
        num_heads, 
        args, 
        layer_id
    )
    
    # Values use a separate basis for each head
    basis_v, eval_v = generate_basis_vectors_per_head(
        feat_v.view(-1, feat_v.shape[-1]), 
        threshold, 
        num_heads, 
        args, 
        layer_id
    )
    
    return basis_kq, eval_kq, basis_v, eval_v


def decompose_qwen_layer(layer, fp_inps, args, num_heads, layer_id, attention_mask, position_ids, model_family="qwen"):
    """
    Decompose a Qwen3 layer using SVD to find basis vectors for K, Q, V projections.
    
    This is the main entry point for PCA-based decomposition used by eigen-attention.
    Similar to decompose_llama_layer but uses Qwen3-specific hooks.
    
    Args:
        layer: The Qwen3 decoder layer to decompose
        fp_inps: Full precision input samples [nsamples, seq_len, hidden_dim]
        args: Configuration arguments (must include eigen_attn_params['threshold'])
        num_heads: Number of KEY-VALUE heads (not query heads!)
        layer_id: Index of the current layer
        attention_mask: Attention mask tensor
        position_ids: Position IDs tensor
        model_family: Model family (should be "qwen")
    
    Returns:
        tuple: (basis_kq, eval_kq, basis_v, eval_v)
            - basis_kq: SVD basis vectors for keys (shared) [head_dim, head_dim]
            - eval_kq: Normalized singular values for keys [head_dim]
            - basis_v: SVD basis vectors for values (per head) [num_heads, head_dim, head_dim]
            - eval_v: Normalized singular values for values [num_heads, head_dim]
    """
    from aftermath_kv.decomposition.hooks import get_kqv
    
    # Extract K, Q, V activations using forward hooks
    # Note: For Qwen3, we need to pass the config for position embeddings in transformers 4.57+
    config = getattr(args, 'model_config', None)
    if config is None and hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'config'):
        config = layer.self_attn.config
    
    feat_k, feat_q, feat_v = get_kqv(
        layer, fp_inps, args, attention_mask, position_ids, model_family="qwen", config=config
    )
    
    threshold = args.eigen_attn_params['threshold']
    
    # Keys use a shared basis across all heads (per-layer)
    # Note: For GQA models (like Qwen3), we only use feat_k (not concatenating with feat_q)
    # because K and Q have different dimensions (num_kv_heads vs num_attention_heads)
    basis_kq, eval_kq = generate_basis_vectors_per_layer(
        feat_k.view(-1, feat_k.shape[-1]), 
        threshold, 
        num_heads, 
        args, 
        layer_id
    )
    
    # Values use a separate basis for each head
    basis_v, eval_v = generate_basis_vectors_per_head(
        feat_v.view(-1, feat_v.shape[-1]), 
        threshold, 
        num_heads, 
        args, 
        layer_id
    )
    
    return basis_kq, eval_kq, basis_v, eval_v

def decompose_phi3_layer(layer, fp_inps, args, num_heads, layer_id, attention_mask, position_ids, model_family="phi3"):
    """PCA bases for Phi-3-family fused-QKV attention."""
    from aftermath_kv.decomposition.hooks import get_kqv
    config = getattr(layer.self_attn, "config", getattr(args, "model_config", None))
    feat_k, _feat_q, feat_v = get_kqv(
        layer, fp_inps, args, attention_mask, position_ids, model_family="phi3", config=config
    )
    threshold = args.eigen_attn_params["threshold"]
    basis_kq, eval_kq = generate_basis_vectors_per_layer(
        feat_k.view(-1, feat_k.shape[-1]), threshold, num_heads, args, layer_id
    )
    basis_v, eval_v = generate_basis_vectors_per_head(
        feat_v.view(-1, feat_v.shape[-1]), threshold, num_heads, args, layer_id
    )
    return basis_kq, eval_kq, basis_v, eval_v
