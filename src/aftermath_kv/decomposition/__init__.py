"""
Decomposition methods for KV cache compression.

Available methods:
- eigen_attn: PCA-based decomposition (EigenAttention)
- stief: Stief MLP-based decomposition (StiefAttention)
- grid_search: Error budget analysis
"""

from aftermath_kv.data.projections import (
    EarlyStopping,
    MultiHeadProjectionDataset,
    StiefProjectionDataset,
)
from aftermath_kv.decomposition.hooks import get_kqv, get_kqv_llama, get_kqv_qwen
from aftermath_kv.decomposition.svd import (
    decompose_llama_layer,
    decompose_qwen_layer,
    generate_basis_vectors_per_head,
    generate_basis_vectors_per_layer,
)


def __getattr__(name):
    # Model modules import aftermath_kv.decomposition.factors. Eagerly importing entry points
    # here imports the same model modules again before their classes exist.
    from importlib import import_module

    if name in {"train_all_values_jointly", "train_model_keys", "train_stief_llama_layer"}:
        value = getattr(import_module("aftermath_kv.training.stief"), name)
        globals()[name] = value
        return value
    for prefix, module in (("eigenattn", "eigen_attn"), ("stief", "stief"),
                           ("grid_search", "grid_search")):
        if name == prefix or name.startswith(prefix + "_"):
            value = getattr(import_module(f"aftermath_kv.decomposition.{module}"), name)
            globals()[name] = value
            return value
    raise AttributeError(name)

__all__ = [
    # SVD functions
    'generate_basis_vectors_per_head',
    'generate_basis_vectors_per_layer',
    'decompose_llama_layer',
    'decompose_qwen_layer',
    # Hooks
    'get_kqv',
    'get_kqv_llama',
    'get_kqv_qwen',
    # Datasets
    'StiefProjectionDataset',
    'MultiHeadProjectionDataset',
    'EarlyStopping',
    # Training
    'train_model_keys',
    'train_all_values_jointly',
    'train_stief_llama_layer',
    # Entry points
    'eigenattn',
    'eigenattn_llama',
    'eigenattn_qwen',
    'stief',
    'stief_llama',
    'stief_qwen',
    'grid_search',
    'grid_search_llama',
    'grid_search_qwen',
]
