import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from aftermath_kv.models.decompose_modules import Qwen3EigenAttention


def test_qwen_eigen_supports_explicit_head_dimension():
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=False,
    )
    config._attn_implementation = "eager"
    original = Qwen3ForCausalLM(config).model.layers[0].self_attn
    basis_k = torch.eye(config.head_dim)
    basis_v = torch.eye(config.head_dim).repeat(config.num_key_value_heads, 1, 1)

    attention = Qwen3EigenAttention(
        basis_k,
        rank_kq=16,
        basis_v=basis_v,
        rank_v=16,
        ori_layer=original,
        config=config,
        layer_idx=0,
    )

    assert attention.q_proj.out_features == config.num_attention_heads * config.head_dim
    assert attention.hidden_size == config.hidden_size
