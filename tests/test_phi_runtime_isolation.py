import copy

import torch
from transformers import Phi3Config, Phi3ForCausalLM

from aftermath_kv.research.phi_runtime_isolation import (
    _attention_output,
    _identity_ranks,
    _make_target,
    build_split_identity_attention,
)


def _config() -> Phi3Config:
    config = Phi3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    return config


def test_split_full_rank_phi_attention_matches_native() -> None:
    config = _config()
    torch.manual_seed(23)
    original = Phi3ForCausalLM(config).eval()
    compressed = copy.deepcopy(original)
    source = compressed.model.layers[0].self_attn
    compressed.model.layers[0].self_attn = build_split_identity_attention(source, config, 0)
    inputs = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(inputs, use_cache=False).logits,
        original(inputs, use_cache=False).logits,
        atol=3e-5,
        rtol=3e-5,
    )


def test_identity_ranks_cover_phi_kv_width() -> None:
    config = _config()
    ranks = _identity_ranks(config, group_size=1)
    assert ranks == {"k": [16, 16], "v": [16, 16]}
    ranks = _identity_ranks(config, group_size=2)
    assert ranks == {"k": [32], "v": [32]}


def test_attention_probe_accepts_captured_inference_tensor() -> None:
    class AttentionProbe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = torch.nn.Linear(4, 4)

        def forward(self, hidden_states: torch.Tensor):
            return (self.projection(hidden_states),)

    with torch.inference_mode():
        hidden_states = torch.randn(1, 2, 4)

    output = _attention_output(AttentionProbe(), hidden_states, {})

    assert output.shape == hidden_states.shape
    assert not output.requires_grad


def test_runtime_isolation_builds_fused_grouped_target() -> None:
    config = _config()
    source = Phi3ForCausalLM(config).eval().model.layers[0].self_attn

    target = _make_target("fused_palu_group_2", source, config, 0)

    assert target.qkv_low_proj is not None
    assert target.q_proj is None
    assert target.k_proj.down is None
    assert target.v_proj.down is None
    assert target.qkv_low_proj.out_features == (
        config.num_attention_heads * target.head_dim
        + config.num_key_value_heads * target.head_dim
        + config.num_key_value_heads * target.head_dim
    )
