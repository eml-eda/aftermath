"""CPU algebra checks for full-rank Phi precision modes."""

import torch
from torch import nn
from transformers import Phi3Config, Phi3ForCausalLM

from aftermath_kv.decomposition.palu import GroupedLowRankProjection
from aftermath_kv.models.attention_layout import materialize_qkv
from aftermath_kv.research.phi_fullrank_precision import (
    UnfoldedValueOutput,
    build_whitened_attention,
    full_rank_factors,
)


def test_full_rank_factors_reconstruct_weight():
    generator = torch.Generator().manual_seed(8)
    weight = torch.randn(8, 12, generator=generator)
    up, down = full_rank_factors(weight, torch.eye(12), 4)
    recovered = torch.bmm(up, down).reshape_as(weight)
    torch.testing.assert_close(recovered, weight, rtol=1e-5, atol=1e-5)


def test_unfolded_value_output_matches_dense_reference():
    generator = torch.Generator().manual_seed(9)
    projection = GroupedLowRankProjection(7, 4, [4])
    projection.up.data.copy_(torch.eye(4).unsqueeze(0))
    original = nn.Linear(8, 6, bias=False)
    original.weight.data.copy_(torch.randn(6, 8, generator=generator))
    compact = torch.randn(1, 3, 16, generator=generator)
    unfolded = UnfoldedValueOutput(
        projection, original, num_query_heads=4, kv_repeats=2, head_dim=2
    )
    actual = unfolded(compact)
    expected_values = torch.cat(
        (compact[..., 0:2], compact[..., 4:6], compact[..., 10:12], compact[..., 14:16]),
        dim=-1,
    )
    expected = original(expected_values)
    torch.testing.assert_close(actual, expected)


def test_fp32_unfolded_full_rank_matches_native_phi_layer():
    config = Phi3Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(10)
    model = Phi3ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        native = model(ids, use_cache=False).logits
    source = model.model.layers[0].self_attn
    _, key, value = materialize_qkv(source)
    covariance = torch.eye(config.hidden_size)
    model.model.layers[0].self_attn = build_whitened_attention(
        source, config, 0,
        full_rank_factors(key.weight, covariance, 32),
        full_rank_factors(value.weight, covariance, 32),
        group_size=2, mode="whitened_fp32_unfolded",
    )
    with torch.inference_mode():
        actual = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, native, rtol=3e-5, atol=3e-5)


def test_bf16_unfolded_and_folded_full_rank_run():
    config = Phi3Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(11)
    model = Phi3ForCausalLM(config).to(torch.bfloat16).eval()
    source = model.model.layers[0].self_attn
    _, key, value = materialize_qkv(source)
    covariance = torch.eye(config.hidden_size)
    key_factors = full_rank_factors(key.weight, covariance, 32)
    value_factors = full_rank_factors(value.weight, covariance, 32)
    for mode in (
        "whitened_fp32_unfolded", "whitened_bf16_unfolded", "whitened_bf16_folded"
    ):
        model.model.layers[0].self_attn = build_whitened_attention(
            source, config, 0, key_factors, value_factors,
            group_size=2, mode=mode,
        )
        with torch.inference_mode():
            logits = model(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits
        assert torch.isfinite(logits).all()
