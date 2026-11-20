import copy

import pytest
import torch
from transformers import LlamaConfig, Qwen3Config

from aftermath_kv.models.attention import attention_forward
from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM
from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM


def _attention(query, key, value, implementation):
    return attention_forward(
        query,
        key,
        value,
        attention_mask=None,
        dropout_p=0.0,
        scale=query.shape[-1] ** -0.5,
        implementation=implementation,
        output_attentions=False,
    )[0]


def test_sdpa_matches_eager_causal_attention_with_rectangular_values():
    torch.manual_seed(0)
    query = torch.randn(2, 4, 7, 8)
    key = torch.randn(2, 4, 7, 8)
    value = torch.randn(2, 4, 7, 5)

    torch.testing.assert_close(
        _attention(query, key, value, "sdpa"),
        _attention(query, key, value, "eager"),
        atol=2e-5,
        rtol=2e-5,
    )


def test_sdpa_cached_decode_attends_to_all_prior_keys():
    torch.manual_seed(1)
    query = torch.randn(1, 2, 1, 8)
    key = torch.randn(1, 2, 6, 8)
    value = torch.randn(1, 2, 6, 3)

    torch.testing.assert_close(
        _attention(query, key, value, "sdpa"),
        _attention(query, key, value, "eager"),
        atol=2e-5,
        rtol=2e-5,
    )


def test_sdpa_chunked_prefill_uses_lower_right_causal_mask():
    torch.manual_seed(2)
    query = torch.randn(1, 2, 3, 8)
    key = torch.randn(1, 2, 7, 8)
    value = torch.randn(1, 2, 7, 4)

    torch.testing.assert_close(
        _attention(query, key, value, "sdpa"),
        _attention(query, key, value, "eager"),
        atol=2e-5,
        rtol=2e-5,
    )


def test_sdpa_accepts_additive_mask_from_lower_precision_model():
    torch.manual_seed(4)
    query = torch.randn(1, 2, 4, 8)
    key = torch.randn(1, 2, 4, 8)
    value = torch.randn(1, 2, 4, 5)
    causal = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    mask = torch.zeros(4, 4, dtype=torch.bfloat16).masked_fill(causal, -1e4)
    expected = attention_forward(
        query, key, value, attention_mask=mask.float(), dropout_p=0.0,
        scale=8 ** -0.5, implementation="sdpa", output_attentions=False,
    )[0]
    actual = attention_forward(
        query, key, value, attention_mask=mask, dropout_p=0.0,
        scale=8 ** -0.5, implementation="sdpa", output_attentions=False,
    )[0]
    torch.testing.assert_close(actual, expected)


def _palu_payload(rank=8):
    return {
        "schema_version": 1,
        "method": "palu",
        "actual_ratio": rank / 32,
        "head_group_size": 2,
        "layers": [{"k": [rank], "v": [rank]}, {"k": [rank], "v": [rank]}],
    }


def _config(config_class):
    config = config_class(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=False,
    )
    config._attn_implementation = "eager"
    return config


@pytest.mark.parametrize(
    ("config_class", "model_class"),
    ((LlamaConfig, LlamaPaluForCausalLM), (Qwen3Config, Qwen3PaluForCausalLM)),
)
def test_palu_sdpa_matches_eager_prefill_and_cached_decode(config_class, model_class):
    torch.manual_seed(3)
    eager = model_class(_config(config_class), palu_config=_palu_payload()).eval()
    sdpa = copy.deepcopy(eager)
    sdpa.config._attn_implementation = "sdpa"
    inputs = torch.tensor([[1, 2, 3, 4, 5]])

    eager_prefill = eager(inputs, use_cache=True)
    sdpa_prefill = sdpa(inputs, use_cache=True)
    torch.testing.assert_close(
        sdpa_prefill.logits, eager_prefill.logits, atol=3e-5, rtol=3e-5
    )

    next_token = torch.tensor([[6]])
    eager_decode = eager(
        next_token, past_key_values=eager_prefill.past_key_values, use_cache=True
    )
    sdpa_decode = sdpa(
        next_token, past_key_values=sdpa_prefill.past_key_values, use_cache=True
    )
    torch.testing.assert_close(
        sdpa_decode.logits, eager_decode.logits, atol=3e-5, rtol=3e-5
    )
