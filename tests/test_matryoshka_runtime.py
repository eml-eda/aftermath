import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from aftermath_kv.models.matryoshka_runtime import (
    _stable_principal_basis,
    replace_attention_modules,
)


def test_stable_principal_basis_handles_degenerate_covariance() -> None:
    covariance = torch.zeros(2, 4, 4)
    covariance[1] = torch.ones(4, 4)
    covariance[1, 0, 1] += 1e-5

    basis = _stable_principal_basis(covariance)

    assert basis.shape == covariance.shape
    torch.testing.assert_close(
        basis @ basis.mT,
        torch.eye(4).expand(2, -1, -1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_stable_principal_basis_falls_back_when_eigh_fails(monkeypatch) -> None:
    covariance = torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0])).unsqueeze(0)

    def fail_eigh(*args, **kwargs):
        raise torch._C._LinAlgError("synthetic convergence failure")

    monkeypatch.setattr(torch.linalg, "eigh", fail_eigh)
    basis = _stable_principal_basis(covariance)

    torch.testing.assert_close(
        basis @ basis.mT,
        torch.eye(4).unsqueeze(0),
        atol=1e-5,
        rtol=1e-5,
    )


def _llama_config() -> LlamaConfig:
    config = LlamaConfig(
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


def _qwen_config() -> Qwen3Config:
    config = Qwen3Config(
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


def _runtime_state(layers: int, rank: int) -> dict:
    identity = torch.eye(16).repeat(2, 1, 1)
    zeros = torch.zeros(2, 16)
    return {
        "schema_version": 1,
        "layers": [
            {
                "key_basis": identity.clone(),
                "value_basis": identity.clone(),
                "key_mean": zeros.clone(),
                "value_mean": zeros.clone(),
                "rank_k": rank,
                "rank_v": rank,
            }
            for _ in range(layers)
        ],
    }


def test_llama_full_rank_equivalence_and_compressed_cache() -> None:
    torch.manual_seed(11)
    original = LlamaForCausalLM(_llama_config()).eval()
    wrapped = copy.deepcopy(original)
    replace_attention_modules(wrapped, state=_runtime_state(2, 16))
    input_ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        wrapped(input_ids, use_cache=False).logits,
        original(input_ids, use_cache=False).logits,
        atol=2e-5,
        rtol=2e-5,
    )

    compressed = copy.deepcopy(original)
    replace_attention_modules(compressed, state=_runtime_state(2, 4))
    output = compressed(input_ids, use_cache=True)
    assert output.past_key_values.layers[0].keys.shape == (1, 2, 4, 4)
    assert output.past_key_values.layers[0].values.shape == (1, 2, 4, 4)


def test_qwen3_full_rank_equivalence_and_compressed_cache() -> None:
    torch.manual_seed(12)
    original = Qwen3ForCausalLM(_qwen_config()).eval()
    wrapped = copy.deepcopy(original)
    replace_attention_modules(wrapped, state=_runtime_state(2, 16))
    input_ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        wrapped(input_ids, use_cache=False).logits,
        original(input_ids, use_cache=False).logits,
        atol=3e-5,
        rtol=3e-5,
    )

    compressed = copy.deepcopy(original)
    replace_attention_modules(compressed, state=_runtime_state(2, 4))
    output = compressed(input_ids, use_cache=True)
    assert output.past_key_values.layers[0].keys.shape == (1, 2, 4, 4)
    assert output.past_key_values.layers[0].values.shape == (1, 2, 4, 4)


def test_qwen3_sdpa_full_rank_equivalence_and_cached_decode() -> None:
    torch.manual_seed(13)
    config = _qwen_config()
    config._attn_implementation = "sdpa"
    original = Qwen3ForCausalLM(config).eval()
    wrapped = copy.deepcopy(original)
    replace_attention_modules(wrapped, state=_runtime_state(2, 16))
    input_ids = torch.tensor([[1, 2, 3, 4]])

    original_prefill = original(input_ids, use_cache=True)
    wrapped_prefill = wrapped(input_ids, use_cache=True)
    torch.testing.assert_close(
        wrapped_prefill.logits,
        original_prefill.logits,
        atol=3e-5,
        rtol=3e-5,
    )

    next_token = torch.tensor([[5]])
    original_decode = original(
        next_token, past_key_values=original_prefill.past_key_values, use_cache=True
    )
    wrapped_decode = wrapped(
        next_token, past_key_values=wrapped_prefill.past_key_values, use_cache=True
    )
    torch.testing.assert_close(
        wrapped_decode.logits,
        original_decode.logits,
        atol=3e-5,
        rtol=3e-5,
    )
