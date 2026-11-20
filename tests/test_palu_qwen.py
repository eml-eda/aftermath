import json

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from aftermath_kv.decomposition.palu import GroupedLowRankProjection, fuse_value_projection
from aftermath_kv.models.modeling_llama_palu import PaluDynamicCache
from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM
from aftermath_kv.runtime.loading import palu_model_for_export


def tiny_qwen_config():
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


def tiny_palu_config(rank=8):
    return {
        "schema_version": 1,
        "method": "palu",
        "actual_ratio": rank / 32,
        "head_group_size": 2,
        "layers": [{"k": [rank], "v": [rank]}, {"k": [rank], "v": [rank]}],
    }


def test_qwen_palu_cache_round_trip_and_generation(tmp_path):
    config = tiny_qwen_config()
    payload = tiny_palu_config()
    model = Qwen3PaluForCausalLM(config, palu_config=payload).eval()
    prompt = model(torch.tensor([[1, 2, 3]]), use_cache=True)

    assert isinstance(prompt.past_key_values, PaluDynamicCache)
    assert prompt.past_key_values.layers[0].keys.shape == (1, 1, 3, 8)
    assert model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=2).shape == (1, 5)

    model.save_pretrained(tmp_path)
    (tmp_path / "palu_config.json").write_text(json.dumps(payload))
    loaded = Qwen3PaluForCausalLM.from_pretrained(
        tmp_path, config=config, palu_config=payload
    ).eval()
    inputs = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(
        loaded(inputs, use_cache=False).logits,
        model(inputs, use_cache=False).logits,
    )


def test_qwen_palu_last_token_logits_match_full_forward():
    model = Qwen3PaluForCausalLM(tiny_qwen_config(), palu_config=tiny_palu_config()).eval()
    inputs = torch.tensor([[1, 2, 3, 4]])

    with torch.no_grad():
        full = model(inputs, use_cache=False).logits
        last = model(inputs, use_cache=False, logits_to_keep=1).logits

    assert last.shape == (1, 1, model.config.vocab_size)
    torch.testing.assert_close(last, full[:, -1:, :])


def test_qwen_export_dispatches_to_qwen_model():
    model = palu_model_for_export(tiny_qwen_config(), tiny_palu_config(), torch.float16)

    assert isinstance(model, Qwen3PaluForCausalLM)


def test_qwen_full_rank_build_matches_original_model():
    torch.manual_seed(0)
    config = tiny_qwen_config()
    original = Qwen3ForCausalLM(config).eval()
    payload = tiny_palu_config(rank=32)
    compressed = Qwen3PaluForCausalLM(config, palu_config=payload).eval()
    target_state = compressed.state_dict()
    compatible_state = {
        name: value
        for name, value in original.state_dict().items()
        if name in target_state and target_state[name].shape == value.shape
    }
    compressed.load_state_dict(compatible_state, strict=False)

    covariance = torch.eye(config.hidden_size)
    for source_layer, target_layer in zip(
        original.model.layers, compressed.model.layers, strict=True
    ):
        source_attention = source_layer.self_attn
        target_attention = target_layer.self_attn
        target_attention.k_proj = GroupedLowRankProjection.from_linear_whiten(
            source_attention.k_proj, [32], covariance
        )
        target_attention.v_proj = GroupedLowRankProjection.from_linear_whiten(
            source_attention.v_proj, [32], covariance
        )
        fuse_value_projection(
            target_attention, source_attention.o_proj, target_attention.v_proj
        )

    inputs = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(inputs, use_cache=False).logits,
        original(inputs, use_cache=False).logits,
        atol=5e-4,
        rtol=5e-4,
    )
