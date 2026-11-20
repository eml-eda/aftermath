import json

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from aftermath_kv.artifacts import load_method_config, write_artifact_manifest
from aftermath_kv.decomposition.palu import (
    GroupedLowRankProjection,
    allocate_fisher_uniform_ranks,
    fuse_value_projection,
    grouped_projection_diagnostics,
)
from aftermath_kv.evaluation.evaluate import compute_kv_compression_ratio
from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM, PaluDynamicCache
from aftermath_kv.runtime.loading import palu_model_for_export


def tiny_config():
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


def tiny_palu_config(rank=8):
    return {
        "schema_version": 1,
        "method": "palu",
        "actual_ratio": rank / 32,
        "head_group_size": 2,
        "layers": [{"k": [rank], "v": [rank]}, {"k": [rank], "v": [rank]}],
    }


def test_rank_allocator_matches_global_budget():
    fisher = [{"k": 100.0, "v": 1.0}, {"k": 0.5, "v": 0.25}]
    ranks, actual = allocate_fisher_uniform_ranks(
        fisher,
        target_ratio=0.5,
        num_kv_heads=8,
        head_dim=16,
        group_size=4,
        block_size=8,
    )

    assert actual == 0.5
    assert all(rank % 8 == 0 for layer in ranks for rank in (*layer.k, *layer.v))


def test_full_rank_whiten_projection_reconstructs_linear():
    torch.manual_seed(0)
    linear = nn.Linear(12, 8, bias=True)
    projection = GroupedLowRankProjection.from_linear_whiten(linear, [4, 4], torch.eye(12))
    inputs = torch.randn(2, 3, 12)

    torch.testing.assert_close(projection(inputs), linear(inputs), atol=2e-4, rtol=2e-4)


def test_palu_cache_is_latent_and_grows_across_decode():
    model = LlamaPaluForCausalLM(tiny_config(), palu_config=tiny_palu_config()).eval()
    prompt = model(torch.tensor([[1, 2, 3]]), use_cache=True)
    cache = prompt.past_key_values

    assert isinstance(cache, PaluDynamicCache)
    assert cache.layers[0].keys.shape == (1, 1, 3, 8)
    assert cache.layers[0].values.shape == (1, 1, 3, 8)

    decoded = model(torch.tensor([[4]]), past_key_values=cache, use_cache=True)
    assert decoded.logits.shape == (1, 1, 64)
    assert cache.get_seq_length() == 4
    generated = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=2)
    assert generated.shape == (1, 5)


def test_palu_checkpoint_round_trip(tmp_path):
    payload = tiny_palu_config()
    model = LlamaPaluForCausalLM(tiny_config(), palu_config=payload).eval()
    model.save_pretrained(tmp_path)
    (tmp_path / "palu_config.json").write_text(json.dumps(payload))
    loaded = LlamaPaluForCausalLM.from_pretrained(
        tmp_path, config=tiny_config(), palu_config=payload
    ).eval()
    inputs = torch.tensor([[1, 2, 3]])

    torch.testing.assert_close(
        loaded(inputs, use_cache=False).logits,
        model(inputs, use_cache=False).logits,
    )


def test_method_config_artifact_round_trip(tmp_path):
    payload = tiny_palu_config()
    write_artifact_manifest(
        tmp_path,
        artifact_type="compressed_model",
        method_id="palu",
        model_id="local/llama",
        model_revision="abc",
        method_config=payload,
    )

    assert load_method_config(tmp_path, "palu") == payload


def test_evaluator_uses_actual_palu_latent_dimensions(tmp_path):
    config = tiny_config()
    payload = tiny_palu_config(rank=8)
    write_artifact_manifest(
        tmp_path,
        artifact_type="compressed_model",
        method_id="palu",
        model_id="local/llama",
        model_revision="abc",
        method_config=payload,
    )

    compression = compute_kv_compression_ratio(tmp_path, "palu", config)
    assert compression["compression_ratio"] == 0.25


def test_whitening_accepts_rank_deficient_calibration_covariance():
    torch.manual_seed(0)
    linear = nn.Linear(12, 8, bias=False, dtype=torch.float16)
    samples = torch.randn(2, 12)
    covariance = samples.T @ samples

    projection = GroupedLowRankProjection.from_linear_whiten(linear, [2, 2], covariance)

    assert projection.down.weight.isfinite().all()
    assert projection.up.isfinite().all()
    assert projection.up.dtype == linear.weight.dtype


def test_export_model_uses_requested_dtype():
    model = palu_model_for_export(tiny_config(), tiny_palu_config(), torch.float16)

    assert all(
        parameter.dtype == torch.float16
        for parameter in model.parameters()
        if parameter.is_floating_point()
    )


def test_llama_full_rank_build_matches_original_model():
    torch.manual_seed(0)
    config = tiny_config()
    original = LlamaForCausalLM(config).eval()
    payload = tiny_palu_config(rank=32)
    compressed = LlamaPaluForCausalLM(config, palu_config=payload).eval()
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
        fuse_value_projection(target_attention, source_attention.o_proj, target_attention.v_proj)

    inputs = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(inputs, use_cache=False).logits,
        original(inputs, use_cache=False).logits,
        atol=5e-4,
        rtol=5e-4,
    )


def test_grouped_projection_diagnostics_detects_exact_full_rank_factorization():
    torch.manual_seed(11)
    linear = nn.Linear(12, 8, bias=False, dtype=torch.float32)
    covariance = torch.eye(12)
    projection = GroupedLowRankProjection.from_linear_whiten(
        linear, [4, 4], covariance
    )

    diagnostics = grouped_projection_diagnostics(projection, linear, covariance)

    assert diagnostics["finite"] is True
    assert diagnostics["num_groups"] == 2
    assert diagnostics["latent_rank"] == 4
    assert diagnostics["relative_weight_error"] < 1e-5
    assert diagnostics["diagonal_weighted_error"] < 1e-5
