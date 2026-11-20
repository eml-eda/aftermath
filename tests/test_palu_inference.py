"""Run with PYTHONPATH=inference/vllm_palu/src; no vLLM dependency on CPU."""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config

try:
    from palu_vllm.bundle import cache_accounting, export_bundle, layer_geometry, verify_bundle
    from palu_vllm.reference import paged_attention, rotate, write_cache
except ModuleNotFoundError:
    pytest.skip(
        "Use the inference environment or its src directory on PYTHONPATH", allow_module_level=True
    )


def test_grouped_cache_accounting_and_invalid_ranks():
    config = dict(hidden_size=512, num_attention_heads=8, num_key_value_heads=4, head_dim=64)
    layers = [{"k": [40, 40], "v": [56]}] * 2
    cost = cache_accounting(config, layers)
    assert cost["latent_bytes_per_token"] == 2 * 2 * (80 + 56)
    assert cost["dense_bytes_per_token"] == 2 * 2 * 2 * 4 * 64
    assert cost["output_projection_widths"] == [448, 448]
    with pytest.raises(ValueError, match="Uniform"):
        layer_geometry(config, {"k": [32, 40], "v": [56]})
    with pytest.raises(ValueError, match="Reordered"):
        layer_geometry(config, {"k": [40, 40], "v": [56], "k_head_order": [1, 0, 2, 3]})


def test_export_preserves_refined_weights_and_detects_tampering(tmp_path):
    source, bundle = tmp_path / "source", tmp_path / "bundle"
    source.mkdir()
    config = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=32,
    )
    config.save_pretrained(source)
    prefix = "model.layers.0.self_attn."
    weights = {
        prefix + "q_proj.weight": torch.randn(256, 64).half(),
        prefix + "k_proj.down.weight": torch.randn(40, 64).half(),
        prefix + "k_proj.up": torch.randn(1, 128, 40).half(),
        prefix + "v_proj.down.weight": torch.randn(56, 64).half(),
        prefix + "o_proj.weight": torch.randn(64, 224).half(),
    }
    save_file(weights, source / "model.safetensors")
    (source / "palu_config.json").write_text(
        json.dumps(
            {
                "method": "palu",
                "layers": [{"k": [40], "v": [56]}],
                "decoder_finetune": {"accepted_layers": 1},
            }
        )
    )
    manifest = export_bundle(source, bundle)
    assert verify_bundle(bundle) == manifest
    assert (source / "model.safetensors").read_bytes() == (
        bundle / "model.safetensors"
    ).read_bytes()
    assert manifest["refinement"]["accepted_layers"] == 1
    with pytest.raises(FileExistsError):
        export_bundle(source, bundle)
    config_path = bundle / "config.json"
    config_path.write_text(config_path.read_text() + " ")
    with pytest.raises(ValueError, match="configuration checksum"):
        verify_bundle(bundle)


def test_full_rank_paged_oracle_matches_dense_gqa():
    torch.manual_seed(1373)
    dim, length, heads, kv_heads = 8, 19, 8, 4
    keys = torch.randn(length, 2, 2 * dim)
    values = torch.randn_like(keys)
    up = torch.eye(2 * dim).repeat(2, 1, 1)
    freq = 1 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    table = torch.tensor([[2, 0]])
    cache = torch.zeros(3, 1, 16, 8 * dim)
    times = torch.arange(length)
    write_cache(cache, keys, values, table[0, times // 16] * 16 + times % 16)
    query = torch.randn(3, heads, dim)
    query = rotate(query, torch.arange(16, 19)[:, None], freq)
    actual = paged_attention(
        query,
        cache,
        table,
        torch.tensor([0, 3]),
        torch.tensor([19]),
        up,
        freq,
        kv_heads=kv_heads,
        groups_v=2,
        rank_v=2 * dim,
    )
    k = keys.view(length, kv_heads, dim)
    k = rotate(k, times[:, None], freq)
    expected = torch.empty_like(actual)
    for index in range(3):
        for head in range(heads):
            kh = head // 2
            probs = (query[index, head] @ k[: 17 + index, kh].T / dim**0.5).softmax(-1)
            expected[index, head] = probs @ values[: 17 + index, kh // 2]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("norm", [False, True])
def test_triton_mixed_requests_noncontiguous_pages_and_partial_ranks(dtype, norm):
    from palu_vllm import kernels

    torch.manual_seed(1373)
    device = "cuda"
    dim, rk, rv = 64, 40, 56
    table = torch.tensor([[4, 0, 6], [5, 1, 3]], device=device, dtype=torch.int32)
    cache = torch.full((8, 1, 16, 2 * rk + rv), float("nan"), device=device, dtype=dtype)
    oracle_cache = cache.clone()
    for req, length in enumerate([47, 35]):
        keys = torch.randn(length, 2, rk, device=device, dtype=dtype) * 0.1
        values = torch.randn(length, 1, rv, device=device, dtype=dtype)
        times = torch.arange(length, device=device)
        slots = table[req, times // 16].long() * 16 + times % 16
        kernels.write_cache(cache, keys, values, slots)
        write_cache(oracle_cache, keys, values, slots)
    torch.testing.assert_close(cache, oracle_cache, equal_nan=True)
    up = torch.randn(2, 128, rk, device=device, dtype=dtype) * 0.1
    bias = torch.randn(2, 128, device=device, dtype=dtype) * 0.01
    query = torch.randn(20, 8, dim, device=device, dtype=dtype)
    freq = 1 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    starts = torch.tensor([0, 17, 20], device=device, dtype=torch.int32)
    lengths = torch.tensor([47, 35], device=device, dtype=torch.int32)
    options = dict(
        kv_heads=4,
        groups_v=1,
        rank_v=rv,
        bias=bias,
        norm_weight=torch.ones(dim, device=device, dtype=dtype) if norm else None,
    )
    expected = paged_attention(query, cache, table, starts, lengths, up, freq, **options)
    actual = kernels.paged_attention(
        query, cache, table, starts, lengths, up, freq, max_query_len=17, **options
    )
    relative = (actual.float() - expected.float()).flatten(1).norm(
        dim=-1
    ) / expected.float().flatten(1).norm(dim=-1)
    assert torch.isfinite(actual).all()
    assert relative.max() < 1e-2
