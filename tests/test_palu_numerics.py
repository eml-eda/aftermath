"""CPU coverage of compatible arithmetic and paged/chunked attention semantics."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("palu_vllm")

from palu_vllm.numerics import (
    HFRMSNorm,
    decode_split_count,
    numerical_mode,
    paged_sdpa,
    separate_mlp,
)
from palu_vllm.reference import paged_attention
from palu_vllm.validation import align_capture


@pytest.mark.parametrize(
    "backend",
    ["sdpa", "triton_decode", "triton_materialized", "triton_efficient", "triton_epilogue",
     "triton_cutlass", "triton_cutlass_zero8", "triton_compatible8",
     "triton_compatible8_materialized", "triton_scores"],
)
def test_experimental_decode_preserves_hf_numerics(backend):
    assert numerical_mode({"backend": backend}) == "hf"
    assert numerical_mode({"backend": backend, "numerics": "native"}) == "native"


def test_decode_split_count_defaults_and_validation():
    assert decode_split_count({"backend": "triton_decode"}) == 16
    assert decode_split_count({"backend": "triton_epilogue"}) == 1
    assert decode_split_count({"backend": "triton_compatible8_materialized"}) == 1
    assert decode_split_count({"backend": "triton_epilogue", "decode_splits": 16}) == 16
    for invalid in (True, 0, 3, 32, "16"):
        with pytest.raises(ValueError, match="split count"):
            decode_split_count({"decode_splits": invalid})


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("counts", [[3, 2], [1, 1], [5, 7]])
def test_sdpa_matches_independent_paged_oracle(normalize, counts):
    torch.manual_seed(42)
    # Two disjoint, non-contiguous page tables; GQA 4:2, independent K/V grouping.
    owner = SimpleNamespace(
        groups_k=2,
        groups_v=1,
        rank_k=3,
        rank_v=5,
        kv_heads=2,
        heads=4,
        dim=8,
        eps=1e-6,
        rope_scaling=1.0,
        inv_freq=torch.tensor([1.0, 0.1, 0.01, 0.001]),
        k_proj=SimpleNamespace(up=torch.randn(2, 8, 3) * 0.2, bias=torch.randn(2, 8)),
        k_norm=HFRMSNorm(8) if normalize else None,
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, counts[0], sum(counts)]),
        seq_lens=torch.tensor([5, 7]),
        block_table=torch.tensor([[2, 0], [3, 1]]),
    )
    cache = torch.randn(4, 1, 4, 11)
    original = cache.clone()
    query = torch.randn(sum(counts) + 2, 4, 8)
    output = torch.full((sum(counts) + 2, 4, 5), float("nan"))
    actual = paged_sdpa(owner, query, cache, metadata, output)
    expected = paged_attention(
        query,
        cache,
        metadata.block_table,
        metadata.query_start_loc,
        metadata.seq_lens,
        owner.k_proj.up,
        owner.inv_freq,
        kv_heads=2,
        groups_v=1,
        rank_v=5,
        norm_weight=owner.k_norm.weight if normalize else None,
        bias=owner.k_proj.bias,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert not actual[-2:].count_nonzero()
    torch.testing.assert_close(cache, original, rtol=0, atol=0)


def test_compatible_norm_and_mlp_rounding():
    torch.manual_seed(23)
    x = torch.randn(5, 16, dtype=torch.float16)
    residual = torch.randn_like(x)
    norm = HFRMSNorm(16).half()
    actual, saved = norm(x, residual)
    rounded = x + residual
    expected = (
        rounded.float() * torch.rsqrt(rounded.float().square().mean(-1, keepdim=True) + 1e-6)
    ).half() * norm.weight
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(saved, rounded, rtol=0, atol=0)
    gate, up, down = nn.Linear(16, 24).half(), nn.Linear(16, 24).half(), nn.Linear(24, 16).half()
    merged = nn.Linear(16, 48).half()
    with torch.no_grad():
        merged.weight.copy_(torch.cat([gate.weight, up.weight]))
        merged.bias.copy_(torch.cat([gate.bias, up.bias]))
    module = SimpleNamespace(gate_up_proj=merged, down_proj=down)
    torch.testing.assert_close(
        separate_mlp(module, x), down(torch.nn.functional.silu(gate(x)) * up(x)), rtol=0, atol=0
    )


def test_capture_filters_only_partial_prefill():
    frames = [
        {"start": 0, "end": 16},
        {"start": 16, "end": 20},
        {"start": 20, "end": 21},
        {"start": 21, "end": 22},
    ]
    records = [torch.full((1, 4), float(i)) for i in range(4)]
    logits, chunks = align_capture(records, frames, 20, 3)
    assert chunks == [16, 4]
    torch.testing.assert_close(logits, torch.cat(records[1:]))
    with pytest.raises(RuntimeError):
        align_capture(records[:-1], frames[:-1], 20, 3)
    with pytest.raises(RuntimeError):
        align_capture(records, [frames[0], frames[0], *frames[2:]], 20, 3)


def test_materialized_decode_dispatches_triton_without_sdpa(monkeypatch):
    import sys

    calls = []

    def decode(*args, **kwargs):
        calls.append((args, kwargs))
        kwargs["output"].fill_(0.25)
        return kwargs["output"]

    def forbidden_sdpa(*args, **kwargs):
        raise AssertionError("Single-token staged decode must execute Triton, not SDPA")

    monkeypatch.setitem(sys.modules, "palu_vllm.kernels", SimpleNamespace(paged_decode_gqa=decode))
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", forbidden_sdpa)
    owner = SimpleNamespace(
        heads=4, kv_heads=2, dim=8, groups_k=1, groups_v=1, rank_k=3, rank_v=5,
        eps=1e-6, rope_scaling=1.0, inv_freq=torch.tensor([1.0, 0.1, 0.01, 0.001]),
        k_proj=SimpleNamespace(up=torch.randn(1, 16, 3), bias=None), k_norm=None,
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1]), seq_lens=torch.tensor([3]),
        block_table=torch.tensor([[1]]),
    )
    query = torch.randn(2, 4, 8)  # One real token, one runner-padding row.
    cache = torch.randn(2, 1, 4, 8)
    original = cache.clone()
    output = torch.full((2, 4, 5), float("nan"))
    paged_sdpa(
        owner, query, cache, metadata, output, decode_kernel=True,
        decode_arithmetic="efficient_cutlass_compatible", decode_splits=1,
    )
    assert len(calls) == 1
    args, options = calls[0]
    assert args[0].shape == (1, 4, 8)
    assert options["arithmetic"] == "efficient_cutlass_compatible"
    assert options["splits"] == 1
    assert options["dense_keys"].shape == (3, 2, 8)
    assert options["dense_keys"].is_contiguous()
    torch.testing.assert_close(output[0], torch.full((4, 5), 0.25))
    assert not output[1].count_nonzero()
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
