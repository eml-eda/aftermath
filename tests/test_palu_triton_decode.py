"""GPU checks for grouped-query decode against independent materialized SDPA."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("palu_vllm")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]


def test_production_kernel_stats_preserve_output():
    from palu_vllm.kernels import paged_decode_gqa

    torch.manual_seed(17)
    query = torch.randn(1, 4, 128, device="cuda", dtype=torch.float16)
    cache = torch.randn(2, 1, 16, 128, device="cuda", dtype=query.dtype)
    up = torch.randn(1, 128, 64, device="cuda", dtype=query.dtype) * 0.1
    args = (
        query, cache, torch.tensor([[1, 0]], device="cuda", dtype=torch.int32),
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        torch.tensor([29], device="cuda", dtype=torch.int32), up,
        1 / (10000 ** (torch.arange(0, 128, 2, device="cuda").float() / 128)),
    )
    options = dict(kv_heads=1, groups_v=1, rank_v=64, splits=1,
                   arithmetic="efficient_cutlass_compatible")
    expected = paged_decode_gqa(*args, **options)
    stats = {}
    actual = paged_decode_gqa(*args, kernel_stats=stats, **options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["registers"] > 0 and stats["spills"] >= 0


@pytest.mark.parametrize("rank", [184, 248])
@pytest.mark.parametrize("tile", [32, 64, 128])
@pytest.mark.parametrize("lookup", [False, True])
def test_fused_reconstruction_traversal_matches_standalone(rank, tile, lookup):
    from palu_vllm.kernels import paged_decode_gqa
    from palu_vllm.reconstruction_kernels import reconstruct

    torch.manual_seed(101)
    length, groups, heads, dim, rv = 137, 2, 8, 128, 64
    cache = torch.randn(9, 1, 16, groups * (rank + rv), device="cuda", dtype=torch.float16)
    up = torch.randn(groups, 512, rank, device="cuda", dtype=cache.dtype) * 0.1
    query = torch.randn(1, heads, dim, device="cuda", dtype=cache.dtype)
    capture = {}
    output = paged_decode_gqa(
        query, cache, torch.arange(9, device="cuda", dtype=torch.int32)[None],
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        torch.tensor([length], device="cuda", dtype=torch.int32), up,
        1 / (10000 ** (torch.arange(0, dim, 2, device="cuda").float() / dim)),
        kv_heads=heads, groups_v=groups, rank_v=rv, splits=1,
        arithmetic="efficient_cutlass_compatible", reconstruction_tile=tile, capture=capture,
        reconstruction_panels=(
            torch.full((145,), (rank % tile) // 32, device="cuda", dtype=torch.uint8)
            if lookup else None
        ),
    )
    latent = cache.reshape(-1, groups * (rank + rv))[:length, :groups * rank]
    expected = reconstruct(latent.reshape(length, groups, rank), up, tile, True)
    torch.testing.assert_close(
        capture["raw_keys"], expected.reshape(length, heads, dim).float(), rtol=0, atol=0
    )
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("length", [7, 1025])
@pytest.mark.parametrize("materialized", [False, True])
def test_grouped_decode(dtype, norm, length, materialized, arithmetic="compensated"):
    from palu_vllm.kernels import paged_decode_gqa
    from palu_vllm.numerics import HFRMSNorm, paged_sdpa

    torch.manual_seed(72)
    device = "cuda"
    heads, kv_heads, dim, rk, rv = 8, 2, 128, 184, 248
    pages = (length + 15) // 16
    owner = SimpleNamespace(
        heads=heads,
        kv_heads=kv_heads,
        dim=dim,
        groups_k=1,
        groups_v=2,
        rank_k=rk,
        rank_v=rv,
        eps=1e-6,
        rope_scaling=1.0,
        inv_freq=1 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim)),
        k_proj=SimpleNamespace(
            up=torch.randn(1, 256, rk, device=device, dtype=dtype) * 0.1,
            bias=torch.randn(1, 256, device=device, dtype=dtype) * 0.01,
        ),
        k_norm=HFRMSNorm(dim).to(device=device, dtype=dtype) if norm else None,
    )
    cache = torch.randn(pages * 2, 1, 16, rk + 2 * rv, device=device, dtype=dtype)
    metadata = SimpleNamespace(
        block_table=torch.randperm(pages * 2, device=device).reshape(2, pages).int(),
        query_start_loc=torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
        seq_lens=torch.tensor([length, max(1, length - 3)], device=device, dtype=torch.int32),
    )
    # Extra row emulates runner padding: it must stay zero.
    query = torch.randn(3, heads, dim, device=device, dtype=dtype)
    expected = paged_sdpa(owner, query, cache, metadata, query.new_empty(3, heads, rv))
    if materialized:
        actual = paged_sdpa(
            owner, query, cache, metadata, torch.empty_like(expected), decode_kernel=True
        )
    else:
        actual = paged_decode_gqa(
            query,
            cache,
            metadata.block_table,
            metadata.query_start_loc,
            metadata.seq_lens,
            owner.k_proj.up,
            owner.inv_freq,
            kv_heads=kv_heads,
            groups_v=2,
            rank_v=rv,
            norm_weight=owner.k_norm.weight if norm else None,
            bias=owner.k_proj.bias,
            arithmetic=arithmetic,
        )
    error = (actual[:2].float() - expected[:2].float()).flatten(1).norm(dim=-1)
    relative = error / expected[:2].float().flatten(1).norm(dim=-1)
    assert torch.isfinite(actual).all()
    assert relative.max().item() < (0.003 if dtype == torch.bfloat16 else 0.001)
    assert not actual[-1].count_nonzero()


def test_lookup_selects_per_request_not_per_batch():
    from palu_vllm.kernels import paged_decode_gqa

    torch.manual_seed(207)
    rank, rv, heads, dim = 184, 64, 8, 128
    cache = torch.randn(24, 1, 16, 2 * (rank + rv), device="cuda", dtype=torch.float16)
    up = torch.randn(2, 512, rank, device="cuda", dtype=cache.dtype) * 0.1
    query = torch.randn(2, heads, dim, device="cuda", dtype=cache.dtype)
    pages = torch.arange(24, device="cuda", dtype=torch.int32).reshape(2, 12)
    lengths = torch.tensor([128, 192], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    freq = 1 / (10000 ** (torch.arange(0, dim, 2, device="cuda").float() / dim))
    panels = torch.zeros(193, device="cuda", dtype=torch.uint8)
    panels[128] = 1  # Different traversal for the two concurrent requests.
    options = dict(kv_heads=heads, groups_v=2, rank_v=rv, splits=1,
                   arithmetic="efficient_cutlass_compatible")
    actual = paged_decode_gqa(query, cache, pages, starts, lengths, up, freq,
                             reconstruction_panels=panels, **options)
    for index, tile in enumerate((64, 32)):
        expected = paged_decode_gqa(
            query[index:index + 1], cache, pages[index:index + 1], starts[:2],
            lengths[index:index + 1], up, freq, reconstruction_tile=tile, **options,
        )
        torch.testing.assert_close(actual[index:index + 1], expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize(
    "arithmetic",
    [
        "efficient_control",
        "efficient_epilogue",
        "efficient_fma",
        "efficient_cutlass",
        "efficient_cutlass_mma8",
        "efficient_cutlass_zero8",
        "efficient_cutlass_compatible",
    ],
)
def test_efficient_arithmetic_control(dtype, norm, arithmetic):
    test_grouped_decode(dtype, norm, 1025, False, arithmetic=arithmetic)


@pytest.mark.parametrize(
    "arithmetic",
    ["compensated", "efficient_epilogue", "efficient_cutlass", "efficient_cutlass_zero8",
     "efficient_cutlass_compatible"],
)
@pytest.mark.parametrize("splits", [1, 16])
def test_intermediate_capture_preserves_output(arithmetic, splits):
    from palu_vllm.kernels import paged_decode_gqa

    torch.manual_seed(91)
    device, dtype = "cuda", torch.float16
    length, heads, dim, rank_k, rank_v = 35, 4, 64, 24, 32
    query = torch.randn(1, heads, dim, device=device, dtype=dtype)
    cache = torch.randn(3, 1, 16, rank_k + rank_v, device=device, dtype=dtype)
    original = cache.clone()
    up = torch.randn(1, dim, rank_k, device=device, dtype=dtype) * 0.1
    frequency = 1 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    args = (
        query,
        cache,
        torch.tensor([[2, 0, 1]], device=device, dtype=torch.int32),
        torch.tensor([0, 1], device=device, dtype=torch.int32),
        torch.tensor([length], device=device, dtype=torch.int32),
        up,
        frequency,
    )
    options = dict(kv_heads=1, groups_v=1, rank_v=rank_v, splits=splits, arithmetic=arithmetic)
    expected = paged_decode_gqa(*args, **options)
    capture = {}
    actual = paged_decode_gqa(*args, capture=capture, **options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
    assert capture["keys"].shape == (length, 1, dim)
    assert capture["scores"].shape == (heads, length)
    assert torch.isfinite(capture["keys"]).all()
    assert torch.isfinite(capture["scores"]).all()
    assert torch.isfinite(capture["probabilities"]).all()
    scores = torch.einsum("hd,td->ht", query[0].double(), capture["keys"][:, 0].double())
    torch.testing.assert_close(capture["scores"].double(), scores * dim**-0.5, rtol=1e-5, atol=2e-5)
    observed_lse = capture["split_lse"][:, 0].double().logsumexp(0)
    torch.testing.assert_close(
        observed_lse, capture["scores"].double().logsumexp(-1), rtol=1e-5, atol=2e-5
    )
    with pytest.raises(ValueError, match="must be empty"):
        paged_decode_gqa(*args, capture=capture, **options)
