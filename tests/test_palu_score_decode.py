"""Independent eager-math tests for experimental paged score staging."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("palu_vllm")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]


@pytest.mark.parametrize("length", [1, 137, 1025])
@pytest.mark.parametrize("norm_bias", [False, True])
@pytest.mark.parametrize("groups_v", [1, 2])
@pytest.mark.parametrize("groups_k", [1, 2])
@pytest.mark.parametrize("softmax_mode", ["global", "compatible", "library"])
def test_score_staging_matches_eager(length, norm_bias, groups_v, groups_k, softmax_mode):
    from palu_vllm.numerics import HFRMSNorm
    from palu_vllm.reference import rotate
    from palu_vllm.score_decode import paged_score_decode

    torch.manual_seed(31)
    dtype, device = torch.float16, "cuda"
    hq, hk, dim, gk, rk, rv = 8, 2, 128, groups_k, 184, 73
    pages = (length + 15) // 16
    owner = SimpleNamespace(
        heads=hq, kv_heads=hk, dim=dim, groups_k=gk, groups_v=groups_v, rank_k=rk,
        rank_v=rv, eps=1e-6, rope_scaling=1.0,
        inv_freq=1 / (1000000 ** (torch.arange(0, dim, 2, device=device).float() / dim)),
        k_norm=HFRMSNorm(dim).to(device, dtype) if norm_bias else None,
        k_proj=SimpleNamespace(
            up=torch.randn(gk, hk // gk * dim, rk, device=device, dtype=dtype) * 0.05,
            bias=torch.randn(gk, hk // gk * dim, device=device, dtype=dtype) * 0.01
            if norm_bias else None,
        ),
    )
    cache = torch.randn(pages * 3, 1, 16, gk * rk + groups_v * rv, device=device, dtype=dtype)
    metadata = SimpleNamespace(
        block_table=torch.randperm(pages * 3, device=device).reshape(3, pages).int(),
        query_start_loc=torch.tensor([0, 1, 2, 2], device=device, dtype=torch.int32),
        seq_lens=torch.tensor([length, max(1, length - 9), 0], device=device, dtype=torch.int32),
        max_query_len=1,
    )
    query = torch.randn(3, hq, dim, device=device, dtype=dtype)
    output = torch.empty(3, hq, rv, device=device, dtype=dtype)
    diagnostics = {}
    actual = paged_score_decode(owner, query, cache, metadata, output, diagnostics=diagnostics,
                               softmax_mode=softmax_mode)
    for request, count in enumerate([length, max(1, length - 9)]):
        ts = torch.arange(count, device=device)
        states = cache[metadata.block_table[request, ts // 16].long(), 0, ts % 16]
        latent = states[:, :gk * rk].reshape(count, gk, rk)
        keys = torch.einsum("tgr,gdr->tgd", latent, owner.k_proj.up)
        if norm_bias:
            keys = keys + owner.k_proj.bias
        keys = keys.reshape(count, hk, dim)
        if norm_bias:
            keys = owner.k_norm(keys)
        keys = rotate(keys, ts[:, None], owner.inv_freq, 1.0)
        kv = torch.arange(hq, device=device) // (hq // hk)
        # FP32 score output: independently accumulate the FP16 operands in FP32.
        scores = torch.einsum("hd,thd->ht", query[request].float(), keys[:, kv].float()) * dim**-0.5
        torch.testing.assert_close(diagnostics["scores"][request, :, :count], scores,
                                   atol=0.006, rtol=0.006)
        probs = torch.softmax(scores, dim=-1).to(dtype)
        values = states[:, gk * rk:].reshape(count, groups_v, rv)[:, kv // (hk // groups_v)]
        expected = torch.einsum("ht,thr->hr", probs.float(), values.float()).to(dtype)
        torch.testing.assert_close(actual[request], expected, atol=0.003, rtol=0.01)
        assert torch.isneginf(diagnostics["scores"][request, :, count:]).all()
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[2]) == 0
    assert diagnostics["score_bytes"] == 3 * hq * pages * 16 * 4
    assert diagnostics["registers"] > 0


def test_score_staging_rejects_bf16():
    from palu_vllm.score_decode import paged_score_decode

    with pytest.raises(ValueError, match="FP16"):
        paged_score_decode(SimpleNamespace(dim=128), torch.empty(1, device="cuda", dtype=torch.bfloat16),
                           None, None, None)
