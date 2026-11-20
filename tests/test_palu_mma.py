"""Guard exact FP16 eight-product grouping against native PTX instructions."""

import pytest
import torch

pytest.importorskip("palu_vllm")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]


@pytest.mark.parametrize("rank", [24, 184, 248, 256])
@pytest.mark.parametrize("block_k", [32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_residue_first_reconstruction_masks_and_group_addressing(rank, block_k, dtype):
    from palu_vllm.reconstruction_kernels import reconstruct

    # Powers of two make the exact output representable in either storage dtype.
    # Partial token/channel tiles and distinct groups expose address/mask errors.
    times = (torch.arange(129, device="cuda") % 4 + 1).to(dtype)
    groups = torch.tensor([1, 2], device="cuda", dtype=dtype)
    columns = (torch.arange(160, device="cuda") % 4 + 1).to(dtype)
    latent = (times[:, None, None] * groups[None, :, None] / 8).expand(129, 2, rank)
    up = columns[None, :, None].expand(2, 160, rank)
    expected = (times[:, None, None] * groups[None, :, None]
                * columns[None, None, :] * (rank / 8))
    actual = reconstruct(latent, up, block_k, residue_first=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("length", [7, 137])
def test_zero_padded_grouping_matches_native_mma8(dim, length):
    import triton
    from palu_vllm.mma_probe import _scores, _scores_native8

    torch.manual_seed(19)
    heads, kv_heads = 8, 2
    q = torch.randn(1, heads, dim, device="cuda", dtype=torch.float16)
    keys = torch.randn(length, kv_heads, dim, device="cuda", dtype=q.dtype)
    grouped = torch.full((heads, length), float("nan"), device="cuda")
    native = torch.full_like(grouped, float("nan"))
    _scores[(kv_heads, triton.cdiv(length, 128))](
        q,
        keys,
        grouped,
        length,
        heads,
        kv_heads,
        dim,
        2,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    kernel = _scores_native8[(kv_heads, triton.cdiv(length, 32))](
        q,
        keys,
        native,
        length,
        heads,
        kv_heads,
        dim,
        num_warps=4,
    )
    assert ".m16n8k8.row.col.f32.f16.f16.f32" in kernel.asm["ptx"]
    assert torch.isfinite(native).all()
    torch.testing.assert_close(grouped, native, rtol=0, atol=0)
    mapping = torch.arange(heads, device="cuda") // (heads // kv_heads)
    exact = torch.einsum("hd,thd->ht", q[0].double(), keys[:, mapping].double())
    assert float((native.double() - exact).norm() / exact.norm()) < 1e-6


@pytest.mark.parametrize("rows", [7, 128])
def test_cuda_aligned_mean_square_reduction(rows):
    import triton
    import triton.language as tl
    from palu_vllm.mma import mean_square_cuda

    @triton.jit
    def reduce(Input, Output, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.arange(0, BLOCK)
        d = tl.arange(0, 128)
        x = tl.load(Input + r[:, None] * 128 + d[None, :], r[:, None] < ROWS, 0)
        result = mean_square_cuda(x, BLOCK, 128)
        tl.store(Output + r, result, r < ROWS)

    torch.manual_seed(81)
    x = torch.randn(rows, 128, device="cuda", dtype=torch.float16).float()
    actual = torch.full((rows,), float("nan"), device="cuda")
    reduce[(1,)](x, actual, rows, triton.next_power_of_2(rows), enable_fp_fusion=False)
    torch.testing.assert_close(actual, x.square().mean(-1), rtol=0, atol=0)


def test_rounded_reciprocal_matches_cuda_division():
    import triton
    from palu_vllm.mma_probe import reciprocal_probe

    torch.manual_seed(81)
    denominator = (torch.rand(2051, device="cuda") * 12).exp()
    approximate = torch.full_like(denominator, float("nan"))
    rounded = torch.full_like(denominator, float("nan"))
    reciprocal_probe[(triton.cdiv(denominator.numel(), 256),)](
        denominator, approximate, rounded, denominator.numel()
    )
    expected = torch.ones_like(denominator) / denominator
    torch.testing.assert_close(rounded, expected, rtol=0, atol=0)
    assert torch.isfinite(approximate).all()
