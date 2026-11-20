"""Small raw-key GEMM controls for diagnosing reduction order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reconstruct(
    Latent, Up, Output, Length, Groups: tl.constexpr, Width: tl.constexpr,
    Rank: tl.constexpr, BLOCK_K: tl.constexpr, RESIDUE_FIRST: tl.constexpr,
):
    times = tl.program_id(0) * 128 + tl.arange(0, 128)
    columns = tl.program_id(1) * 128 + tl.arange(0, 128)
    group = tl.program_id(2)
    rs = tl.arange(0, BLOCK_K)
    acc = tl.zeros((128, 128), tl.float32)
    residue: tl.constexpr = Rank % BLOCK_K or BLOCK_K
    for block in range(tl.cdiv(Rank, BLOCK_K)):
        if RESIDUE_FIRST:
            offset = tl.where(block == 0, 0, residue + (block - 1) * BLOCK_K)
            valid = (offset + rs < Rank) & ((block != 0) | (rs < residue))
        else:
            offset = block * BLOCK_K
            valid = offset + rs < Rank
        z = tl.load(
            Latent + (times[:, None] * Groups + group) * Rank + offset + rs[None, :],
            (times[:, None] < Length) & valid[None, :], 0,
        )
        up = tl.load(
            Up + (group * Width + columns[None, :]) * Rank + offset + rs[:, None],
            (columns[None, :] < Width) & valid[:, None], 0,
        )
        acc = tl.dot(z, up, acc)
    tl.store(
        Output + (times[:, None] * Groups + group) * Width + columns[None, :], acc,
        (times[:, None] < Length) & (columns[None, :] < Width),
    )


def reconstruct(latent: torch.Tensor, up: torch.Tensor, block_k=32, residue_first=False):
    """Diagnostic only: match the fused GEMM layout with a controlled K traversal."""
    if latent.ndim != 3 or up.ndim != 3 or latent.shape[1:] != (up.shape[0], up.shape[2]):
        raise ValueError("Expected latent [tokens, groups, rank] and up [groups, width, rank]")
    if block_k not in (32, 64, 128) or latent.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Half inputs and a 32/64/128-element reduction tile are required")
    if latent.device != up.device or latent.dtype != up.dtype or not latent.is_cuda:
        raise ValueError("Inputs must share a CUDA device and dtype")
    length, groups, rank = latent.shape
    width = up.shape[1]
    output = latent.new_empty(length, groups, width)
    _reconstruct[(triton.cdiv(length, 128), triton.cdiv(width, 128), groups)](
        latent.contiguous(), up.contiguous(), output, length, groups, width, rank,
        block_k, residue_first, enable_fp_fusion=False, num_warps=4, num_stages=1,
    )
    return output
