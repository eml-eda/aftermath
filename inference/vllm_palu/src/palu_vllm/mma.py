"""Explicit tensor-core accumulation groupings used by attention controls."""

import triton
import triton.language as tl


@triton.jit
def dot_zero8(a, b, acc, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    """Accumulate eight half products before rounding the running FP32 sum.

    A zero-padded k16 operation supplies the k8 arithmetic grouping without
    relying on Triton's default instruction selection. No operand bits are
    discarded, unlike using TF32 as a proxy for the FP16 k8 instruction.
    """
    tl.static_assert(K % 8 == 0, "Eight-product grouping requires K divisible by eight")
    offsets = tl.arange(0, 16)
    for start in tl.static_range(0, K, 8):
        indices = tl.minimum(start + offsets, K - 1)
        av = tl.gather(a, tl.broadcast_to(indices[None, :], (M, 16)), 1)
        bv = tl.gather(b, tl.broadcast_to(indices[:, None], (16, N)), 0)
        av = tl.where(offsets[None, :] < 8, av, 0)
        bv = tl.where(offsets[:, None] < 8, bv, 0)
        acc = tl.dot(av, bv, acc)
    return acc


@triton.jit
def mean_square_cuda(x, R: tl.constexpr, D: tl.constexpr):
    """FP32 CUDA Reduce.cuh vectorized-input order for aligned D=128."""
    tl.static_assert(D == 128, "This source-compatible reduction is validated for D=128")
    square = x * x
    columns = 4 * tl.arange(0, D // 4)
    value = tl.gather(square, tl.broadcast_to(columns[None, :], (R, D // 4)), 1)
    for index in tl.static_range(1, 4):
        value = value + tl.gather(
            square, tl.broadcast_to((columns + index)[None, :], (R, D // 4)), 1
        )
    # Force CUDA's decreasing-offset shuffle tree, rather than allowing a
    # layout-dependent reduction to regroup the lane-local vector sums.
    lane = tl.arange(0, D // 4)
    for stage in tl.static_range(0, 8):
        shift = (D // 8) >> stage
        if shift > 0:
            other = tl.gather(
                value,
                tl.broadcast_to(tl.minimum(lane + shift, D // 4 - 1)[None, :], (R, D // 4)),
                1,
            )
            value = value + other
    first = tl.reshape(tl.gather(value, tl.zeros((R, 1), tl.int32), 1), (R,))
    return first * (1.0 / D)


@triton.jit
def update_cutlass_denominator(prob, previous, alpha, M: tl.constexpr):
    """32x128 CUTLASS row reduction: lane fragments, XOR1/2, then four warps."""
    lane = tl.arange(0, 16)
    base = (lane // 4) * 32 + (lane % 4) * 2
    values = tl.zeros((M, 16), tl.float32)
    for column in tl.static_range(0, 4):
        for pair in tl.static_range(0, 2):
            index = base + column * 8 + pair
            values = values + tl.gather(prob, tl.broadcast_to(index[None, :], (M, 16)), 1)
    warp = tl.arange(0, 4) * 4
    a = tl.gather(values, tl.broadcast_to(warp[None, :], (M, 4)), 1)
    b = tl.gather(values, tl.broadcast_to((warp + 1)[None, :], (M, 4)), 1)
    c = tl.gather(values, tl.broadcast_to((warp + 2)[None, :], (M, 4)), 1)
    d = tl.gather(values, tl.broadcast_to((warp + 3)[None, :], (M, 4)), 1)
    totals = (a + b) + (c + d)
    result = previous * alpha
    for index in tl.static_range(0, 4):
        result = result + tl.reshape(tl.gather(totals, tl.full((M, 1), index, tl.int32), 1), (M,))
    return result
