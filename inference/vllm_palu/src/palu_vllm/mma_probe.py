"""Small diagnostic QK kernels isolating tensor-core accumulation grouping."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from palu_vllm.mma import dot_zero8


@triton.jit
def exp2_probe(X, Approx, Accurate, Size: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(X + offsets, offsets < Size, 0)
    tl.store(Approx + offsets, tl.exp2(x), offsets < Size)
    tl.store(Accurate + offsets, libdevice.exp2(x), offsets < Size)


@triton.jit
def rsqrt_probe(X, Out, Size: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    value = tl.load(X + offsets, offsets < Size, 1)
    tl.store(Out + offsets, tl.rsqrt(value), offsets < Size)


@triton.jit
def reciprocal_probe(X, Approx, Rounded, Size: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    value = tl.load(X + offsets, offsets < Size, 1)
    tl.store(Approx + offsets, 1.0 / value, offsets < Size)
    tl.store(Rounded + offsets, tl.div_rn(1.0, value), offsets < Size)

# Register fragments follow NVIDIA PTX ISA's mma.m16n8k8 FP16 mapping.
# This deliberately uses physical lane IDs; the scalar side-effecting asm
# executes once on every thread in a 4-warp CTA and writes disjoint scores.
_NATIVE8 = tl.constexpr(r"""{
 .reg .pred p0, p1, pb, pc0, pc1, ps;
 .reg .u32 lane, tid, warp, row, col, q0, q1, kt, t0, t1, depth, kval, idx;
 .reg .b32 a0, a1, b0;
 .reg .u64 off, addr;
 .reg .f32 c0, c1, c2, c3;
 mov.u32 lane, %laneid;
 mov.u32 tid, %tid.x;
 shr.u32 warp, tid, 5;
 shr.u32 row, lane, 2;
 and.b32 col, lane, 3;
 shl.b32 col, col, 1;
 mad.lo.u32 q0, $4, $9, row;
 add.u32 q1, q0, 8;
 setp.lt.u32 p0, row, $9;
 add.u32 idx, row, 8;
 setp.lt.u32 p1, idx, $9;
 mad.lo.u32 idx, $5, 32, row;
 mad.lo.u32 kt, warp, 8, idx;
 setp.lt.u32 pb, kt, $6;
 mad.lo.u32 idx, $5, 32, col;
 mad.lo.u32 t0, warp, 8, idx;
 add.u32 t1, t0, 1;
 setp.lt.u32 pc0, t0, $6;
 setp.lt.u32 pc1, t1, $6;
 mov.f32 c0, 0f00000000;
 mov.f32 c1, 0f00000000;
 mov.f32 c2, 0f00000000;
 mov.f32 c3, 0f00000000;
 mov.u32 depth, 0;
 LOOP_K8:
 add.u32 kval, depth, col;
 mov.b32 a0, 0;
 mov.b32 a1, 0;
 mov.b32 b0, 0;
 mad.lo.u32 idx, q0, $7, kval;
 mul.wide.u32 off, idx, 2;
 add.u64 addr, $1, off;
 @p0 ld.global.u32 a0, [addr];
 mad.lo.u32 idx, q1, $7, kval;
 mul.wide.u32 off, idx, 2;
 add.u64 addr, $1, off;
 @p1 ld.global.u32 a1, [addr];
 mad.lo.u32 idx, kt, $8, $4;
 mad.lo.u32 idx, idx, $7, kval;
 mul.wide.u32 off, idx, 2;
 add.u64 addr, $2, off;
 @pb ld.global.u32 b0, [addr];
 mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
  {c0,c1,c2,c3}, {a0,a1}, {b0}, {c0,c1,c2,c3};
 add.u32 depth, depth, 8;
 setp.lt.u32 ps, depth, $7;
 @ps bra LOOP_K8;
 and.pred ps, p0, pc0;
 mad.lo.u32 idx, q0, $6, t0;
 mul.wide.u32 off, idx, 4;
 add.u64 addr, $3, off;
 @ps st.global.f32 [addr], c0;
 and.pred ps, p0, pc1;
 mad.lo.u32 idx, q0, $6, t1;
 mul.wide.u32 off, idx, 4;
 add.u64 addr, $3, off;
 @ps st.global.f32 [addr], c1;
 and.pred ps, p1, pc0;
 mad.lo.u32 idx, q1, $6, t0;
 mul.wide.u32 off, idx, 4;
 add.u64 addr, $3, off;
 @ps st.global.f32 [addr], c2;
 and.pred ps, p1, pc1;
 mad.lo.u32 idx, q1, $6, t1;
 mul.wide.u32 off, idx, 4;
 add.u64 addr, $3, off;
 @ps st.global.f32 [addr], c3;
 mov.u32 $0, 0;
}""")


@triton.jit
def _scores_native8(
    Q, Keys, Out, Length: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr
):
    tl.inline_asm_elementwise(
        _NATIVE8,
        constraints="=r,l,l,l,r,r,r,n,n,n",
        args=[
            Q.to(tl.uint64),
            Keys.to(tl.uint64),
            Out.to(tl.uint64),
            tl.program_id(0),
            tl.program_id(1),
            Length,
            D,
            HKV,
            HQ // HKV,
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _scores(
    Q,
    Keys,
    Out,
    Length: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    MODE: tl.constexpr,
    M: tl.constexpr = 32,
    N: tl.constexpr = 128,
):
    kh = tl.program_id(0)
    times = tl.program_id(1) * N + tl.arange(0, N)
    heads = kh * (HQ // HKV) + tl.arange(0, M)
    valid_h = tl.arange(0, M) < HQ // HKV
    ds = tl.arange(0, D)
    q = tl.load(Q + heads[:, None] * D + ds[None, :], valid_h[:, None], 0)
    k = tl.load(Keys + (times[:, None] * HKV + kh) * D + ds[None, :], times[:, None] < Length, 0)
    if MODE == 0:
        scores = tl.dot(q, tl.trans(k))
    elif MODE == 1:
        scores = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="tf32")
    else:
        scores = dot_zero8(q, tl.trans(k), tl.full((M, N), 0, tl.float32), M, N, D)
    tl.store(
        Out + heads[:, None] * Length + times[None, :],
        scores,
        valid_h[:, None] & (times[None, :] < Length),
    )


@torch.inference_mode()
def compare_mma(query, keys, values, scale):
    from torch.nn import functional as F

    from palu_vllm.decode_intermediates import score_bridge
    from palu_vllm.decode_intermediates import tensor_error

    length, kv_heads, dim = keys.shape
    heads = query.shape[1]
    head_map = torch.arange(heads, device=query.device) // (heads // kv_heads)
    q = query.transpose(0, 1).unsqueeze(0).contiguous()
    k = keys[:, head_map].transpose(0, 1).unsqueeze(0).contiguous()
    expected = F.scaled_dot_product_attention(q, k, values, scale=scale)
    exact_scores = torch.matmul(q.double(), k.double().transpose(-1, -2)).squeeze(0).squeeze(1)
    report = {}
    for mode, name in enumerate(("half_mma16", "tf32_mma8", "zero_padded8")):
        scores = torch.empty(heads, length, device=query.device, dtype=torch.float32)
        compiled = _scores[(kv_heads, triton.cdiv(length, 128))](
            query,
            keys,
            scores,
            length,
            heads,
            kv_heads,
            dim,
            mode,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        bridged, recovered = score_bridge(scores, values, scale)
        report[name] = {
            "bridge_vs_selected_sdpa": tensor_error(bridged, expected),
            "scores_vs_float64": tensor_error(scores, exact_scores),
            "encoding_error": tensor_error(recovered, scores),
            "mma_k8_instructions": compiled.asm["ptx"].count(".m16n8k8."),
            "mma_k16_instructions": compiled.asm["ptx"].count(".m16n8k16."),
        }
    if query.dtype == torch.float16 and heads // kv_heads <= 16:
        scores = torch.full((heads, length), float("nan"), device=query.device)
        compiled = _scores_native8[(kv_heads, triton.cdiv(length, 32))](
            query, keys, scores, length, heads, kv_heads, dim, num_warps=4
        )
        if not torch.isfinite(scores).all():
            raise RuntimeError("Native mma8 did not populate finite scores")
        bridged, recovered = score_bridge(scores, values, scale)
        report["native_half_mma8"] = {
            "bridge_vs_selected_sdpa": tensor_error(bridged, expected),
            "scores_vs_float64": tensor_error(scores, exact_scores),
            "encoding_error": tensor_error(recovered, scores),
            "mma_k8_instructions": compiled.asm["ptx"].count(".m16n8k8."),
            "mma_k16_instructions": compiled.asm["ptx"].count(".m16n8k16."),
        }
    return report
