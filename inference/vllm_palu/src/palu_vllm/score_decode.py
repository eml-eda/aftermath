"""Experimental PALU-style score staging for single-token Qwen3 decode.

Reconstruction, K-RMSNorm and RoPE stay on chip. Only FP32 scores are
materialized. The default uses a separate online-softmax/PV kernel. The
experimental library control instead uses vector QK, torch.softmax and grouped
torch.matmul after gathering only compressed values from the paged cache.
This implements the fusion boundary described by PALU, not a copy of its code.
The optional global-softmax helper is a diagnostic control, not the engine path.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from palu_vllm.mma import dot_zero8
from palu_vllm.mma import mean_square_cuda
from palu_vllm.mma import update_cutlass_denominator


@triton.jit
def _scores(
    Q, Cache, Table, Starts, Lengths, Up, Norm, Bias, Freq, Panels, Scores,
    HQ: tl.constexpr, HK: tl.constexpr, GK: tl.constexpr, RK: tl.constexpr,
    D: tl.constexpr, BS: tl.constexpr, CB: tl.constexpr, CN: tl.constexpr,
    TB: tl.constexpr, CAP: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    HAS_NORM: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_PANELS: tl.constexpr,
    VECTOR_QK: tl.constexpr = False,
    VECTOR_TILE: tl.constexpr = 64,
):
    head, req, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    ROWS: tl.constexpr = 1 if VECTOR_QK else 32
    TOKENS: tl.constexpr = VECTOR_TILE if VECTOR_QK else 128
    query_offset = head % (HQ // HK) if VECTOR_QK else 0
    head = head // (HQ // HK) if VECTOR_QK else head
    token, end = tl.load(Starts + req), tl.load(Starts + req + 1)
    length = tl.load(Lengths + req)
    ts, ds, rs = tile * TOKENS + tl.arange(0, TOKENS), tl.arange(0, D), tl.arange(0, 32)
    hs = head * (HQ // HK) + query_offset + tl.arange(0, ROWS)
    active = (tl.arange(0, ROWS) < HQ // HK) & (token < end)
    score = tl.full((ROWS, TOKENS), -float("inf"), tl.float32)
    if tile * TOKENS < length and token < end:
        pages = tl.load(Table + req * TB + ts // BS, ts < length, 0).to(tl.int64)
        addresses = pages[:, None] * CB + (ts % BS)[:, None] * CN
        group, within = head // (HK // GK), head % (HK // GK)
        key = tl.zeros((TOKENS, D), tl.float32)
        residue: tl.constexpr = RK % 32 or 32
        partial = tl.load(Panels + length).to(tl.int32) if HAS_PANELS else 0
        for block in range(tl.cdiv(RK, 32)):
            ranks = tl.where(block <= partial, block * 32, block * 32 - (32 - residue)) + rs
            valid = (ranks < RK) & ((block != partial) | (rs < residue))
            z = tl.load(Cache + addresses + group * RK + ranks[None, :],
                        (ts[:, None] < length) & valid[None, :], 0)
            up = tl.load(Up + (group * (HK // GK) * D + within * D + ds[None, :]) * RK
                         + ranks[:, None], valid[:, None], 0)
            key = tl.dot(z, up, key)
        key = key.to(Q.dtype.element_ty).to(tl.float32)
        if HAS_BIAS:
            key = (key + tl.load(Bias + head * D + ds)[None, :]).to(Q.dtype.element_ty).to(tl.float32)
        if HAS_NORM:
            mean = mean_square_cuda(key, TOKENS, D)
            key = (key * tl.rsqrt(mean + EPS)[:, None]).to(Q.dtype.element_ty).to(tl.float32)
            key = (key * tl.load(Norm + ds)[None, :]).to(Q.dtype.element_ty).to(tl.float32)
        angle = ts[:, None].to(tl.float32) * tl.load(Freq + ds % (D // 2))[None, :]
        cos = (libdevice.cos(angle) * SCALE).to(Q.dtype.element_ty).to(tl.float32)
        sin = (libdevice.sin(angle) * SCALE).to(Q.dtype.element_ty).to(tl.float32)
        partner = tl.gather(key, tl.broadcast_to((ds[None, :] + D // 2) % D, (TOKENS, D)), 1)
        direct = (key * cos).to(Q.dtype.element_ty).to(tl.float32)
        rotated = (partner * tl.where(ds[None, :] < D // 2, -sin, sin)).to(Q.dtype.element_ty).to(tl.float32)
        key = (direct + rotated).to(Q.dtype.element_ty)
        query = tl.load(Q + (token * HQ + hs[:, None]) * D + ds[None, :], active[:, None], 0)
        if VECTOR_QK:
            # PALU's single-query GEMV: no padded query-row tensor-core MMA.
            vector = tl.load(Q + (token * HQ + head * (HQ // HK) + query_offset) * D + ds)
            products = key.to(tl.float32) * vector[None, :].to(tl.float32)
            score = tl.sum(products, 1)[None, :]
        else:
            score = dot_zero8(query, tl.trans(key), tl.zeros((32, 128), tl.float32), 32, 128, D)
        score = score * (D ** -0.5)
        score = tl.where(ts[None, :] < length, score, -float("inf"))
    # Empty padded requests get a finite dummy distribution; PV writes no output.
    score = tl.where(token < end, score, 0.0)
    tl.store(Scores + (req * HQ + hs[:, None]) * CAP + ts[None, :], score,
             (tl.arange(0, ROWS)[:, None] < HQ // HK) & (ts[None, :] < CAP))


@triton.jit
def _values(
    Prob, Cache, Table, Starts, Lengths, Output,
    HQ: tl.constexpr, HK: tl.constexpr, GV: tl.constexpr, RV: tl.constexpr,
    K_WIDTH: tl.constexpr, BS: tl.constexpr, CB: tl.constexpr, CN: tl.constexpr,
    TB: tl.constexpr, CAP: tl.constexpr,
):
    head, req, panel = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    token, end = tl.load(Starts + req), tl.load(Starts + req + 1)
    if token < end:
        length = tl.load(Lengths + req)
        hs = head * (HQ // HK) + tl.arange(0, 16)
        vs = panel * 64 + tl.arange(0, 64)
        acc = tl.zeros((16, 64), tl.float32)
        group = head // (HK // GV)
        for offset in range(tl.cdiv(length, 32)):
            ts = offset * 32 + tl.arange(0, 32)
            pages = tl.load(Table + req * TB + ts // BS, ts < length, 0).to(tl.int64)
            p = tl.load(Prob + (req * HQ + hs[:, None]) * CAP + ts[None, :],
                        (tl.arange(0, 16)[:, None] < HQ // HK) & (ts[None, :] < length), 0)
            v = tl.load(Cache + pages[:, None] * CB + (ts % BS)[:, None] * CN
                        + K_WIDTH + group * RV + vs[None, :],
                        (ts[:, None] < length) & (vs[None, :] < RV), 0)
            acc = tl.dot(p, v, acc)
        tl.store(Output + (token * HQ + hs[:, None]) * RV + vs[None, :], acc,
                 (tl.arange(0, 16)[:, None] < HQ // HK) & (vs[None, :] < RV))


@triton.jit
def _values_compatible(
    Scores, Cache, Table, Starts, Lengths, Output,
    HQ: tl.constexpr, HK: tl.constexpr, GV: tl.constexpr, RV: tl.constexpr,
    K_WIDTH: tl.constexpr, BS: tl.constexpr, CB: tl.constexpr, CN: tl.constexpr,
    TB: tl.constexpr, CAP: tl.constexpr, RD: tl.constexpr,
):
    """Keep the passing decoder's 128-token softmax/PV reduction order."""
    head, req, panel = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    token, end = tl.load(Starts + req), tl.load(Starts + req + 1)
    if token < end:
        length = tl.load(Lengths + req)
        hs = head * (HQ // HK) + tl.arange(0, 32)
        active = tl.arange(0, 32) < HQ // HK
        vs = panel * RD + tl.arange(0, RD)
        maximum = tl.full((32,), -float("inf"), tl.float32)
        denominator = tl.zeros((32,), tl.float32)
        acc = tl.zeros((32, RD), tl.float32)
        group = head // (HK // GV)
        for offset in range(0, length, 128):
            ts = offset + tl.arange(0, 128)
            score = tl.load(Scores + (req * HQ + hs[:, None]) * CAP + ts[None, :],
                            active[:, None] & (ts[None, :] < length), -float("inf"))
            score = score * 1.4426950408889634
            new_max = tl.maximum(maximum, tl.max(score, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(maximum - safe_max)
            prob = tl.exp2(score - safe_max[:, None])
            denominator = update_cutlass_denominator(prob, denominator, alpha, 32)
            pages = tl.load(Table + req * TB + ts // BS, ts < length, 0).to(tl.int64)
            value = tl.load(Cache + pages[:, None] * CB + (ts % BS)[:, None] * CN
                            + K_WIDTH + group * RV + vs[None, :],
                            (ts[:, None] < length) & (vs[None, :] < RV), 0)
            high = prob.to(value.dtype)
            if RV > 128:
                tile = dot_zero8(high, value, tl.zeros((32, RD), tl.float32), 32, RD, 128)
                if offset + 128 >= length:
                    inverse = tl.div_rn(1.0, tl.maximum(denominator, 1e-20))
                    source = acc * (inverse * alpha)[:, None]
                    acc = tl.fma(inverse[:, None], tile, source)
                else:
                    acc = tl.fma(acc, alpha[:, None], tile)
            else:
                acc = dot_zero8(high, value, acc * alpha[:, None], 32, RD, 128)
            maximum = new_max
        if RV <= 128:
            acc = acc / tl.maximum(denominator[:, None], 1e-20)
        tl.store(Output + (token * HQ + hs[:, None]) * RV + vs[None, :], acc,
                 active[:, None] & (vs[None, :] < RV))


def paged_score_decode(owner, query, cache, metadata, output, *, diagnostics=None,
                       softmax_mode="compatible", score_tile=64):
    """One query per request, FP16 D=128; padded output rows are zeroed.

    Workspace is O(requests * query_heads * serving_capacity), not dense keys.
    Callers must guarantee valid page IDs/lengths and at most one query/request.
    """
    if query.dtype != torch.float16 or not query.is_cuda or owner.dim != 128:
        raise ValueError("Experimental score decode requires CUDA FP16 and head_dim=128")
    if softmax_mode not in {"compatible", "global", "library"}:
        raise ValueError("Unknown score softmax mode")
    if score_tile not in {64, 128}:
        raise ValueError("Score tile must be 64 or 128")
    if metadata.max_query_len != 1 or not 1 <= owner.heads // owner.kv_heads <= 16:
        raise ValueError("Score decode requires single-token queries and GQA ratio <=16")
    if (owner.heads % owner.kv_heads or owner.kv_heads % owner.groups_k
            or owner.kv_heads % owner.groups_v):
        raise ValueError("Invalid head grouping")
    if cache.ndim != 4 or cache.shape[1] != 1 or cache.stride(-1) != 1:
        raise ValueError("Expected channel-contiguous packed paged cache")
    if cache.shape[-1] != owner.groups_k * owner.rank_k + owner.groups_v * owner.rank_v:
        raise ValueError("Packed cache width does not match factor geometry")
    if cache.dtype != query.dtype or cache.device != query.device:
        raise ValueError("Cache and queries must share dtype/device")
    if (output.shape != (query.shape[0], owner.heads, owner.rank_v) or not output.is_contiguous()
            or output.dtype != query.dtype or output.device != query.device):
        raise ValueError("Invalid output shape/stride")
    if (owner.k_proj.up.shape != (owner.groups_k, owner.kv_heads // owner.groups_k * owner.dim,
                                  owner.rank_k)
            or owner.k_proj.up.dtype != query.dtype or owner.k_proj.up.device != query.device):
        raise ValueError("Invalid key reconstruction factors")
    table = metadata.block_table.contiguous()
    capacity = table.shape[1] * cache.shape[2]
    panels = getattr(owner, "reconstruction_panels", None)
    if panels is not None and (panels.numel() <= capacity or panels.dtype != torch.uint8
                               or panels.device != query.device or not panels.is_contiguous()):
        raise ValueError("Invalid reconstruction traversal lookup")
    scores = torch.empty((metadata.seq_lens.numel(), owner.heads, capacity),
                         dtype=torch.float32, device=query.device)
    up = owner.k_proj.up.contiguous()
    norm, bias = owner.k_norm, owner.k_proj.bias
    kernel = _scores[(owner.heads if softmax_mode == "library" else owner.kv_heads,
                      scores.shape[0], triton.cdiv(capacity, score_tile if softmax_mode == "library" else 128))](
        query.contiguous(), cache, table, metadata.query_start_loc, metadata.seq_lens,
        up, norm.weight if norm is not None else up, bias if bias is not None else up,
        owner.inv_freq, panels if panels is not None else up, scores,
        owner.heads, owner.kv_heads, owner.groups_k, owner.rank_k, owner.dim,
        cache.shape[2], cache.stride(0), cache.stride(2), table.stride(0), capacity,
        owner.eps, owner.rope_scaling, norm is not None, bias is not None, panels is not None,
        VECTOR_QK=softmax_mode == "library",
        VECTOR_TILE=score_tile,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    output.zero_()
    if softmax_mode == "library":
        # Only gather compressed V, never reconstructed K/V. This explicit
        # paged-to-contiguous adapter is charged to latency and workspace.
        positions = torch.arange(capacity, device=query.device)
        valid = positions[None, :] < metadata.seq_lens[:, None]
        pages = table[:, positions // cache.shape[2]].long().masked_fill(~valid, 0)
        values = cache[pages, 0, positions % cache.shape[2],
                       owner.groups_k * owner.rank_k:]
        values = values.masked_fill(~valid[:, :, None], 0)
        values = values.view(scores.shape[0], capacity, owner.groups_v, owner.rank_v)
        values = values.permute(0, 2, 1, 3)
        probabilities = torch.softmax(scores, dim=-1).to(query.dtype)
        grouped = probabilities.view(scores.shape[0], owner.groups_v,
                                     owner.heads // owner.groups_v, capacity)
        result = torch.matmul(grouped, values).reshape(-1, owner.heads, owner.rank_v)
        active = metadata.query_start_loc[1:] > metadata.query_start_loc[:-1]
        # Avoid boolean indexing: CUDA nonzero synchronizes the host once/layer.
        # Live requests have distinct token rows; padded requests add exact zero.
        if output.shape[0]:
            indices = metadata.query_start_loc[:-1].clamp(max=output.shape[0] - 1).long()
            output.index_add_(0, indices, result * active[:, None, None])
        if diagnostics is not None:
            diagnostics.update(scores=scores, registers=kernel.n_regs, spills=kernel.n_spills,
                               score_bytes=scores.numel() * scores.element_size(),
                               probability_bytes=probabilities.numel() * probabilities.element_size(),
                               gathered_value_bytes=values.numel() * values.element_size())
        return output
    probabilities = torch.softmax(scores, dim=-1).to(query.dtype) if softmax_mode == "global" else None
    tile = 64 if probabilities is not None else min(128, triton.next_power_of_2(owner.rank_v))
    value_fn = _values if probabilities is not None else _values_compatible
    value_kernel = value_fn[(owner.kv_heads, scores.shape[0], triton.cdiv(owner.rank_v, tile))](
        probabilities if probabilities is not None else scores,
        cache, table, metadata.query_start_loc, metadata.seq_lens, output,
        owner.heads, owner.kv_heads, owner.groups_v, owner.rank_v,
        owner.groups_k * owner.rank_k, cache.shape[2], cache.stride(0), cache.stride(2),
        table.stride(0), capacity, *((tile,) if probabilities is None else ()),
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    if diagnostics is not None:
        diagnostics.update(scores=scores, registers=kernel.n_regs, spills=kernel.n_spills,
                           value_registers=value_kernel.n_regs, value_spills=value_kernel.n_spills,
                           score_bytes=scores.numel() * scores.element_size(),
                           probability_bytes=0 if probabilities is None else
                           probabilities.numel() * probabilities.element_size())
    return output
