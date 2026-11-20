"""Triton paged latent attention with on-chip K reconstruction and online softmax.

No full-history key or score tensors are materialized. Prefill and decode use
the same tiled algebra; decode splits long contexts across SMs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from palu_vllm.mma import dot_zero8
from palu_vllm.mma import mean_square_cuda
from palu_vllm.mma import update_cutlass_denominator


@triton.jit
def _decode_gqa(
    Q,
    Cache,
    Table,
    Starts,
    Lengths,
    Up,
    Bias,
    Norm,
    Freq,
    DenseK,
    ReconstructionPanels,
    Partial,
    LSE,
    DebugKeys,
    DebugRawKeys,
    DebugNormalizedKeys,
    DebugOnchipKeys,
    DebugScores,
    DebugRawScores,
    DebugProbabilities,
    DebugState,
    T: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    GK: tl.constexpr,
    GV: tl.constexpr,
    RK: tl.constexpr,
    RV: tl.constexpr,
    BS: tl.constexpr,
    CB: tl.constexpr,
    CN: tl.constexpr,
    CC: tl.constexpr,
    TB: tl.constexpr,
    EPS: tl.constexpr,
    ROPE_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_DENSE_K: tl.constexpr,
    SPLITS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    RD: tl.constexpr,
    EFFICIENT: tl.constexpr,
    SEPARATE_EPILOGUE: tl.constexpr,
    SCORE_FMA: tl.constexpr,
    MMA8: tl.constexpr,
    ZERO8: tl.constexpr,
    REDUCTION_COMPAT: tl.constexpr,
    RECONSTRUCTION_TILE: tl.constexpr,
    PANEL_TABLE_LENGTH: tl.constexpr,
    CAPTURE: tl.constexpr,
    DEBUG_LENGTH: tl.constexpr,
    DEBUG_TILES: tl.constexpr,
):
    """One K reconstruction shared by all GQA queries; FP32 score/PV arithmetic."""
    kh = tl.program_id(0)
    panel = tl.program_id(2)
    reqsplit = tl.program_id(1)
    req, split = reqsplit // SPLITS, reqsplit % SPLITS
    token = tl.load(Starts + req)
    end = tl.load(Starts + req + 1)
    length = tl.load(Lengths + req)
    hs = kh * (HQ // HKV) + tl.arange(0, M)
    active = (tl.arange(0, M) < HQ // HKV) & (token < end)
    ds, rs, vs = tl.arange(0, D), tl.arange(0, 32), panel * RD + tl.arange(0, RD)
    kg, hg = kh // (HKV // GK), kh % (HKV // GK)
    vg = kh // (HKV // GV)
    q = tl.load(Q + (token * HQ + hs[:, None]) * D + ds[None, :], active[:, None], 0)
    # Match math SDPA's symmetric scaling, and keep probabilities in FP32.
    if not EFFICIENT:
        q = q.to(tl.float32) * (D**-0.25)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denominator = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, RD), tl.float32)
    chunk = tl.cdiv(length, SPLITS * N) * N
    for offset in range(split * chunk, tl.minimum((split + 1) * chunk, length), N):
        times = offset + tl.arange(0, N)
        valid = times < length
        pages = tl.load(Table + req * TB + times // BS, valid, 0).to(tl.int64)
        address = pages[:, None] * CB + (times % BS)[:, None] * CN
        key = tl.zeros((N, D), tl.float32)
        for base in range(tl.cdiv(RK, 32)):
            if REDUCTION_COMPAT:
                # Reference GEMMs process the partial reduction tile first.
                # Emulate its 32/64/128-wide traversal using 32-wide panels;
                # only the position of the partial panel changes. This is an
                # explicit control, not a heuristic based on context length.
                residue: tl.constexpr = RK % 32 or 32
                if PANEL_TABLE_LENGTH:
                    partial_panel = tl.load(
                        ReconstructionPanels + length, length < PANEL_TABLE_LENGTH, 0
                    ).to(tl.int32)
                else:
                    partial_panel = (RK % RECONSTRUCTION_TILE) // 32
                ranks = tl.where(
                    base <= partial_panel, base * 32, base * 32 - (32 - residue)
                ) + rs
                valid_rank = (ranks < RK) & ((base != partial_panel) | (rs < residue))
            else:
                ranks = base * 32 + rs
                valid_rank = ranks < RK
            z = tl.load(
                Cache + address + (kg * RK + ranks[None, :]) * CC,
                valid[:, None] & valid_rank[None, :],
                0,
            )
            up = tl.load(
                Up + (kg * (HKV // GK) * D + hg * D + ds[None, :]) * RK + ranks[:, None],
                valid_rank[:, None],
                0,
            )
            key = tl.dot(z, up, key)
        key = key.to(Q.dtype.element_ty).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(Bias + kg * (HKV // GK) * D + hg * D + ds)
            key = (key + bias[None, :]).to(Q.dtype.element_ty).to(tl.float32)
        if CAPTURE and panel == 0:
            tl.store(
                DebugRawKeys + (times[:, None] * HKV + kh) * D + ds[None, :], key, valid[:, None]
            )
        if HAS_NORM:
            if REDUCTION_COMPAT and D == 128:
                mean_square = mean_square_cuda(key, N, D)
            else:
                mean_square = tl.sum(key * key, 1) / D
            key = (key * tl.rsqrt(mean_square + EPS)[:, None]).to(Q.dtype.element_ty).to(tl.float32)
            weight = tl.load(Norm + ds)
            key = (key * weight[None, :]).to(Q.dtype.element_ty).to(tl.float32)
        if CAPTURE and panel == 0:
            tl.store(
                DebugNormalizedKeys + (times[:, None] * HKV + kh) * D + ds[None, :],
                key,
                valid[:, None],
            )
        frequency = tl.load(Freq + ds % (D // 2))
        angle = times[:, None].to(tl.float32) * frequency[None, :]
        cos = (libdevice.cos(angle) * ROPE_SCALE).to(Q.dtype.element_ty).to(tl.float32)
        sin = (libdevice.sin(angle) * ROPE_SCALE).to(Q.dtype.element_ty).to(tl.float32)
        partner = tl.gather(key, tl.broadcast_to((ds[None, :] + D // 2) % D, (N, D)), 1)
        direct = (key * cos).to(Q.dtype.element_ty).to(tl.float32)
        rotated = (
            (partner * tl.where(ds[None, :] < D // 2, -sin, sin))
            .to(Q.dtype.element_ty)
            .to(tl.float32)
        )
        kr = (direct + rotated).to(Q.dtype.element_ty).to(tl.float32)
        if CAPTURE and panel == 0:
            tl.store(
                DebugOnchipKeys + (times[:, None] * HKV + kh) * D + ds[None, :], kr, valid[:, None]
            )
        if HAS_DENSE_K:
            kr = tl.load(
                DenseK + (times[:, None] * HKV + kh) * D + ds[None, :], valid[:, None], 0
            ).to(tl.float32)
        if CAPTURE and panel == 0:
            tl.store(
                DebugKeys + (times[:, None] * HKV + kh) * D + ds[None, :],
                kr,
                valid[:, None],
            )
        if EFFICIENT:
            if ZERO8:
                raw_scores = dot_zero8(
                    q, tl.trans(kr.to(Q.dtype.element_ty)), tl.full((M, N), 0, tl.float32), M, N, D
                )
            elif MMA8:
                # Half operands are exactly representable in TF32. Request k8
                # accumulation without the usual FP16 MMA k16 grouping.
                raw_scores = tl.dot(q.to(tl.float32), tl.trans(kr), input_precision="tf32")
            else:
                raw_scores = tl.dot(q, tl.trans(kr.to(Q.dtype.element_ty)))
            if REDUCTION_COMPAT:
                # The selected CUTLASS specialization has kSupportsBias=true:
                # p.scale is applied before iterative_softmax's log2e multiply,
                # even when the bias pointer is null. Preserve that FP32 round.
                natural_scores = tl.inline_asm_elementwise(
                    "mul.rn.f32 $0, $1, $2;",
                    constraints="=f,f,f",
                    args=[raw_scores, tl.full((), D**-0.5, tl.float32)],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                scores = natural_scores * 1.4426950408889634
            else:
                scores = raw_scores * ((D**-0.5) * 1.4426950408889634)
        else:
            kr = kr * (D**-0.25)
            scores = tl.dot(q, tl.trans(kr), input_precision="tf32x3")
        scores = tl.where(active[:, None] & valid[None, :], scores, -float("inf"))
        if CAPTURE and panel == 0:
            if EFFICIENT:
                debug_natural_scores = raw_scores * (D**-0.5)
            else:
                debug_natural_scores = scores
            unscaled_scores = raw_scores if EFFICIENT else scores * (D**0.5)
            tl.store(
                DebugScores + hs[:, None] * DEBUG_LENGTH + times[None, :],
                debug_natural_scores,
                active[:, None] & valid[None, :],
            )
            tl.store(
                DebugRawScores + hs[:, None] * DEBUG_LENGTH + times[None, :],
                unscaled_scores,
                active[:, None] & valid[None, :],
            )
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        if EFFICIENT:
            alpha = tl.exp2(maximum - safe_max)
            if SCORE_FMA:
                centered_scores = tl.fma(
                    raw_scores, (D**-0.5) * 1.4426950408889634, -safe_max[:, None]
                )
                centered_scores = tl.where(
                    active[:, None] & valid[None, :], centered_scores, -float("inf")
                )
                probs = tl.exp2(centered_scores)
            else:
                probs = tl.exp2(scores - safe_max[:, None])
        else:
            alpha = tl.exp(maximum - safe_max)
            probs = tl.exp(scores - safe_max[:, None])
        value = tl.load(
            Cache + address + (GK * RK + vg * RV + vs[None, :]) * CC,
            valid[:, None] & (vs[None, :] < RV),
            0,
        )
        # Recover the probability residual with a second tensor-core product.
        # Unlike a single FP16/BF16 cast, this retains most FP32 probability bits.
        high = probs.to(value.dtype)
        if REDUCTION_COMPAT:
            denominator = update_cutlass_denominator(probs, denominator, alpha, M)
        else:
            denominator = denominator * alpha + tl.sum(probs, 1)
        if CAPTURE and panel == 0:
            tl.store(
                DebugProbabilities + hs[:, None] * DEBUG_LENGTH + times[None, :],
                probs,
                active[:, None] & valid[None, :],
            )
            state_offset = ((split * HQ + hs) * DEBUG_TILES + offset // N) * 2
            natural_max = new_max * 0.6931471805599453 if EFFICIENT else new_max
            tl.store(DebugState + state_offset, natural_max, active)
            tl.store(DebugState + state_offset + 1, denominator, active)
        if SEPARATE_EPILOGUE:
            # Wide-value CUTLASS SDPA clears each tile's MMA accumulator,
            # then combines it with the rescaled running output in epilogue.
            # Passing the old output into MMA is algebraically, not bitwise,
            # equivalent. Keep this arithmetic control opt-in.
            if ZERO8:
                tile_acc = dot_zero8(high, value, tl.full((M, RD), 0, tl.float32), M, RD, N)
            elif MMA8:
                tile_acc = tl.dot(high.to(tl.float32), value.to(tl.float32), input_precision="tf32")
            else:
                tile_acc = tl.dot(high, value)
            last = offset + N >= tl.minimum((split + 1) * chunk, length)
            if last:
                if REDUCTION_COMPAT:
                    # CUDA's source epilogue uses correctly rounded FP32 1/sum.
                    # Triton's ordinary division is approximate and can flip the
                    # final FP16 rounding even when QK/softmax are identical.
                    inverse = tl.div_rn(1.0, tl.maximum(denominator, 1e-20))
                else:
                    inverse = 1.0 / tl.maximum(denominator, 1e-20)
                # CUTLASS normalizes both terms before the final addition:
                # alpha * tile + (alpha * output_rescale) * previous_output.
                source = acc * (inverse * alpha)[:, None]
                acc = tl.fma(inverse[:, None], tile_acc, source)
            else:
                if REDUCTION_COMPAT:
                    # The non-final CUDA epilogue has a constant multiplier
                    # of one on tile_acc. NVCC can contract its remaining
                    # multiply/add into FMA, unlike the final normalization.
                    acc = tl.fma(acc, alpha[:, None], tile_acc)
                else:
                    acc = acc * alpha[:, None] + tile_acc
        else:
            if ZERO8:
                acc = dot_zero8(high, value, acc * alpha[:, None], M, RD, N)
            elif MMA8:
                acc = tl.dot(
                    high.to(tl.float32),
                    value.to(tl.float32),
                    acc * alpha[:, None],
                    input_precision="tf32",
                )
            else:
                acc = tl.dot(high, value, acc * alpha[:, None])
        if not EFFICIENT:
            low = (probs - high.to(tl.float32)).to(value.dtype)
            acc = tl.dot(low, value, acc)
        maximum = new_max
    if SEPARATE_EPILOGUE:
        result = acc
    else:
        result = acc / tl.maximum(denominator[:, None], 1e-20)
    tl.store(
        Partial + ((split * T + token) * HQ + hs[:, None]) * RV + vs[None, :],
        result,
        active[:, None] & (vs[None, :] < RV),
    )
    if EFFICIENT:
        maximum = maximum * 0.6931471805599453
    lse = tl.where(denominator > 0, maximum + tl.log(denominator), -float("inf"))
    if panel == 0:
        tl.store(LSE + (split * T + token) * HQ + hs, lse, active)


def paged_decode_gqa(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    up: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    kv_heads: int,
    groups_v: int,
    rank_v: int,
    norm_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    rope_scaling: float = 1.0,
    output: torch.Tensor | None = None,
    splits: int = 16,
    dense_keys: torch.Tensor | None = None,
    arithmetic: str = "compensated",
    capture: dict[str, torch.Tensor] | None = None,
    reconstruction_tile: int = 32,
    reconstruction_panels: torch.Tensor | None = None,
    kernel_stats: dict | None = None,
) -> torch.Tensor:
    """Decode-only kernel; caller guarantees at most one query per request."""
    if query.device.type != "cuda" or query.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("GQA decode requires CUDA FP16/BF16")
    if reconstruction_tile not in {32, 64, 128}:
        raise ValueError("Reconstruction tile must be 32, 64 or 128")
    if reconstruction_tile != 32 and arithmetic != "efficient_cutlass_compatible":
        raise ValueError("Reconstruction traversal controls require compatible arithmetic")
    if reconstruction_panels is not None and (
        arithmetic != "efficient_cutlass_compatible"
        or reconstruction_panels.dtype != torch.uint8
        or reconstruction_panels.device != query.device
        or reconstruction_panels.ndim != 1
        or not reconstruction_panels.is_contiguous()
        or reconstruction_panels.numel() <= block_table.shape[1] * cache.shape[2]
    ):
        raise ValueError("Reconstruction lookup must cover the block table's context capacity")
    if arithmetic not in {
        "compensated",
        "efficient_control",
        "efficient_epilogue",
        "efficient_fma",
        "efficient_cutlass",
        "efficient_cutlass_mma8",
        "efficient_cutlass_zero8",
        "efficient_cutlass_compatible",
    }:
        raise ValueError("Unknown decode arithmetic")
    tokens, heads, dim = query.shape
    if arithmetic.startswith("efficient_cutlass") and dim not in {64, 128}:
        raise ValueError("CUTLASS arithmetic controls currently support head dimensions 64/128")
    if (
        kv_heads < 1
        or heads < 1
        or dim not in {64, 128, 256}
        or heads % kv_heads
        or splits not in {1, 2, 4, 8, 16}
    ):
        raise ValueError("Unsupported decode geometry")
    groups_k, _, rank_k = up.shape
    if (
        groups_k < 1
        or groups_v < 1
        or kv_heads % groups_k
        or kv_heads % groups_v
        or rank_k < 1
        or rank_v < 1
        or up.shape[1] != kv_heads // groups_k * dim
        or inv_freq.numel() * 2 != dim
    ):
        raise ValueError("Invalid PALU head groups, ranks or RoPE dimension")
    if (
        cache.ndim != 4
        or cache.shape[1] != 1
        or cache.shape[-1] != groups_k * rank_k + groups_v * rank_v
        or cache.dtype != query.dtype
        or up.dtype != query.dtype
    ):
        raise ValueError("Invalid packed cache geometry or factor dtype")
    if dense_keys is not None and (
        seq_lens.numel() != 1
        or dense_keys.ndim != 3
        or dense_keys.shape[1:] != (kv_heads, dim)
        or not dense_keys.is_contiguous()
        or dense_keys.dtype != query.dtype
        or dense_keys.device != query.device
    ):
        raise ValueError("Dense keys must be contiguous [length, kv_heads, dim] for one request")
    output = query.new_empty((tokens, heads, rank_v)) if output is None else output
    if output.shape != (tokens, heads, rank_v) or not output.is_contiguous():
        raise ValueError("Decode output must be contiguous [tokens, query_heads, value_rank]")
    partial = torch.zeros((splits, tokens, heads, rank_v), device=query.device, dtype=torch.float32)
    lse = torch.full(
        (splits, tokens, heads), -float("inf"), device=query.device, dtype=torch.float32
    )
    cutlass_control = arithmetic.startswith("efficient_cutlass")
    block_tokens = 128 if cutlass_control else (64 if arithmetic.startswith("efficient") else 32)
    debug_length = 0
    debug_tiles = 0
    if capture is not None:
        if tokens != 1 or seq_lens.numel() != 1:
            raise ValueError("Intermediate capture requires one real query and one request")
        if capture:
            raise ValueError("Intermediate capture dictionary must be empty")
        debug_length = int(seq_lens[0])
        debug_tiles = triton.cdiv(debug_length, block_tokens)
        for name, shape in (
            ("keys", (debug_length, kv_heads, dim)),
            ("raw_keys", (debug_length, kv_heads, dim)),
            ("normalized_keys", (debug_length, kv_heads, dim)),
            ("onchip_keys", (debug_length, kv_heads, dim)),
            ("scores", (heads, debug_length)),
            ("raw_scores", (heads, debug_length)),
            ("probabilities", (heads, debug_length)),
            ("state", (splits, heads, debug_tiles, 2)),
        ):
            capture[name] = torch.full(
                shape, float("nan"), device=query.device, dtype=torch.float32
            )
        capture["split_lse"] = lse
        capture["split_output"] = partial
    value_tile = (
        min(64 if arithmetic.endswith("mma8") else 128, triton.next_power_of_2(rank_v))
        if cutlass_control
        else triton.next_power_of_2(rank_v)
    )
    compiled = _decode_gqa[(kv_heads, seq_lens.numel() * splits, triton.cdiv(rank_v, value_tile))](
        query.contiguous(),
        cache,
        block_table,
        query_starts,
        seq_lens,
        up.contiguous(),
        bias if bias is not None else up,
        norm_weight if norm_weight is not None else up,
        inv_freq,
        dense_keys if dense_keys is not None else up,
        reconstruction_panels if reconstruction_panels is not None else up,
        partial,
        lse,
        capture["keys"] if capture is not None else up,
        capture["raw_keys"] if capture is not None else up,
        capture["normalized_keys"] if capture is not None else up,
        capture["onchip_keys"] if capture is not None else up,
        capture["scores"] if capture is not None else up,
        capture["raw_scores"] if capture is not None else up,
        capture["probabilities"] if capture is not None else up,
        capture["state"] if capture is not None else up,
        tokens,
        heads,
        kv_heads,
        dim,
        groups_k,
        groups_v,
        rank_k,
        rank_v,
        cache.shape[2],
        cache.stride(0),
        cache.stride(2),
        cache.stride(3),
        block_table.stride(0),
        eps,
        rope_scaling,
        bias is not None,
        norm_weight is not None,
        dense_keys is not None,
        splits,
        max(
            32 if cutlass_control else 16,
            triton.next_power_of_2(heads // kv_heads),
        ),
        block_tokens,
        value_tile,
        arithmetic.startswith("efficient"),
        arithmetic in {"efficient_epilogue", "efficient_fma"} or (cutlass_control and rank_v > 128),
        arithmetic == "efficient_fma",
        arithmetic == "efficient_cutlass_mma8",
        arithmetic in {"efficient_cutlass_zero8", "efficient_cutlass_compatible"},
        arithmetic == "efficient_cutlass_compatible",
        reconstruction_tile,
        reconstruction_panels.numel() if reconstruction_panels is not None else 0,
        capture is not None,
        debug_length,
        debug_tiles,
        num_warps=4,
        num_stages=1 if cutlass_control else 3,
        enable_fp_fusion=False,
    )
    if kernel_stats is not None:
        # Metadata of the actual production specialization, not a debug-capture
        # specialization (which can have different register pressure).
        kernel_stats.update(registers=compiled.n_regs, spills=compiled.n_spills)
    if capture is not None:
        ptx = compiled.asm["ptx"]
        capture["mma_k8_instructions"] = torch.tensor(ptx.count(".m16n8k8."))
        capture["mma_k16_instructions"] = torch.tensor(ptx.count(".m16n8k16."))
        capture["registers"] = torch.tensor(compiled.n_regs)
        capture["spills"] = torch.tensor(compiled.n_spills)
    _reduce[(tokens, heads)](
        partial,
        lse,
        output,
        tokens,
        heads,
        rank_v,
        splits,
        triton.next_power_of_2(rank_v),
        num_warps=4,
    )
    return output


@triton.jit
def _write(
    K,
    V,
    Slots,
    Cache,
    NT: tl.constexpr,
    KW: tl.constexpr,
    VW: tl.constexpr,
    BS: tl.constexpr,
    CB: tl.constexpr,
    CN: tl.constexpr,
    CC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + token, token < NT, -1).to(tl.int64)
    kval = tl.load(K + token * KW + cols, (token < NT) & (cols < KW), 0)
    vval = tl.load(V + token * VW + cols - KW, (token < NT) & (cols >= KW) & (cols < KW + VW), 0)
    target = Cache + (slot // BS) * CB + (slot % BS) * CN + cols * CC
    tl.store(target, tl.where(cols < KW, kval, vval), (slot >= 0) & (cols < KW + VW))


@triton.jit
def _attention(
    Q,
    Cache,
    Table,
    Starts,
    Lengths,
    Up,
    Bias,
    Norm,
    Freq,
    Out,
    Partial,
    LSE,
    T: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    GK: tl.constexpr,
    GV: tl.constexpr,
    RK: tl.constexpr,
    RV: tl.constexpr,
    BS: tl.constexpr,
    CB: tl.constexpr,
    CN: tl.constexpr,
    CC: tl.constexpr,
    TB: tl.constexpr,
    EPS: tl.constexpr,
    ROPE_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    SPLITS: tl.constexpr,
    NR: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    RD: tl.constexpr,
):
    tile, head, reqsplit = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    req = reqsplit // SPLITS
    split = reqsplit % SPLITS
    start = tl.load(Starts + req)
    end = tl.load(Starts + req + 1)
    length = tl.load(Lengths + req)
    rows = start + tile * M + tl.arange(0, M)
    qvalid = rows < end
    qpos = length - (end - start) + rows - start
    ds = tl.arange(0, D)
    rs = tl.arange(0, 32)
    vr = tl.arange(0, RD)
    kvhead = head // (HQ // HKV)
    kgroup = kvhead // (HKV // GK)
    head_in_group = kvhead % (HKV // GK)
    vgroup = kvhead // (HKV // GV)
    q = tl.load(Q + rows[:, None] * HQ * D + head * D + ds[None, :], qvalid[:, None], 0)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denominator = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, RD), tl.float32)
    # Per-request bounds avoid iterating over unrelated longer requests.
    chunk = tl.cdiv(length, SPLITS * N) * N
    for offset in range(split * chunk, tl.minimum((split + 1) * chunk, length), N):
        times = offset + tl.arange(0, N)
        valid = times < length
        page = tl.load(Table + req * TB + times // BS, valid, 0).to(tl.int64)
        address = page[:, None] * CB + (times % BS)[:, None] * CN
        key = tl.zeros((N, D), tl.float32)
        for base in range(tl.cdiv(RK, 32)):
            ranks = base * 32 + rs
            z = tl.load(
                Cache + address + (kgroup * RK + ranks[None, :]) * CC,
                valid[:, None] & (ranks[None, :] < RK),
                0,
            )
            up = tl.load(
                Up
                + (kgroup * (HKV // GK) * D + head_in_group * D + ds[None, :]) * RK
                + ranks[:, None],
                ranks[:, None] < RK,
                0,
            )
            key += tl.dot(z, up, input_precision="ieee")
        # Match stored-dtype reconstruction boundaries, including bias and RMSNorm.
        key = key.to(Q.dtype.element_ty).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(Bias + kgroup * (HKV // GK) * D + head_in_group * D + ds)
            key = (key + bias[None, :]).to(Q.dtype.element_ty).to(tl.float32)
        if HAS_NORM:
            invnorm = tl.rsqrt(tl.sum(key * key, 1) / D + EPS)
            key = (key * invnorm[:, None]).to(Q.dtype.element_ty).to(tl.float32)
            weight = tl.load(Norm + ds)
            key = (key * weight[None, :]).to(Q.dtype.element_ty).to(tl.float32)
        freq = tl.load(Freq + ds % (D // 2))
        angle = times[:, None].to(tl.float32) * freq[None, :]
        cos = (libdevice.cos(angle) * ROPE_SCALE).to(Q.dtype.element_ty).to(tl.float32)
        sin = (libdevice.sin(angle) * ROPE_SCALE).to(Q.dtype.element_ty).to(tl.float32)
        partner = tl.gather(key, tl.broadcast_to((ds[None, :] + D // 2) % D, (N, D)), 1)
        # Keep multiply and add rounding separate, as in the HF oracle.
        direct = (key * cos).to(Q.dtype.element_ty).to(tl.float32)
        rotated = (
            (partner * tl.where(ds[None, :] < D // 2, -sin, sin))
            .to(Q.dtype.element_ty)
            .to(tl.float32)
        )
        key_rope = (direct + rotated).to(Q.dtype.element_ty)
        scores = tl.dot(q, tl.trans(key_rope), input_precision="ieee") * (D**-0.5)
        allowed = qvalid[:, None] & valid[None, :] & (times[None, :] <= qpos[:, None])
        scores = tl.where(allowed, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(maximum - safe_max)
        probs = tl.exp(scores - safe_max[:, None])
        value = tl.load(
            Cache + address + (GK * RK + vgroup * RV + vr[None, :]) * CC,
            valid[:, None] & (vr[None, :] < RV),
            0,
        )
        acc = acc * alpha[:, None] + tl.dot(probs.to(value.dtype), value, input_precision="ieee")
        denominator = denominator * alpha + tl.sum(probs, 1)
        maximum = new_max
    result = acc / tl.maximum(denominator[:, None], 1e-20)
    if SPLITS == 1:
        tl.store(
            Out + rows[:, None] * HQ * RV + head * RV + vr[None, :],
            result,
            qvalid[:, None] & (vr[None, :] < RV),
        )
    else:
        tl.store(
            Partial + ((split * T + rows[:, None]) * HQ + head) * RV + vr[None, :],
            result,
            qvalid[:, None] & (vr[None, :] < RV),
        )
        lse = tl.where(denominator > 0, maximum + tl.log(denominator), -float("inf"))
        tl.store(LSE + (split * T + rows) * HQ + head, lse, qvalid)


@triton.jit
def _reduce(
    Partial,
    LSE,
    Out,
    T: tl.constexpr,
    HQ: tl.constexpr,
    RV: tl.constexpr,
    SPLITS: tl.constexpr,
    RD: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    cols = tl.arange(0, RD)
    lse = tl.load(LSE + (splits * T + token) * HQ + head)
    maximum = tl.max(lse, 0)
    safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp(lse - safe_max)
    values = tl.load(
        Partial + ((splits[:, None] * T + token) * HQ + head) * RV + cols[None, :],
        cols[None, :] < RV,
        0,
    )
    result = tl.sum(weights[:, None] * values, 0) / tl.maximum(tl.sum(weights, 0), 1e-20)
    tl.store(Out + (token * HQ + head) * RV + cols, result, cols < RV)


def write_cache(
    cache: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, slots: torch.Tensor
) -> None:
    keys, values = keys.contiguous(), values.contiguous()
    kw, vw = keys.shape[1] * keys.shape[2], values.shape[1] * values.shape[2]
    _write[(slots.numel(), triton.cdiv(kw + vw, 256))](
        keys,
        values,
        slots,
        cache,
        slots.numel(),
        kw,
        vw,
        cache.shape[2],
        cache.stride(0),
        cache.stride(2),
        cache.stride(3),
        256,
    )


def paged_attention(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    up: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    kv_heads: int,
    groups_v: int,
    rank_v: int,
    norm_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    rope_scaling: float = 1.0,
    max_query_len: int,
    output: torch.Tensor | None = None,
    decode_splits: int = 16,
) -> torch.Tensor:
    if query.device.type != "cuda" or query.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("Triton PALU requires CUDA FP16/BF16 tensors")
    tokens, heads, dim = query.shape
    if dim not in {64, 128, 256} or dim != inv_freq.numel() * 2:
        raise ValueError("Only full, static RoPE head dimensions 64/128/256 are supported")
    groups_k, _, rank_k = up.shape
    splits = decode_splits if max_query_len == 1 else 1
    if splits not in {1, 2, 4, 8, 16}:
        raise ValueError("decode_splits must be a power of two up to 16")
    output = query.new_empty((tokens, heads, rank_v)) if output is None else output
    partial = (
        torch.zeros((splits, tokens, heads, rank_v), device=query.device, dtype=torch.float32)
        if splits > 1
        else output
    )
    lse = (
        torch.full((splits, tokens, heads), -float("inf"), device=query.device, dtype=torch.float32)
        if splits > 1
        else output
    )
    _attention[(triton.cdiv(max_query_len, 16), heads, seq_lens.numel() * splits)](
        query.contiguous(),
        cache,
        block_table,
        query_starts,
        seq_lens,
        up.contiguous(),
        bias if bias is not None else up,
        norm_weight if norm_weight is not None else up,
        inv_freq,
        output,
        partial,
        lse,
        tokens,
        heads,
        kv_heads,
        dim,
        groups_k,
        groups_v,
        rank_k,
        rank_v,
        cache.shape[2],
        cache.stride(0),
        cache.stride(2),
        cache.stride(3),
        block_table.stride(0),
        eps,
        rope_scaling,
        bias is not None,
        norm_weight is not None,
        splits,
        seq_lens.numel(),
        16,
        32,
        triton.next_power_of_2(rank_v),
        num_warps=8,
        enable_fp_fusion=False,
    )
    if splits > 1:
        _reduce[(tokens, heads)](
            partial,
            lse,
            output,
            tokens,
            heads,
            rank_v,
            splits,
            triton.next_power_of_2(rank_v),
            num_warps=4,
        )
    return output
