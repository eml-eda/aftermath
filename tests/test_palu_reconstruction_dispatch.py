"""Reject unknown dispatch instead of fitting traversal to model outputs."""

import pytest

pytest.importorskip("palu_vllm")

from palu_vllm.reconstruction_dispatch import partial_panel


@pytest.mark.parametrize("tile,panel", [(32, 0), (64, 1), (128, 3)])
def test_partial_panel(tile, panel):
    name = f"cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_{tile}x1_tn_align8::Params"
    assert partial_panel(name, 248, 128) == panel


def test_unknown_kernel_fails_closed():
    with pytest.raises(RuntimeError, match="Unrecognized"):
        partial_panel("some_new_cuda_kernel", 248, 128)
    assert partial_panel("internal::gemvx::kernel<...>", 248, 1) == 0
    assert partial_panel("gemv2T_kernel_val<...>", 248, 1) == 0
    with pytest.raises(RuntimeError):
        partial_panel("internal::gemvx::kernel<...>", 248, 2)
