"""Shape-only reference traversal discovery for the experimental FP16 decoder.

No model weights, prompts, or quality scores enter this selection. Discovery is
startup-only; decode reads a small device lookup table, never a dense key tensor.
Unknown CUDA kernels fail closed rather than guessing their arithmetic.
"""

import re

import torch


def partial_panel(kernel: str, rank: int, length: int) -> int:
    """Identify the partial 32-wide panel of a supported CUTLASS traversal."""
    if length == 1 and ("gemvx::kernel" in kernel or "gemv2T_kernel_val" in kernel):
        # One-key softmax is identically one, independent of reconstructed K.
        return 0
    match = re.search(
        r"gemm(?:_relu)?_f16_\d+x\d+_(32|64|128)x\d+_tn_align[248](?:>|::)", kernel
    )
    if match is None:
        raise RuntimeError(
            f"Unrecognized reference reconstruction kernel (rank={rank}, length={length}): {kernel}"
        )
    return (rank % int(match[1])) // 32


@torch.inference_mode()
def discover(groups: int, width: int, rank: int, max_length: int, device: torch.device):
    """Return GPU panel indices plus auditable shape/software metadata.

    Restricted to the tested short/4K FP16 experiment, not a portable vendor
    dispatch API. Regenerated in every engine process on its actual GPU/runtime.
    """
    if not 1 <= max_length <= 8192:
        raise ValueError("Experimental reconstruction discovery supports lengths up to 8192")
    if min(groups, width, rank) < 1:
        raise ValueError("Reconstruction dimensions must be positive")
    latent = torch.zeros(max_length, groups, rank, device=device, dtype=torch.float16)
    up = torch.zeros(groups, width, rank, device=device, dtype=torch.float16)
    # Warm dispatch and allocations outside the profiler. Output is not retained.
    for length in range(1, max_length + 1):
        torch.einsum("tgr,gdr->tgd", latent[:length], up)
    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profile:
        for length in range(1, max_length + 1):
            torch.einsum("tgr,gdr->tgd", latent[:length], up)
        torch.cuda.synchronize(device)
    events = sorted(
        (e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    if len(events) != max_length:
        raise RuntimeError("Reference discovery expected exactly one CUDA kernel per GEMM")
    panels = [0] + [partial_panel(e.name, rank, i) for i, e in enumerate(events, 1)]
    metadata = {
        "groups": groups, "width": width, "rank": rank, "max_length": max_length,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device), "kernels": sorted({e.name for e in events}),
        "partial_panels": panels,
    }
    return torch.tensor(panels, device=device, dtype=torch.uint8), metadata
