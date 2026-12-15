# SPDX-License-Identifier: MIT AND Apache-2.0
# Portions adapted from ReCalKV (Apache-2.0); modified for AfterMath.
# See docs/THIRD_PARTY_NOTICES.md and docs/licenses/Apache-2.0.txt.

"""Per-token latent quantization, with a portable packed reference cache.

Rounding follows ReCalKV ea548d5/palu/model/modules/quant.py (asymmetric
default, group_size=0, clip_ratio=1). Block randomized Hadamard is an explicit
adaptation for arbitrary ranks, not the upstream special-order transform.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    size = x.shape[-1]
    result = x
    stride = 1
    while stride < size:
        pairs = result.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        result = torch.stack((left + right, left - right), -2).reshape_as(x)
        stride *= 2
    return result / size**0.5


def rotate(x: torch.Tensor, seed: int, *, inverse: bool = False) -> torch.Tensor:
    """Orthogonal signed block Hadamard; neither padding nor rank inflation."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, (x.shape[-1],), generator=generator).to(x.device)
    signs = signs.to(x.dtype).mul(2).sub(1)
    value = x if inverse else x * signs
    blocks = []
    start = 0
    while start < x.shape[-1]:
        width = 1 << (x.shape[-1] - start).bit_length() - 1
        blocks.append(_hadamard(value[..., start : start + width]))
        start += width
    value = torch.cat(blocks, dim=-1)
    return value * signs if inverse else value


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack each token/group independently into bytes, including 3-bit codes."""
    if bits not in {3, 4}:
        raise ValueError("Packed cache supports 3 or 4 bits")
    width = codes.shape[-1]
    offsets = torch.arange(width, device=codes.device) * bits
    byte = offsets // 8
    shift = offsets % 8
    output = torch.zeros((*codes.shape[:-1], (width * bits + 7) // 8 + 1),
                         dtype=torch.int32, device=codes.device)
    expanded = byte.expand_as(codes)
    output.scatter_add_(-1, expanded, ((codes.int() << shift) & 255).int())
    output.scatter_add_(-1, expanded + 1, (codes.int() >> (8 - shift)).int())
    return output[..., :-1].to(torch.uint8).contiguous()


def unpack_codes(packed: torch.Tensor, width: int, bits: int) -> torch.Tensor:
    offsets = torch.arange(width, device=packed.device) * bits
    byte, shift = offsets // 8, offsets % 8
    padded = torch.nn.functional.pad(packed, (0, 1)).int()
    return (((padded[..., byte] >> shift) | (padded[..., byte + 1] << (8 - shift)))
            & ((1 << bits) - 1)).to(torch.uint8)


@dataclass
class QuantizedLatents:
    """Persistent payload: packed bytes plus FP32 scale and zero point per row."""

    data: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    width: int
    bits: int
    dtype: torch.dtype
    rotation_seed: int | None

    @classmethod
    def encode(cls, x: torch.Tensor, bits: int, *, rotation_seed: int | None = None):
        if bits not in {3, 4}:
            raise ValueError("Expected 3/4-bit cache")
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite latent cache")
        value = rotate(x, rotation_seed) if rotation_seed is not None else x
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite rotated latents")
        # Match upstream arithmetic in the activation dtype. Store the resulting
        # scale in FP32 without changing its rounded numerical value.
        low = value.amin(-1, keepdim=True)
        high = value.amax(-1, keepdim=True)
        scale = (high - low).clamp_min(1e-5) / ((1 << bits) - 1)
        zero = torch.round(-low / scale).clamp(0, (1 << bits) - 1)
        codes = (torch.round(value / scale) + zero).clamp(0, (1 << bits) - 1)
        return cls(pack_codes(codes.to(torch.uint8), bits), scale.float(), zero.float(),
                   x.shape[-1], bits, x.dtype, rotation_seed)

    def decode(self) -> torch.Tensor:
        codes = unpack_codes(self.data, self.width, self.bits).to(self.dtype)
        value = (codes - self.zero.to(self.dtype)) * self.scale.to(self.dtype)
        return rotate(value, self.rotation_seed, inverse=True) if self.rotation_seed is not None else value

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.data, self.scale, self.zero))


def fake_quantize(x: torch.Tensor, bits: int, seed: int | None = None) -> torch.Tensor:
    """Numerical reference; does not imply packed persistent memory savings."""
    if bits == 16:
        return x
    return QuantizedLatents.encode(x, bits, rotation_seed=seed).decode()
