###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Partial neox RoPE for Qwen4.

HF Qwen4 uses interleaved mRoPE (``mrope_section`` over temporal/height/width). For text the
three position ids are equal, so it reduces exactly to 1-D RoPE over the leading
``rotary_dim = partial_rotary_factor * head_dim`` dims with ``rotate_half``.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["apply_partial_neox_rope", "rope_inv_freq"]


def rope_inv_freq(rotary_dim: int, base: float, device=None) -> Tensor:
    return 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64, device=device).float() / rotary_dim))


def apply_partial_neox_rope(x: Tensor, positions: Tensor, inv_freq: Tensor) -> Tensor:
    """``x`` ``[T, heads, head_dim]``; rotates the leading ``2 * len(inv_freq)`` dims.

    Rounding follows HF: fp32 angles, cos/sin cast to ``x.dtype``, then ``x.dtype`` math.
    """
    half = inv_freq.shape[0]
    freqs = positions.float().unsqueeze(-1) * inv_freq.to(positions.device).unsqueeze(0)  # [T, half]
    cos = freqs.cos().to(x.dtype).unsqueeze(-2)
    sin = freqs.sin().to(x.dtype).unsqueeze(-2)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)
