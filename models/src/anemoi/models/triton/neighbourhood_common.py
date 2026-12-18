# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Pieces shared by the attention kernels and the rotary kernel.

They read ``(batch, heads, points, head_dim)`` tensors in any layout where each point's head_dim
values are contiguous, such as views of the model's point-major features.
"""

import torch
import triton
import triton.language as tl

from anemoi.models.triton.utils import _dot_input_precision

# Stands in for minus infinity on masked scores; finite so fully masked rows stay free of NaNs.
_MASKED = tl.constexpr(-1.0e30)
# 1 / ln(2), so the softmax can use exp2.
_RCP_LN2 = tl.constexpr(1.4426950408889634)


@triton.jit
def _base(bh, heads, stride_b, stride_h):
    """Offset of the first point of program ``bh`` (= batch entry * heads + head) in a strided tensor."""
    return (bh // heads) * stride_b + (bh % heads) * stride_h


@triton.jit
def _rows(tok, stride, WIDE: tl.constexpr):
    """Offsets of the points ``tok``, ``stride`` elements apart; in 64 bits if ``WIDE``."""
    if WIDE:
        return tok.to(tl.int64) * stride
    else:
        return tok * stride


def _strides(t: torch.Tensor) -> tuple[int, int, int]:
    """Strides of a ``(batch, heads, points, head_dim)`` tensor over batch, head and point."""
    return t.stride(0), t.stride(1), t.stride(2)


def _rows_readable(t: torch.Tensor) -> torch.Tensor:
    """``t`` as the kernels read it: any layout whose head_dim values of each point are contiguous."""
    return t if t.stride(-1) == 1 else t.contiguous()


def _point_major(batch: int, heads: int, points: int, head_dim: int, like: torch.Tensor) -> torch.Tensor:
    """Empty ``(batch, heads, points, head_dim)`` tensor in the model's point-major layout, so no copy is needed later."""
    return torch.empty((batch, points, heads, head_dim), dtype=like.dtype, device=like.device).transpose(1, 2)


def _needs_wide(*tensors: torch.Tensor) -> bool:
    """Whether the offset of some point from the first point of its batch entry and head reaches 2**31."""
    return any((t.shape[2] - 1) * t.stride(2) + t.shape[3] >= 2**31 for t in tensors)


def _dot_precision(dtype: torch.dtype) -> str:
    """Precision of the kernels' matrix products: PyTorch's float32 matmul setting for float32 inputs.

    16-bit inputs multiply the same either way, so they always get "tf32" and do not start another
    autotuning run when the float32 setting changes.
    """
    return _dot_input_precision() if dtype == torch.float32 else "tf32"


@triton.constexpr_function
def _gradient_precision(dtype, dot_precision):
    """Precision for both orientations of dP and the two products with K in the dQ projection.

    A single TF32 product can lose differences between values or keys with a large shared offset.
    Use three TF32 products when allowed for FP32. The 16-bit paths also pass "tf32" as their
    tuning key, but their products stay in the input type.
    """
    return "tf32x3" if dtype == tl.float32 and dot_precision == "tf32" else "ieee"


def _check_dtype(*tensors: torch.Tensor) -> None:
    """Refuse inputs the kernels cannot multiply: they take float16, bfloat16 and float32."""
    for t in tensors:
        if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                f"The neighbourhood attention kernels take float16, bfloat16 or float32, got {t.dtype}; "
                "use the 'sdpa' backend for other types."
            )
