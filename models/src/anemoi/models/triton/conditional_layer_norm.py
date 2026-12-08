# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Triton kernels for :class:`anemoi.models.layers.normalization.TritonConditionalLayerNorm`.

For rows ``x`` of ``channels`` values and conditioning rows ``cond`` of ``cond_channels`` values, the
layer computes

    out = (x - mean(x)) / sqrt(var(x) + eps) * (1 + cond @ scale_weight.T + scale_bias)
          + cond @ bias_weight.T + bias_bias

There are three kernels, each reading ``x`` (and the output gradient) once:

- the forward kernel holds whole rows, works out the scale and the shift of each row from its
  conditioning on the spot, so they never go through GPU memory, and keeps the mean and the inverse
  standard deviation of every row for the backward pass;
- the first backward kernel holds whole rows and gives the gradient of ``x``;
- the second backward kernel goes over the rows one block of channels at a time and gives the
  gradients of the four parameters and that block's share of the gradient of ``cond``. The shares of
  the row groups and channel blocks are added up afterwards, always in the same order.

Sums run in float32 (float64 for float64 inputs). Under autocast the conditioning and the weights are
rounded to the autocast type first, as ``torch.nn.Linear`` does. The scale and the shift are written
out as one multiply-add per conditioning channel, which is exact for these rounded values. The sums
over rows and channels in the second backward kernel run on the tensor cores: under autocast each
gradient value is split into two 16-bit parts there, keeping about 16 bits of it; without autocast,
float32 products use three TF32 passes, which is close to full float32 accuracy, and float64 products
are exact. The backward pass gives the gradient of exactly what the forward kernel computes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


@triton.constexpr_function
def _operand(MM_DTYPE, compute):
    """Type of the factors of the products: 16-bit types stay as they are for the tensor cores."""
    return MM_DTYPE if MM_DTYPE.primitive_bitwidth == 16 else compute


@triton.jit
def _dot(a, b, acc, MM_DTYPE: tl.constexpr, DOT_PRECISION: tl.constexpr, compute: tl.constexpr):
    """``acc + a @ b`` with ``a`` in the compute type and ``b`` in the factor type.

    For 16-bit products ``a`` is split into its 16-bit rounding and the 16-bit rounding of the rest.
    """
    if MM_DTYPE.primitive_bitwidth == 16:
        high = a.to(MM_DTYPE)
        low = (a - high.to(compute)).to(MM_DTYPE)
        acc = tl.dot(high, b, acc, out_dtype=compute)
        return tl.dot(low, b, acc, out_dtype=compute)
    else:
        return tl.dot(a, b, acc, input_precision=DOT_PRECISION, out_dtype=compute)


@triton.jit
def _load_tile(ptr, rows, row_ok, stride, cols, col_ok, compute: tl.constexpr):
    """``(len(rows), len(cols))`` tile of a matrix with contiguous rows, zero outside it, in ``compute``."""
    offsets = rows.to(tl.int64)[:, None] * stride + cols[None, :]
    return tl.load(ptr + offsets, mask=row_ok[:, None] & col_ok[None, :], other=0.0).to(compute)


@triton.jit
def _cond_tile(COND, rows, row_ok, stride_cond, kk, K: tl.constexpr, MM_DTYPE: tl.constexpr, compute: tl.constexpr):
    """``(len(rows), BLOCK_K)`` tile of the rounded conditioning in the factor type, zero past channel K."""
    offsets = rows.to(tl.int64)[:, None] * stride_cond + kk[None, :]
    values = tl.load(COND + offsets, mask=row_ok[:, None] & (kk < K)[None, :], other=0.0)
    return values.to(MM_DTYPE).to(_operand(MM_DTYPE, compute))


@triton.jit
def _weight_tile(WT, kk, cols, col_ok, C: tl.constexpr, K: tl.constexpr, MM_DTYPE: tl.constexpr, compute: tl.constexpr):
    """``(BLOCK_K, len(cols))`` tile of the rounded weights stored as (K, channels), in the factor type."""
    offsets = kk[:, None] * C + cols[None, :]
    values = tl.load(WT + offsets, mask=(kk < K)[:, None] & col_ok[None, :], other=0.0)
    return values.to(MM_DTYPE).to(_operand(MM_DTYPE, compute))


@triton.jit
def _modulation(
    COND,
    rows,
    row_ok,
    stride_cond,
    WST,
    BS,
    WBT,
    BB,
    cols,
    col_ok,
    C: tl.constexpr,
    K: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """``1 + cond[rows] @ scale_weight[cols].T + scale_bias[cols]`` and, if SHIFT, the shift likewise.

    One multiply-add per conditioning channel. ``COND`` and the weights, stored as (K, channels), are
    already rounded and in the compute type.
    """
    dtype = BS.dtype.element_ty
    factor = tl.zeros([rows.shape[0], cols.shape[0]], dtype=dtype)
    factor += (1.0 + tl.load(BS + cols, mask=col_ok, other=0.0))[None, :]
    shift = tl.zeros([rows.shape[0], cols.shape[0]], dtype=dtype)
    if SHIFT:
        shift += tl.load(BB + cols, mask=col_ok, other=0.0)[None, :]
    for k in tl.static_range(K):
        cond_k = tl.load(COND + rows.to(tl.int64) * stride_cond + k, mask=row_ok, other=0.0)[:, None]
        factor += cond_k * tl.load(WST + k * C + cols, mask=col_ok, other=0.0)[None, :]
        if SHIFT:
            shift += cond_k * tl.load(WBT + k * C + cols, mask=col_ok, other=0.0)[None, :]
    return factor, shift


@triton.jit
def _centred(x, MEAN, rows, row_ok, num_rows):
    """``x`` minus the mean of its row, with the mean in the two parts the forward kernel kept."""
    mean = tl.load(MEAN + rows, mask=row_ok, other=0.0)
    rest = tl.load(MEAN + num_rows + rows, mask=row_ok, other=0.0)
    return (x - mean[:, None]) - rest[:, None]


@triton.jit
def _cln_forward(
    X,
    COND,
    WST,
    BS,
    WBT,
    BB,
    OUT,
    MEAN,
    RSTD,
    num_rows,
    stride_x,
    stride_cond,
    stride_out,
    eps,
    eps_rest,
    C: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FLOAT64: tl.constexpr,
):
    # One program normalises BLOCK_M whole rows.
    compute: tl.constexpr = tl.float64 if FLOAT64 else tl.float32
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < num_rows
    c = tl.arange(0, BLOCK_C)
    c_ok = c < C

    x = _load_tile(X, rows, row_ok, stride_x, c, c_ok, compute)
    # Corrected two-pass mean (Chan, Golub and LeVeque, 1983): a first estimate, then the mean of
    # what is left. The two parts together keep the mean to more bits than one number of the
    # compute type, which matters for rows far from zero.
    mean = tl.sum(x, axis=1) / C
    rest = tl.sum(tl.where(c_ok[None, :], x - mean[:, None], 0.0), axis=1) / C
    deviation = tl.where(c_ok[None, :], (x - mean[:, None]) - rest[:, None], 0.0)
    var = tl.sum(deviation * deviation, axis=1) / C
    if FLOAT64:
        # eps arrives in float32: as its float32 value plus the remainder.
        rstd = 1.0 / tl.sqrt(var + eps + eps_rest)
    else:
        rstd = 1.0 / tl.sqrt_rn(var + eps)
    tl.store(MEAN + rows, mean, mask=row_ok)
    tl.store(MEAN + num_rows + rows, rest, mask=row_ok)
    tl.store(RSTD + rows, rstd, mask=row_ok)

    factor, shift = _modulation(COND, rows, row_ok, stride_cond, WST, BS, WBT, BB, c, c_ok, C, K, True)
    out = deviation * rstd[:, None] * factor + shift
    offsets = rows.to(tl.int64)[:, None] * stride_out + c[None, :]
    tl.store(OUT + offsets, out.to(OUT.dtype.element_ty), mask=row_ok[:, None] & c_ok[None, :])


@triton.jit
def _cln_backward_x(
    X,
    COND,
    WST,
    BS,
    GRAD_OUT,
    MEAN,
    RSTD,
    GRAD_X,
    num_rows,
    stride_x,
    stride_cond,
    stride_grad_out,
    stride_grad_x,
    C: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FLOAT64: tl.constexpr,
):
    # Gradient of BLOCK_M whole rows of x. With xhat the normalised x and g = grad_out * (1 + scale)
    # the gradient of xhat:  grad_x = rstd * (g - mean(g) - xhat * mean(g * xhat)).
    compute: tl.constexpr = tl.float64 if FLOAT64 else tl.float32
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < num_rows
    c = tl.arange(0, BLOCK_C)
    c_ok = c < C

    rstd = tl.load(RSTD + rows, mask=row_ok, other=0.0)
    x = _load_tile(X, rows, row_ok, stride_x, c, c_ok, compute)
    grad_out = _load_tile(GRAD_OUT, rows, row_ok, stride_grad_out, c, c_ok, compute)
    xhat = tl.where(c_ok[None, :], _centred(x, MEAN, rows, row_ok, num_rows) * rstd[:, None], 0.0)
    factor, _ = _modulation(COND, rows, row_ok, stride_cond, WST, BS, WST, BS, c, c_ok, C, K, False)
    g = grad_out * factor
    mean_g = tl.sum(g, axis=1) / C
    mean_g_xhat = tl.sum(g * xhat, axis=1) / C
    grad_x = rstd[:, None] * (g - mean_g[:, None] - xhat * mean_g_xhat[:, None])
    offsets = rows.to(tl.int64)[:, None] * stride_grad_x + c[None, :]
    tl.store(GRAD_X + offsets, grad_x.to(GRAD_X.dtype.element_ty), mask=row_ok[:, None] & c_ok[None, :])


@triton.jit
def _cln_backward_params(
    X,
    COND,
    WST,
    WBT,
    GRAD_OUT,
    MEAN,
    RSTD,
    PART_COND,
    PART_WS,
    PART_BS,
    PART_WB,
    PART_BB,
    num_rows,
    rows_per_group,
    stride_x,
    stride_cond,
    stride_grad_out,
    C: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MM_DTYPE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    FLOAT64: tl.constexpr,
):
    # For BLOCK_C channels and one group of rows, with xhat the normalised x and
    # grad_scale = grad_out * xhat the gradient of the scale:
    #   this block's share of grad_cond = grad_scale @ scale_weight + grad_out @ bias_weight (each row),
    #   grad_scale_weight = grad_scale.T @ cond,  grad_scale_bias = sum over rows of grad_scale,
    #   grad_bias_weight = grad_out.T @ cond,     grad_bias_bias = sum over rows of grad_out.
    compute: tl.constexpr = tl.float64 if FLOAT64 else tl.float32
    block = tl.program_id(0)
    group = tl.program_id(1)
    c = block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = c < C
    kk = tl.arange(0, BLOCK_K)
    ws = tl.trans(_weight_tile(WST, kk, c, c_ok, C, K, MM_DTYPE, compute))
    wb = tl.trans(_weight_tile(WBT, kk, c, c_ok, C, K, MM_DTYPE, compute))

    acc_ws = tl.zeros([BLOCK_C, BLOCK_K], dtype=compute)
    acc_wb = tl.zeros([BLOCK_C, BLOCK_K], dtype=compute)
    acc_bs = tl.zeros([BLOCK_C], dtype=compute)
    acc_bb = tl.zeros([BLOCK_C], dtype=compute)
    first = group * rows_per_group
    last = tl.minimum(first + rows_per_group, num_rows)
    for row_start in tl.range(first, last, BLOCK_M):
        rows = row_start + tl.arange(0, BLOCK_M)
        row_ok = rows < last
        rstd = tl.load(RSTD + rows, mask=row_ok, other=0.0)
        x = _load_tile(X, rows, row_ok, stride_x, c, c_ok, compute)
        grad_out = _load_tile(GRAD_OUT, rows, row_ok, stride_grad_out, c, c_ok, compute)
        cond = _cond_tile(COND, rows, row_ok, stride_cond, kk, K, MM_DTYPE, compute)
        # Rows outside the group have rstd 0 and grad_out 0, so they add nothing.
        grad_scale = grad_out * (_centred(x, MEAN, rows, row_ok, num_rows) * rstd[:, None])

        grad_cond = tl.zeros([BLOCK_M, BLOCK_K], dtype=compute)
        grad_cond = _dot(grad_scale, ws, grad_cond, MM_DTYPE, DOT_PRECISION, compute)
        grad_cond = _dot(grad_out, wb, grad_cond, MM_DTYPE, DOT_PRECISION, compute)
        offsets = (block.to(tl.int64) * num_rows + rows)[:, None] * K + kk[None, :]
        tl.store(PART_COND + offsets, grad_cond, mask=row_ok[:, None] & (kk < K)[None, :])

        acc_ws = _dot(tl.trans(grad_scale), cond, acc_ws, MM_DTYPE, DOT_PRECISION, compute)
        acc_wb = _dot(tl.trans(grad_out), cond, acc_wb, MM_DTYPE, DOT_PRECISION, compute)
        acc_bs += tl.sum(grad_scale, axis=0)
        acc_bb += tl.sum(grad_out, axis=0)

    part = group.to(tl.int64) * C
    w_offsets = (part + c)[:, None] * K + kk[None, :]
    w_mask = c_ok[:, None] & (kk < K)[None, :]
    tl.store(PART_WS + w_offsets, acc_ws, mask=w_mask)
    tl.store(PART_WB + w_offsets, acc_wb, mask=w_mask)
    tl.store(PART_BS + part + c, acc_bs, mask=c_ok)
    tl.store(PART_BB + part + c, acc_bb, mask=c_ok)


def _row_tiles(channels: int, element_size: int) -> dict:
    """Rows and warps per program of the kernels that hold whole rows.

    A program takes about 16 KB of x: twice as many rows of 16-bit values as of 32-bit ones.
    """
    block_c = triton.next_power_of_2(channels)
    return dict(
        BLOCK_M=max(1, 16384 // (element_size * block_c)),
        BLOCK_C=block_c,
        num_warps=max(4, min(16, block_c // 256)),
    )


# Tile of the parameter kernel: channels and rows per step.
_PARAM_TILES = dict(BLOCK_M=32, BLOCK_C=64, num_warps=2)


def _rows_view(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a 2D matrix with one row per point and contiguous channels."""
    t = t.reshape(-1, t.shape[-1])
    return t if t.stride(-1) == 1 else t.contiguous()


class ConditionalLayerNormTriton(torch.autograd.Function):
    """Conditional layer normalisation of 2D ``x`` ``(rows, channels)`` with Triton kernels.

    ``cond`` is ``(rows, cond_channels)`` with contiguous rows. ``scale_weight`` and ``bias_weight``
    are ``(channels, cond_channels)``, ``scale_bias`` and ``bias_bias`` are ``(channels,)``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        cond: torch.Tensor,
        scale_weight: torch.Tensor,
        scale_bias: torch.Tensor,
        bias_weight: torch.Tensor,
        bias_bias: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        matmul_dtype: torch.dtype,
    ) -> torch.Tensor:
        cond_dtype = cond.dtype
        num_rows, channels = x.shape
        float64 = x.dtype == torch.float64
        compute_dtype = torch.float64 if float64 else torch.float32
        out = torch.empty((num_rows, channels), dtype=out_dtype, device=x.device)
        # The mean of each row in two parts (see the forward kernel).
        mean = torch.empty((2, num_rows), dtype=compute_dtype, device=x.device)
        rstd = torch.empty(num_rows, dtype=compute_dtype, device=x.device)

        # The kernels take the conditioning and the weights rounded as for the products and then
        # widened to the compute type, the weights stored as (K, channels).
        def rounded(t: torch.Tensor) -> torch.Tensor:
            return t.to(matmul_dtype).to(compute_dtype)

        cond = rounded(cond).contiguous()
        scale_weight_t = rounded(scale_weight).t().contiguous()
        bias_weight_t = rounded(bias_weight).t().contiguous()
        scale_bias = scale_bias.to(compute_dtype).contiguous()
        bias_bias = bias_bias.to(compute_dtype).contiguous()
        common = dict(C=channels, K=cond.shape[1], FLOAT64=float64)
        tiles = _row_tiles(channels, x.element_size())
        eps_float32 = torch.tensor(eps, dtype=torch.float32).item()
        if num_rows > 0:
            _cln_forward[(triton.cdiv(num_rows, tiles["BLOCK_M"]),)](
                x,
                cond,
                scale_weight_t,
                scale_bias,
                bias_weight_t,
                bias_bias,
                out,
                mean,
                rstd,
                num_rows,
                x.stride(0),
                cond.stride(0),
                out.stride(0),
                eps_float32,
                eps - eps_float32,
                num_stages=1,
                **common,
                **tiles,
            )
        ctx.save_for_backward(x, cond, scale_weight_t, scale_bias, bias_weight_t, mean, rstd)
        ctx.common = common
        ctx.matmul_dtype = matmul_dtype
        ctx.cond_dtype = cond_dtype
        ctx.param_dtype = scale_weight.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, cond, scale_weight_t, scale_bias, bias_weight_t, mean, rstd = ctx.saved_tensors
        common = ctx.common
        num_rows, channels = x.shape
        cond_channels = cond.shape[1]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x, memory_format=torch.contiguous_format)

        # Rows are split into enough groups to keep the GPU busy, each group a whole number of tiles.
        block_m, block_c = _PARAM_TILES["BLOCK_M"], min(_PARAM_TILES["BLOCK_C"], triton.next_power_of_2(channels))
        column_blocks = triton.cdiv(channels, block_c)
        target = 4 * torch.cuda.get_device_properties(x.device).multi_processor_count
        row_tiles = max(1, triton.cdiv(num_rows, block_m))
        rows_per_group = triton.cdiv(row_tiles, max(1, min(row_tiles, target // column_blocks))) * block_m
        groups = max(1, triton.cdiv(num_rows, rows_per_group))
        # The kernels fill every entry of these, unless there are no rows.
        new = torch.empty if num_rows > 0 else torch.zeros
        part_cond = new((column_blocks, num_rows, cond_channels), dtype=mean.dtype, device=x.device)
        part_w = new((2, groups, channels, cond_channels), dtype=mean.dtype, device=x.device)
        part_b = new((2, groups, channels), dtype=mean.dtype, device=x.device)

        if num_rows > 0:
            tiles = _row_tiles(channels, x.element_size())
            _cln_backward_x[(triton.cdiv(num_rows, tiles["BLOCK_M"]),)](
                x,
                cond,
                scale_weight_t,
                scale_bias,
                grad_out,
                mean,
                rstd,
                grad_x,
                num_rows,
                x.stride(0),
                cond.stride(0),
                grad_out.stride(0),
                grad_x.stride(0),
                num_stages=1,
                **common,
                **tiles,
            )
            _cln_backward_params[(column_blocks, groups)](
                x,
                cond,
                scale_weight_t,
                bias_weight_t,
                grad_out,
                mean,
                rstd,
                part_cond,
                part_w[0],
                part_b[0],
                part_w[1],
                part_b[1],
                num_rows,
                rows_per_group,
                x.stride(0),
                cond.stride(0),
                grad_out.stride(0),
                BLOCK_M=block_m,
                BLOCK_C=block_c,
                BLOCK_K=max(16, triton.next_power_of_2(cond_channels)),
                MM_DTYPE=_DTYPES[ctx.matmul_dtype],
                DOT_PRECISION="ieee" if common["FLOAT64"] else "tf32x3",
                num_warps=_PARAM_TILES["num_warps"],
                # Two stages load the next step while the kernel calculates the current step.
                # This is faster on Hopper and newer GPUs. On Ampere, the second stage uses
                # too much shared memory and does not save time.
                num_stages=2 if torch.cuda.get_device_capability(x.device)[0] >= 9 else 1,
                **common,
            )
        grad_cond = part_cond.sum(dim=0).to(ctx.cond_dtype)
        grad_w = part_w.sum(dim=1).to(ctx.param_dtype)
        grad_b = part_b.sum(dim=1).to(ctx.param_dtype)
        return grad_x, grad_cond, grad_w[0], grad_b[0], grad_w[1], grad_b[1], None, None, None


def conditional_layer_norm(
    x: torch.Tensor,
    cond: torch.Tensor,
    scale_weight: torch.Tensor,
    scale_bias: torch.Tensor,
    bias_weight: torch.Tensor,
    bias_bias: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    matmul_dtype: torch.dtype,
) -> torch.Tensor:
    """Conditional layer normalisation over the last dimension of ``x`` with the Triton kernels.

    ``cond`` must have the same leading dimensions as ``x`` or broadcast to them. The result has the
    shape of ``x`` and type ``out_dtype``; the conditioning and the weights are rounded to
    ``matmul_dtype`` before they are multiplied.
    """
    if not x.is_cuda:
        raise ValueError(
            "The Triton conditional layer norm needs GPU tensors; use ConditionalLayerNorm on other devices."
        )
    for name, t in (("x", x), ("cond", cond), ("scale_weight", scale_weight), ("bias_weight", bias_weight)):
        if t.dtype not in _DTYPES:
            raise ValueError(
                f"The Triton conditional layer norm takes floating point inputs, got {t.dtype} for {name}."
            )
    if (x.dtype == torch.float64) != (matmul_dtype == torch.float64):
        raise ValueError(
            "The Triton conditional layer norm takes float64 for both or neither of x and the products, "
            f"got {x.dtype} and {matmul_dtype}."
        )
    leading = x.shape[:-1]
    cond = cond.expand(*leading, cond.shape[-1])
    out = ConditionalLayerNormTriton.apply(
        _rows_view(x),
        _rows_view(cond),
        scale_weight,
        scale_bias.contiguous(),
        bias_weight,
        bias_bias.contiguous(),
        eps,
        out_dtype,
        matmul_dtype,
    )
    return out.view(*leading, x.shape[-1])
