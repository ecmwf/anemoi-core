# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# Triton infers pointer types and uses uppercase names for compile-time constants.
# ruff: noqa: ANN001, ANN202, N803

"""Triton kernels for the graph orientation score and its gradient with respect to the forecasts.

Each chunk has shape ``[point, group, member]``. A group is one combination of batch index, time
and variable. The forward pass appends the target as the last member. The fit kernels flatten group
and member into a single field axis. Each program processes a block of grid points and either a block
of fields or one group.

The kernels reconstruct tangent frames, normal matrices and pooling weights in float64 from the
neighbour lists and grid geometry. Field values and their sums use the input precision (float32 or
float64).

**Forward pass**

1. ``_fit_forward`` accumulates the 3 x 3 normal equations for directional steepness in one pass
   over the difference neighbours. It solves for the three local tensor components and writes the
   six independent entries of the tensor in Cartesian coordinates.
2. ``_average_forward`` pools these entries, projects the mean onto the local tangent plane and
   computes the energy score and its derivatives for each ensemble member. The pooled tensors stay
   within the kernel. For ``steepness_fit: squared``, the fit uses squared steepness and the score
   uses the matrix square root of the mean. The kernel differentiates through the square root before
   storing the derivatives.

**Backward pass**

1. ``_average_slope`` combines the incoming loss gradient with the saved score derivatives to get
   gradients for the six pooled entries. It also applies the pooling normalisation.
2. ``_average_backward`` gathers contributions from every pooling neighbourhood that contains
   the point and projects the gradient back onto the three local tensor components.
3. ``_fit_backward`` differentiates the fit and the absolute or squared differences. Each difference
   contributes equal and opposite gradients at its endpoints. Atomic additions can vary in order
   between runs, affecting the last few bits of the result. The other sums use a fixed order.

With ``fold_weights``, the same kernels handle up to two angular harmonics. The fit also estimates
the gradient g from signed differences and stores ``|g| (cos(n a), sin(n a))`` for each order n, where
a is the gradient angle from east. Pooling rotates these pairs into the local frame before including
them in the score. The backward pass applies the transpose rotation and differentiates the gradient fit.
Triton omits this calculation when all harmonic weights are zero.
"""

import einops
import torch
import triton
import triton.language as tl

from anemoi.training.losses.energy_score import NORM_EPSILON
from anemoi.training.losses.graph_orientation_score import ROOT_FLOOR

_BLOCK_POINTS = 32
# Each row holds x, y, z, east_x, east_y, 1 / reach^2 and 1 / sum of taper weights.
_GEOMETRY = tl.constexpr(7)


def _members_padded(members: int) -> int:
    """Return the padded member count as a power of two. The kernels mask unused entries.

    The minimum of four avoids incorrect sums in Triton 3.5.1 for three-dimensional blocks
    with a member axis of length two.
    """
    return max(4, triton.next_power_of_2(members))


@triton.jit
def _sign(x):
    return tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0)).to(x.dtype)


@triton.jit
def _position(geometry, p, mask):
    x = tl.load(geometry + p * _GEOMETRY + 0, mask=mask, other=0.0)
    y = tl.load(geometry + p * _GEOMETRY + 1, mask=mask, other=0.0)
    z = tl.load(geometry + p * _GEOMETRY + 2, mask=mask, other=0.0)
    return x, y, z


@triton.jit
def _frame(geometry, p, mask):
    """Return the unit position, east (x, y only) and north (position crossed with east)."""
    x, y, z = _position(geometry, p, mask)
    east_x = tl.load(geometry + p * _GEOMETRY + 3, mask=mask, other=0.0)
    east_y = tl.load(geometry + p * _GEOMETRY + 4, mask=mask, other=0.0)
    return x, y, z, east_x, east_y, -z * east_y, z * east_x, x * east_y - y * east_x


@triton.jit
def _design(geometry, x, y, z, east_x, east_y, north_x, north_y, north_z, q, valid, typical_length):
    """Return the design row, distance scale and tangent displacement to neighbour q.

    For a displacement of length d in unit direction u, the row is (u_e^2, u_n^2, 2 u_e u_n).
    The scale is ``typical_length / d``. The last two values are the east and north displacements.
    All six values are zero for padded neighbours.
    """
    qx, qy, qz = _position(geometry, q, valid)
    step_x, step_y, step_z = qx - x, qy - y, qz - z
    step_east = tl.where(valid, step_x * east_x + step_y * east_y, 0.0)
    step_north = tl.where(valid, step_x * north_x + step_y * north_y + step_z * north_z, 0.0)
    length_squared = tl.where(valid, step_east * step_east + step_north * step_north, 1.0)
    inverse = tl.where(valid, 1.0 / length_squared, 0.0)
    return (
        step_east * step_east * inverse,
        step_north * step_north * inverse,
        2.0 * step_east * step_north * inverse,
        tl.where(valid, typical_length / tl.sqrt(length_squared), 0.0),
        step_east,
        step_north,
    )


@triton.jit
def _power(re, im, ORDER: tl.constexpr):
    """Return the real and imaginary parts of (re + i im)^ORDER for even ORDER >= 2."""
    square_re = re * re - im * im
    square_im = 2.0 * re * im
    out_re = square_re
    out_im = square_im
    for _ in tl.static_range(ORDER // 2 - 1):
        out_re, out_im = out_re * square_re - out_im * square_im, out_re * square_im + out_im * square_re
    return out_re, out_im


@triton.jit
def _turn(east_x, east_y, east_x_there, east_y_there, north_x, north_y, ORDER: tl.constexpr):
    """Return cos(ORDER a) and sin(ORDER a) for the rotation between local frames.

    Project the neighbour's east axis onto the tangent plane at the centre. Its normalised east
    and north components give cos(a) and sin(a) directly, so a complex power gives the rotation
    for the harmonic. Both east axes have zero z component.
    """
    along_east = east_x_there * east_x + east_y_there * east_y
    along_north = east_x_there * north_x + east_y_there * north_y
    length = tl.sqrt(along_east * along_east + along_north * along_north)
    # Padded neighbours have zero length and contribute zero to both components.
    inverse = tl.where(length > 0.0, 1.0 / length, 0.0)
    return _power(along_east * inverse, along_north * inverse, ORDER)


@triton.jit
def _gradient_inverse(h00, h01, h11, mask):
    """Invert the 2 x 2 gradient normal matrix. Return (k00, k01, k11), with zeros outside ``mask``."""
    determinant = h00 * h11 - h01 * h01
    scale = tl.where(mask, 1.0 / tl.where(mask, determinant, 1.0), 0.0)
    return h11 * scale, -h01 * scale, h00 * scale


@triton.jit
def _inverse(g00, g11, g22, g01, g02, g12, mask):
    """Invert the symmetric 3 x 3 normal matrix in input entry order. Return zeros outside ``mask``."""
    a00 = g11 * g22 - g12 * g12
    a11 = g00 * g22 - g02 * g02
    a22 = g00 * g11 - g01 * g01
    a01 = g02 * g12 - g01 * g22
    a02 = g01 * g12 - g11 * g02
    a12 = g01 * g02 - g00 * g12
    determinant = g00 * a00 + g01 * a01 + g02 * a02
    scale = tl.where(mask, 1.0 / tl.where(mask, determinant, 1.0), 0.0)
    return a00 * scale, a11 * scale, a22 * scale, a01 * scale, a02 * scale, a12 * scale


@triton.jit
def _pick(i, x, y, z):
    """Select x, y or z by coordinate index i for each tensor entry. The result has shape ``[point, entry]``."""
    return tl.where(i[None, :] == 0, x[:, None], tl.where(i[None, :] == 1, y[:, None], z[:, None]))


@triton.jit
def _entry_weights(east_x, east_y, north_x, north_y, north_z):
    """Return weights of shape ``[point, entry]`` for the local and Cartesian tensor transformations.

    For east and north unit vectors e and n, the first three arrays map the local tensor J to
    M = J_ee e e^T + J_nn n n^T + J_en (e n^T + n e^T). The entry order is xx, yy, zz, xy, xz, yz
    with two zeros for padding. The last three arrays recover J_ee - J_nn, 2 J_en and J_ee + J_nn
    from M, counting each off-diagonal entry twice.
    """
    e = tl.arange(0, 8)
    first = tl.where(e < 3, e, tl.where(e < 5, 0, 1))
    second = tl.where(e < 3, e, tl.where(e == 3, 1, 2))
    count = tl.where(e < 3, 1.0, tl.where(e < 6, 2.0, 0.0))[None, :]
    zero = tl.zeros_like(east_x)
    east_a = _pick(first, east_x, east_y, zero)
    east_b = _pick(second, east_x, east_y, zero)
    north_a = _pick(first, north_x, north_y, north_z)
    north_b = _pick(second, north_x, north_y, north_z)
    real = (e < 6)[None, :]
    basis_0 = tl.where(real, east_a * east_b, 0.0)
    basis_1 = tl.where(real, north_a * north_b, 0.0)
    basis_2 = tl.where(real, east_a * north_b + north_a * east_b, 0.0)
    return basis_0, basis_1, basis_2, count * (basis_0 - basis_1), count * basis_2, count * (basis_0 + basis_1)


@triton.jit
def _pooling_weight(geometry, x, y, z, inverse_reach_squared, inverse_total, q, valid):
    """Return the taper weight of q at (x, y, z) times ``inverse_total``, or zero for padding."""
    qx, qy, qz = _position(geometry, q, valid)
    distance_squared = (qx - x) * (qx - x) + (qy - y) * (qy - y) + (qz - z) * (qz - z)
    taper = tl.maximum(1.0 - distance_squared * inverse_reach_squared, 0.0)
    return tl.where(valid, taper * taper * inverse_total, 0.0)


@triton.jit
def _fit_forward(
    x,  # [point, field]
    difference_index,  # [point, NEIGHBOURS], -1 for empty slots
    geometry,  # [point, _GEOMETRY], float64
    typical_length,  # [1], float64
    full,  # [point, 6, field]
    folds,  # [point, 2 * FOLDS, field], cosine and sine components for each active harmonic
    constants,  # [6], see _constants
    n_points,
    n_fields,
    NEIGHBOURS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_F: tl.constexpr,
    FOLDS: tl.constexpr,
    ORDER_0: tl.constexpr,
    ORDER_1: tl.constexpr,
    SQUARED: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    in_points = p < n_points
    in_fields = f < n_fields
    mask = in_points[:, None] & in_fields[None, :]
    p64 = p.to(tl.int64)
    px, py, pz, east_x, east_y, north_x, north_y, north_z = _frame(geometry, p64, in_points)
    typical = tl.load(typical_length)
    x_p = tl.load(x + p64[:, None] * n_fields + f[None, :], mask=mask, other=0.0)
    dtype = x_p.dtype
    # Fit the gradient g to signed differences dx. For tangent steps s, solve H g = sum(s dx)
    # with H = sum(s s^T) over the difference neighbours.
    h00 = tl.zeros([BLOCK_P], dtype=tl.float64)
    h01 = tl.zeros_like(h00)
    h11 = tl.zeros_like(h00)
    along_east = tl.zeros_like(x_p)
    along_north = tl.zeros_like(x_p)

    # Fit the tensor entries to steepness y. Each design vector d contributes d d^T to G and d y
    # to the right hand side. All fields at a point share G.
    g00 = tl.zeros([BLOCK_P], dtype=tl.float64)
    g11 = tl.zeros_like(g00)
    g22 = tl.zeros_like(g00)
    g01 = tl.zeros_like(g00)
    g02 = tl.zeros_like(g00)
    g12 = tl.zeros_like(g00)
    right_0 = tl.zeros_like(x_p)
    right_1 = tl.zeros_like(x_p)
    right_2 = tl.zeros_like(x_p)
    for n in tl.static_range(NEIGHBOURS):
        q = tl.load(difference_index + p64 * NEIGHBOURS + n, mask=in_points, other=-1)
        valid = in_points & (q >= 0)
        q64 = tl.where(valid, q, 0).to(tl.int64)
        d0, d1, d2, scale, step_east, step_north = _design(
            geometry,
            px,
            py,
            pz,
            east_x,
            east_y,
            north_x,
            north_y,
            north_z,
            q64,
            valid,
            typical,
        )
        g00 += d0 * d0
        g11 += d1 * d1
        g22 += d2 * d2
        g01 += d0 * d1
        g02 += d0 * d2
        g12 += d1 * d2
        x_q = tl.load(x + q64[:, None] * n_fields + f[None, :], mask=valid[:, None] & in_fields[None, :], other=0.0)
        steepness = tl.abs(x_q - x_p) * scale.to(dtype)[:, None]
        if SQUARED:
            steepness = steepness * steepness
        right_0 += d0.to(dtype)[:, None] * steepness
        right_1 += d1.to(dtype)[:, None] * steepness
        right_2 += d2.to(dtype)[:, None] * steepness
        if FOLDS > 0:
            h00 += step_east * step_east
            h01 += step_east * step_north
            h11 += step_north * step_north
            along_east += step_east.to(dtype)[:, None] * (x_q - x_p)
            along_north += step_north.to(dtype)[:, None] * (x_q - x_p)

    i00, i11, i22, i01, i02, i12 = _inverse(g00, g11, g22, g01, g02, g12, in_points)
    local_0 = i00.to(dtype)[:, None] * right_0 + i01.to(dtype)[:, None] * right_1 + i02.to(dtype)[:, None] * right_2
    local_1 = i01.to(dtype)[:, None] * right_0 + i11.to(dtype)[:, None] * right_1 + i12.to(dtype)[:, None] * right_2
    local_2 = i02.to(dtype)[:, None] * right_0 + i12.to(dtype)[:, None] * right_1 + i22.to(dtype)[:, None] * right_2

    basis_0, basis_1, basis_2, _, _, _ = _entry_weights(east_x, east_y, north_x, north_y, north_z)
    entries = (
        basis_0.to(dtype)[:, :, None] * local_0[:, None, :]
        + basis_1.to(dtype)[:, :, None] * local_1[:, None, :]
        + basis_2.to(dtype)[:, :, None] * local_2[:, None, :]
    )
    e = tl.arange(0, 8)
    tl.store(
        full + (p64[:, None, None] * 6 + e[None, :, None]) * n_fields + f[None, None, :],
        entries,
        mask=mask[:, None, :] & (e < 6)[None, :, None],
    )

    if FOLDS > 0:
        k00, k01, k11 = _gradient_inverse(h00, h01, h11, in_points)
        gradient_east = k00.to(dtype)[:, None] * along_east + k01.to(dtype)[:, None] * along_north
        gradient_north = k01.to(dtype)[:, None] * along_east + k11.to(dtype)[:, None] * along_north
        size = tl.sqrt(gradient_east * gradient_east + gradient_north * gradient_north + tl.load(constants + 1))
        unit_east = gradient_east / size
        unit_north = gradient_north / size
        where = (p64[:, None] * 2 * FOLDS) * n_fields + f[None, :]
        re, im = _power(unit_east, unit_north, ORDER_0)
        tl.store(folds + where, size * re, mask=mask)
        tl.store(folds + where + n_fields, size * im, mask=mask)
        if FOLDS > 1:
            re, im = _power(unit_east, unit_north, ORDER_1)
            tl.store(folds + where + 2 * n_fields, size * re, mask=mask)
            tl.store(folds + where + 3 * n_fields, size * im, mask=mask)


@triton.jit
def _average_forward(
    full,  # [point, 6, group, member + 1], target last
    folds,  # [point, 2 * FOLDS, group, member + 1], target last
    pooling_index,  # [point, ROW], -1 for empty slots
    geometry,  # [point, _GEOMETRY], float64
    score,  # [point, group]
    slope,  # [point, group, member, COMPONENTS]
    n_points,
    n_groups,
    constants,  # [6], see _constants
    ROW: tl.constexpr,
    MEMBERS: tl.constexpr,
    MEMBERS_P2: tl.constexpr,  # padded length including the target
    BLOCK_P: tl.constexpr,
    FOLDS: tl.constexpr,
    ORDER_0: tl.constexpr,
    ORDER_1: tl.constexpr,
    COMPONENTS: tl.constexpr,  # 3 + 2 * FOLDS
    SQUARED: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    group = tl.program_id(1)
    in_points = p < n_points
    p64 = p.to(tl.int64)
    m = tl.arange(0, MEMBERS_P2)
    e = tl.arange(0, 8)
    is_member = m < MEMBERS
    is_field = m < MEMBERS + 1
    is_entry = e < 6
    fields = n_groups * (MEMBERS + 1)
    dtype = full.dtype.element_ty
    px, py, pz, east_x, east_y, north_x, north_y, north_z = _frame(geometry, p64, in_points)
    inverse_reach_squared = tl.load(geometry + p64 * _GEOMETRY + 5, mask=in_points, other=0.0)
    inverse_total = tl.load(geometry + p64 * _GEOMETRY + 6, mask=in_points, other=0.0)

    # Pool the Cartesian entries in [point, entry, member]. Rotate each harmonic into the
    # centre's frame before accumulating its cosine and sine components in [point, member].
    averaged = tl.zeros([BLOCK_P, 8, MEMBERS_P2], dtype=dtype)
    fold_c0 = tl.zeros([BLOCK_P, MEMBERS_P2], dtype=dtype)
    fold_s0 = tl.zeros_like(fold_c0)
    fold_c1 = tl.zeros_like(fold_c0)
    fold_s1 = tl.zeros_like(fold_c0)
    # Include each harmonic scale in the pooling weights. With Triton 3.5.1, scaling the final
    # sum can introduce errors of about 1e-8 in float64 gradients even when the score is accurate.
    scale_0 = tl.load(constants + 3)
    scale_1 = tl.load(constants + 4)
    for k in range(ROW):
        q = tl.load(pooling_index + p64 * ROW + k, mask=in_points, other=-1)
        valid = in_points & (q >= 0)
        q64 = tl.where(valid, q, 0).to(tl.int64)
        w = _pooling_weight(geometry, px, py, pz, inverse_reach_squared, inverse_total, q64, valid).to(dtype)
        values = tl.load(
            full + (q64[:, None, None] * 6 + e[None, :, None]) * fields + group * (MEMBERS + 1) + m[None, None, :],
            mask=valid[:, None, None] & is_entry[None, :, None] & is_field[None, None, :],
            other=0.0,
        )
        averaged += w[:, None, None] * values
        if FOLDS > 0:
            east_x_there = tl.load(geometry + q64 * _GEOMETRY + 3, mask=valid, other=0.0)
            east_y_there = tl.load(geometry + q64 * _GEOMETRY + 4, mask=valid, other=0.0)
            where = (q64[:, None] * 2 * FOLDS) * fields + group * (MEMBERS + 1) + m[None, :]
            fold_mask = valid[:, None] & is_field[None, :]
            cos, sin = _turn(east_x, east_y, east_x_there, east_y_there, north_x, north_y, ORDER_0)
            c = tl.load(folds + where, mask=fold_mask, other=0.0)
            s = tl.load(folds + where + fields, mask=fold_mask, other=0.0)
            fold_c0 += (scale_0 * w)[:, None] * (cos.to(dtype)[:, None] * c - sin.to(dtype)[:, None] * s)
            fold_s0 += (scale_0 * w)[:, None] * (sin.to(dtype)[:, None] * c + cos.to(dtype)[:, None] * s)
            if FOLDS > 1:
                cos, sin = _turn(east_x, east_y, east_x_there, east_y_there, north_x, north_y, ORDER_1)
                c = tl.load(folds + where + 2 * fields, mask=fold_mask, other=0.0)
                s = tl.load(folds + where + 3 * fields, mask=fold_mask, other=0.0)
                fold_c1 += (scale_1 * w)[:, None] * (cos.to(dtype)[:, None] * c - sin.to(dtype)[:, None] * s)
                fold_s1 += (scale_1 * w)[:, None] * (sin.to(dtype)[:, None] * c + cos.to(dtype)[:, None] * s)

    coefficient = tl.load(constants)
    norm_epsilon = tl.load(constants + 1)
    steepness_weight = tl.load(constants + 2)

    # Project the pooled tensor onto local east and north for each member and the target.
    _, _, _, weights_0, weights_1, weights_2 = _entry_weights(east_x, east_y, north_x, north_y, north_z)
    v_0 = tl.sum(weights_0.to(dtype)[:, :, None] * averaged, axis=1)
    v_1 = tl.sum(weights_1.to(dtype)[:, :, None] * averaged, axis=1)
    if SQUARED:
        # For (a, b, trace) = (Q_ee - Q_nn, 2 Q_en, Q_ee + Q_nn), clip negative eigenvalues
        # and take the regularised square root as in GraphOrientationScoreLoss.square_root.
        root_floor = tl.load(constants + 5)
        a = v_0
        b = v_1
        trace = tl.sum(weights_2.to(dtype)[:, :, None] * averaged, axis=1)
        spread = tl.sqrt(a * a + b * b + norm_epsilon)
        rises = trace + spread >= 0.0
        both_rise = trace - spread >= 0.0
        larger = tl.where(rises, 0.5 * (trace + spread), 0.0)
        smaller = tl.where(both_rise, 0.5 * (trace - spread), 0.0)
        # Where both eigenvalues are kept, their difference is the spread itself. Taking it directly keeps its
        # size and slope for nearly isotropic tensors, where the two eigenvalues agree to float32 precision.
        difference = tl.where(both_rise, spread, larger)
        eigenvalue_sum = larger + smaller
        floor_squared = root_floor * root_floor
        root = tl.sqrt(larger * smaller + floor_squared * eigenvalue_sum * eigenvalue_sum + norm_epsilon)
        s = tl.sqrt(eigenvalue_sum + 2.0 * root + norm_epsilon)
        strength = difference / (s * spread)
        v_0 = strength * a
        v_1 = strength * b
        v_2 = steepness_weight * s
    else:
        # Weight the trace before summing. Scaling the sum in Triton 3.5.1 can introduce errors
        # of about 1e-6 in the float64 trace gradient even when the score is accurate.
        v_2 = tl.sum((steepness_weight * weights_2.to(dtype))[:, :, None] * averaged, axis=1)
    is_truth = (m == MEMBERS)[None, :]
    t_0 = tl.sum(tl.where(is_truth, v_0, 0.0), axis=1)
    t_1 = tl.sum(tl.where(is_truth, v_1, 0.0), axis=1)
    t_2 = tl.sum(tl.where(is_truth, v_2, 0.0), axis=1)

    # The energy score uses distances to the target and between pairs of ensemble members.
    d_0 = v_0 - t_0[:, None]
    d_1 = v_1 - t_1[:, None]
    d_2 = v_2 - t_2[:, None]
    squared = d_0 * d_0 + d_1 * d_1 + d_2 * d_2
    pair_0 = v_0[:, :, None] - v_0[:, None, :]
    pair_1 = v_1[:, :, None] - v_1[:, None, :]
    pair_2 = v_2[:, :, None] - v_2[:, None, :]
    pair_squared = pair_0 * pair_0 + pair_1 * pair_1 + pair_2 * pair_2
    # The pooled harmonics already include the rotation and scale for each order.
    v_3 = fold_c0
    v_4 = fold_s0
    v_5 = fold_c1
    v_6 = fold_s1
    d_3 = v_3 - tl.sum(tl.where(is_truth, v_3, 0.0), axis=1)[:, None]
    d_4 = v_4 - tl.sum(tl.where(is_truth, v_4, 0.0), axis=1)[:, None]
    d_5 = v_5 - tl.sum(tl.where(is_truth, v_5, 0.0), axis=1)[:, None]
    d_6 = v_6 - tl.sum(tl.where(is_truth, v_6, 0.0), axis=1)[:, None]
    pair_3 = v_3[:, :, None] - v_3[:, None, :]
    pair_4 = v_4[:, :, None] - v_4[:, None, :]
    pair_5 = v_5[:, :, None] - v_5[:, None, :]
    pair_6 = v_6[:, :, None] - v_6[:, None, :]
    if FOLDS > 0:
        squared += d_3 * d_3 + d_4 * d_4
        pair_squared += pair_3 * pair_3 + pair_4 * pair_4
    if FOLDS > 1:
        squared += d_5 * d_5 + d_6 * d_6
        pair_squared += pair_5 * pair_5 + pair_6 * pair_6
    error = tl.sqrt(squared + norm_epsilon)
    member_mask = is_member[None, :]
    total = tl.sum(tl.where(member_mask, error, 0.0), axis=1) / MEMBERS
    slope_0 = d_0 / (MEMBERS * error)
    slope_1 = d_1 / (MEMBERS * error)
    slope_2 = d_2 / (MEMBERS * error)
    distance = tl.sqrt(pair_squared + norm_epsilon)
    upper = (m[:, None] < m[None, :])[None, :, :]
    total -= coefficient * tl.sum(
        tl.sum(tl.where((is_member[:, None] & is_member[None, :])[None, :, :] & upper, distance, 0.0), axis=2),
        axis=1,
    )
    # Exclude diagonal pairs from the gradient. Two evaluations of the same member can differ by
    # a rounding error, which division by the near-zero distance can amplify.
    both = (is_member[:, None] & is_member[None, :] & (m[:, None] != m[None, :]))[None, :, :]
    slope_0 -= coefficient * tl.sum(tl.where(both, pair_0 / distance, 0.0), axis=2)
    slope_1 -= coefficient * tl.sum(tl.where(both, pair_1 / distance, 0.0), axis=2)
    slope_2 -= coefficient * tl.sum(tl.where(both, pair_2 / distance, 0.0), axis=2)
    if SQUARED:
        # Differentiate (share * a / spread, share * b / spread, w * s) with respect to (a, b, trace).
        # The first two components depend on both the direction (a, b) / spread and the amplitude
        # share = (larger - smaller) / s. Only unclipped eigenvalues contribute to the derivative.
        share = difference / s
        slope_m = (slope_0 * a + slope_1 * b) / spread
        slope_s = steepness_weight * slope_2 - slope_m * share / s
        # Partial derivatives of s include the trace term in the regularised determinant.
        s_larger = (1.0 + (smaller + 2.0 * floor_squared * eigenvalue_sum) / root) / (2.0 * s)
        s_smaller = (1.0 + (larger + 2.0 * floor_squared * eigenvalue_sum) / root) / (2.0 * s)
        slope_larger = slope_s * s_larger + slope_m / s
        slope_smaller = slope_s * s_smaller - slope_m / s
        slope_larger = tl.where(rises, 0.5 * slope_larger, 0.0)
        slope_smaller = tl.where(both_rise, 0.5 * slope_smaller, 0.0)
        slope_spread = slope_larger - slope_smaller
        cube = spread * spread * spread
        slope_a = share * (slope_0 * (b * b + norm_epsilon) - slope_1 * a * b) / cube + slope_spread * a / spread
        slope_b = share * (slope_1 * (a * a + norm_epsilon) - slope_0 * a * b) / cube + slope_spread * b / spread
        slope_0 = slope_a
        slope_1 = slope_b
        slope_2 = slope_larger + slope_smaller

    tl.store(score + p64 * n_groups + group, total, mask=in_points)
    out = ((p64[:, None] * n_groups + group) * MEMBERS + m[None, :]) * COMPONENTS
    store_mask = in_points[:, None] & member_mask
    tl.store(slope + out, slope_0, mask=store_mask)
    tl.store(slope + out + 1, slope_1, mask=store_mask)
    tl.store(slope + out + 2, slope_2, mask=store_mask)
    if FOLDS > 0:
        slope_3 = d_3 / (MEMBERS * error) - coefficient * tl.sum(tl.where(both, pair_3 / distance, 0.0), axis=2)
        slope_4 = d_4 / (MEMBERS * error) - coefficient * tl.sum(tl.where(both, pair_4 / distance, 0.0), axis=2)
        tl.store(slope + out + 3, slope_3, mask=store_mask)
        tl.store(slope + out + 4, slope_4, mask=store_mask)
    if FOLDS > 1:
        slope_5 = d_5 / (MEMBERS * error) - coefficient * tl.sum(tl.where(both, pair_5 / distance, 0.0), axis=2)
        slope_6 = d_6 / (MEMBERS * error) - coefficient * tl.sum(tl.where(both, pair_6 / distance, 0.0), axis=2)
        tl.store(slope + out + 5, slope_5, mask=store_mask)
        tl.store(slope + out + 6, slope_6, mask=store_mask)


@triton.jit
def _average_slope(
    grad,  # [point, group], loss gradient with respect to the pointwise score
    slope,  # [point, group, member, COMPONENTS]
    geometry,  # [point, _GEOMETRY], float64
    averaged_slope,  # [point, 6, group, member]
    fold_slope,  # [point, 2 * FOLDS, group, member], gradients of pooled harmonics
    n_points,
    n_groups,
    constants,  # [6], see _constants
    MEMBERS: tl.constexpr,
    MEMBERS_P2: tl.constexpr,
    BLOCK_P: tl.constexpr,
    FOLDS: tl.constexpr,
    COMPONENTS: tl.constexpr,
    SQUARED: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    group = tl.program_id(1)
    in_points = p < n_points
    p64 = p.to(tl.int64)
    m = tl.arange(0, MEMBERS_P2)
    e = tl.arange(0, 8)
    is_member = m < MEMBERS
    dtype = grad.dtype.element_ty
    _, _, _, east_x, east_y, north_x, north_y, north_z = _frame(geometry, p64, in_points)

    # Divide the incoming gradient by the sum of taper weights once per centre.
    # _average_backward can then use the unnormalised taper for every neighbour.
    inverse_total = tl.load(geometry + p64 * _GEOMETRY + 6, mask=in_points, other=0.0)
    g = tl.load(grad + p64 * n_groups + group, mask=in_points, other=0.0) * inverse_total.to(dtype)
    where = ((p64[:, None] * n_groups + group) * MEMBERS + m[None, :]) * COMPONENTS
    member_mask = in_points[:, None] & is_member[None, :]
    g_0 = g[:, None] * tl.load(slope + where, mask=member_mask, other=0.0)
    g_1 = g[:, None] * tl.load(slope + where + 1, mask=member_mask, other=0.0)
    # For the squared fit, the saved trace derivative already includes steepness_weight.
    if SQUARED:
        g_2 = g[:, None] * tl.load(slope + where + 2, mask=member_mask, other=0.0)
    else:
        g_2 = g[:, None] * tl.load(slope + where + 2, mask=member_mask, other=0.0) * tl.load(constants + 2)
    _, _, _, weights_0, weights_1, weights_2 = _entry_weights(east_x, east_y, north_x, north_y, north_z)
    entries = (
        weights_0.to(dtype)[:, :, None] * g_0[:, None, :]
        + weights_1.to(dtype)[:, :, None] * g_1[:, None, :]
        + weights_2.to(dtype)[:, :, None] * g_2[:, None, :]
    )
    tl.store(
        averaged_slope + ((p64[:, None, None] * 6 + e[None, :, None]) * n_groups + group) * MEMBERS + m[None, None, :],
        entries,
        mask=member_mask[:, None, :] & (e < 6)[None, :, None],
    )
    if FOLDS > 0:
        out = ((p64[:, None] * 2 * FOLDS) * n_groups + group) * MEMBERS + m[None, :]
        step = n_groups * MEMBERS
        scale = tl.load(constants + 3)
        tl.store(fold_slope + out, g[:, None] * scale * tl.load(slope + where + 3, mask=member_mask), mask=member_mask)
        tl.store(
            fold_slope + out + step,
            g[:, None] * scale * tl.load(slope + where + 4, mask=member_mask),
            mask=member_mask,
        )
        if FOLDS > 1:
            scale = tl.load(constants + 4)
            tl.store(
                fold_slope + out + 2 * step,
                g[:, None] * scale * tl.load(slope + where + 5, mask=member_mask),
                mask=member_mask,
            )
            tl.store(
                fold_slope + out + 3 * step,
                g[:, None] * scale * tl.load(slope + where + 6, mask=member_mask),
                mask=member_mask,
            )


@triton.jit
def _average_backward(
    averaged_slope,  # [point, 6, group, member], from _average_slope
    fold_slope,  # [point, 2 * FOLDS, group, member], from _average_slope
    reverse_start,  # [point + 1], offsets into reverse_pooling
    reverse_pooling,  # [entries], pooling centres grouped by source point
    geometry,  # [point, _GEOMETRY], float64
    grad_local,  # [point, 3, group, member]
    grad_folds,  # [point, 2 * FOLDS, group, member], gradients of local harmonics
    n_points,
    n_groups,
    MEMBERS: tl.constexpr,
    MEMBERS_P2: tl.constexpr,
    BLOCK_P: tl.constexpr,
    FOLDS: tl.constexpr,
    ORDER_0: tl.constexpr,
    ORDER_1: tl.constexpr,
):
    q = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    group = tl.program_id(1)
    in_points = q < n_points
    q64 = q.to(tl.int64)
    m = tl.arange(0, MEMBERS_P2)
    e = tl.arange(0, 8)
    is_member = m < MEMBERS
    is_entry = e < 6
    dtype = averaged_slope.dtype.element_ty
    qx, qy, qz, east_x, east_y, north_x, north_y, north_z = _frame(geometry, q64, in_points)
    start = tl.load(reverse_start + q64, mask=in_points, other=0)
    count = tl.load(reverse_start + q64 + 1, mask=in_points, other=0) - start
    longest = tl.max(count, axis=0)

    # Gather gradients at q from every centre p whose neighbourhood contains q.
    # Apply the transpose of each rotation to bring the harmonic gradients back to q.
    accumulated = tl.zeros([BLOCK_P, 8, MEMBERS_P2], dtype=dtype)
    fold_c0 = tl.zeros([BLOCK_P, MEMBERS_P2], dtype=dtype)
    fold_s0 = tl.zeros_like(fold_c0)
    fold_c1 = tl.zeros_like(fold_c0)
    fold_s1 = tl.zeros_like(fold_c0)
    for j in range(longest):
        valid = in_points & (j < count)
        p = tl.load(reverse_pooling + start + j, mask=valid, other=0).to(tl.int64)
        inverse_reach_squared = tl.load(geometry + p * _GEOMETRY + 5, mask=valid, other=0.0)
        # Use the reach at p. The normalisation at p is included in _average_slope.
        w = _pooling_weight(geometry, qx, qy, qz, inverse_reach_squared, 1.0, p, valid).to(dtype)
        values = tl.load(
            averaged_slope
            + ((p[:, None, None] * 6 + e[None, :, None]) * n_groups + group) * MEMBERS
            + m[None, None, :],
            mask=valid[:, None, None] & is_entry[None, :, None] & is_member[None, None, :],
            other=0.0,
        )
        accumulated += w[:, None, None] * values
        if FOLDS > 0:
            _, _, _, east_x_p, east_y_p, north_x_p, north_y_p, _ = _frame(geometry, p, valid)
            where = ((p[:, None] * 2 * FOLDS) * n_groups + group) * MEMBERS + m[None, :]
            fold_mask = valid[:, None] & is_member[None, :]
            step = n_groups * MEMBERS
            cos, sin = _turn(east_x_p, east_y_p, east_x, east_y, north_x_p, north_y_p, ORDER_0)
            slope_c = tl.load(fold_slope + where, mask=fold_mask, other=0.0)
            slope_s = tl.load(fold_slope + where + step, mask=fold_mask, other=0.0)
            fold_c0 += w[:, None] * (cos.to(dtype)[:, None] * slope_c + sin.to(dtype)[:, None] * slope_s)
            fold_s0 += w[:, None] * (cos.to(dtype)[:, None] * slope_s - sin.to(dtype)[:, None] * slope_c)
            if FOLDS > 1:
                cos, sin = _turn(east_x_p, east_y_p, east_x, east_y, north_x_p, north_y_p, ORDER_1)
                slope_c = tl.load(fold_slope + where + 2 * step, mask=fold_mask, other=0.0)
                slope_s = tl.load(fold_slope + where + 3 * step, mask=fold_mask, other=0.0)
                fold_c1 += w[:, None] * (cos.to(dtype)[:, None] * slope_c + sin.to(dtype)[:, None] * slope_s)
                fold_s1 += w[:, None] * (cos.to(dtype)[:, None] * slope_s - sin.to(dtype)[:, None] * slope_c)

    # Map the six Cartesian derivatives back to derivatives with respect to J_ee, J_nn and J_en.
    basis_0, basis_1, basis_2, _, _, _ = _entry_weights(east_x, east_y, north_x, north_y, north_z)
    out = (q64[:, None] * 3 * n_groups + group) * MEMBERS + m[None, :]
    out_mask = in_points[:, None] & is_member[None, :]
    step = n_groups * MEMBERS
    tl.store(grad_local + out, tl.sum(basis_0.to(dtype)[:, :, None] * accumulated, axis=1), mask=out_mask)
    tl.store(grad_local + out + step, tl.sum(basis_1.to(dtype)[:, :, None] * accumulated, axis=1), mask=out_mask)
    tl.store(grad_local + out + 2 * step, tl.sum(basis_2.to(dtype)[:, :, None] * accumulated, axis=1), mask=out_mask)
    if FOLDS > 0:
        out = (q64[:, None] * 2 * FOLDS * n_groups + group) * MEMBERS + m[None, :]
        tl.store(grad_folds + out, fold_c0, mask=out_mask)
        tl.store(grad_folds + out + step, fold_s0, mask=out_mask)
        if FOLDS > 1:
            tl.store(grad_folds + out + 2 * step, fold_c1, mask=out_mask)
            tl.store(grad_folds + out + 3 * step, fold_s1, mask=out_mask)


@triton.jit
def _fold_gradient_slope(
    grad_folds,
    p64,
    f,
    n_fields,
    mask,
    unit_east,
    unit_north,
    FOLDS: tl.constexpr,
    ORDER: tl.constexpr,
    K: tl.constexpr,
):
    """Differentiate harmonic K of order n with respect to the east and north components of g.

    Write P = r u^n, where r is the regularised gradient magnitude and u = (g_e + i g_n) / r.
    Then dP/dg_e = (1 - n) u_e u^n + n u^(n - 1) and dP/dg_n = (1 - n) u_n u^n + i n u^(n - 1).
    Both derivatives vanish at g = 0.
    """
    where = (p64[:, None] * 2 * FOLDS + 2 * K) * n_fields + f[None, :]
    slope_c = tl.load(grad_folds + where, mask=mask, other=0.0)
    slope_s = tl.load(grad_folds + where + n_fields, mask=mask, other=0.0)
    before_re, before_im = _power(unit_east, unit_north, ORDER - 2)
    # Form the two powers in the derivatives from the common factor u^(n - 2).
    lower_re = before_re * unit_east - before_im * unit_north
    lower_im = before_re * unit_north + before_im * unit_east
    full_re = lower_re * unit_east - lower_im * unit_north
    full_im = lower_re * unit_north + lower_im * unit_east
    east_re = (1 - ORDER) * unit_east * full_re + ORDER * lower_re
    east_im = (1 - ORDER) * unit_east * full_im + ORDER * lower_im
    north_re = (1 - ORDER) * unit_north * full_re - ORDER * lower_im
    north_im = (1 - ORDER) * unit_north * full_im + ORDER * lower_re
    return slope_c * east_re + slope_s * east_im, slope_c * north_re + slope_s * north_im


@triton.jit
def _fit_backward(
    x,  # [point, field], members only
    grad_local,  # [point, 3, field]
    grad_folds,  # [point, 2 * FOLDS, field], one pair of derivatives per active harmonic
    difference_index,  # [point, NEIGHBOURS], -1 for empty slots
    geometry,  # [point, _GEOMETRY], float64
    typical_length,  # [1], float64
    constants,  # [6], see _constants
    grad_x,  # [point, field], initialised to zero for atomic accumulation
    n_points,
    n_fields,
    NEIGHBOURS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_F: tl.constexpr,
    FOLDS: tl.constexpr,
    ORDER_0: tl.constexpr,
    ORDER_1: tl.constexpr,
    SQUARED: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    in_points = p < n_points
    in_fields = f < n_fields
    mask = in_points[:, None] & in_fields[None, :]
    p64 = p.to(tl.int64)
    px, py, pz, east_x, east_y, north_x, north_y, north_z = _frame(geometry, p64, in_points)
    typical = tl.load(typical_length)
    x_p = tl.load(x + p64[:, None] * n_fields + f[None, :], mask=mask, other=0.0)
    dtype = x_p.dtype
    local_0 = tl.load(grad_local + (p64[:, None] * 3 + 0) * n_fields + f[None, :], mask=mask, other=0.0)
    local_1 = tl.load(grad_local + (p64[:, None] * 3 + 1) * n_fields + f[None, :], mask=mask, other=0.0)
    local_2 = tl.load(grad_local + (p64[:, None] * 3 + 2) * n_fields + f[None, :], mask=mask, other=0.0)

    # Rebuild the normal matrices. Their symmetry lets the backward pass use the same inverses
    # as the forward fits.
    g00 = tl.zeros([BLOCK_P], dtype=tl.float64)
    g11 = tl.zeros_like(g00)
    g22 = tl.zeros_like(g00)
    g01 = tl.zeros_like(g00)
    g02 = tl.zeros_like(g00)
    g12 = tl.zeros_like(g00)
    h00 = tl.zeros_like(g00)
    h01 = tl.zeros_like(g00)
    h11 = tl.zeros_like(g00)
    along_east = tl.zeros_like(x_p)
    along_north = tl.zeros_like(x_p)
    for n in tl.static_range(NEIGHBOURS):
        q = tl.load(difference_index + p64 * NEIGHBOURS + n, mask=in_points, other=-1)
        valid = in_points & (q >= 0)
        q64 = tl.where(valid, q, 0).to(tl.int64)
        d0, d1, d2, _, step_east, step_north = _design(
            geometry,
            px,
            py,
            pz,
            east_x,
            east_y,
            north_x,
            north_y,
            north_z,
            q64,
            valid,
            typical,
        )
        g00 += d0 * d0
        g11 += d1 * d1
        g22 += d2 * d2
        g01 += d0 * d1
        g02 += d0 * d2
        g12 += d1 * d2
        if FOLDS > 0:
            h00 += step_east * step_east
            h01 += step_east * step_north
            h11 += step_north * step_north
            x_q = tl.load(x + q64[:, None] * n_fields + f[None, :], mask=valid[:, None] & in_fields[None, :], other=0.0)
            along_east += step_east.to(dtype)[:, None] * (x_q - x_p)
            along_north += step_north.to(dtype)[:, None] * (x_q - x_p)
    i00, i11, i22, i01, i02, i12 = _inverse(g00, g11, g22, g01, g02, g12, in_points)
    h_0 = i00.to(dtype)[:, None] * local_0 + i01.to(dtype)[:, None] * local_1 + i02.to(dtype)[:, None] * local_2
    h_1 = i01.to(dtype)[:, None] * local_0 + i11.to(dtype)[:, None] * local_1 + i12.to(dtype)[:, None] * local_2
    h_2 = i02.to(dtype)[:, None] * local_0 + i12.to(dtype)[:, None] * local_1 + i22.to(dtype)[:, None] * local_2

    # Sum the harmonic contributions to dLoss/dg for the fitted gradient g.
    # With K = H^-1 and m = K (dLoss/dg), a step s contributes s^T m to the derivative
    # with respect to its signed field difference.
    m_e = tl.zeros_like(x_p)
    m_n = tl.zeros_like(x_p)
    if FOLDS > 0:
        k00, k01, k11 = _gradient_inverse(h00, h01, h11, in_points)
        gradient_east = k00.to(dtype)[:, None] * along_east + k01.to(dtype)[:, None] * along_north
        gradient_north = k01.to(dtype)[:, None] * along_east + k11.to(dtype)[:, None] * along_north
        size = tl.sqrt(gradient_east * gradient_east + gradient_north * gradient_north + tl.load(constants + 1))
        unit_east = gradient_east / size
        unit_north = gradient_north / size
        slope_east, slope_north = _fold_gradient_slope(
            grad_folds,
            p64,
            f,
            n_fields,
            mask,
            unit_east,
            unit_north,
            FOLDS,
            ORDER_0,
            0,
        )
        if FOLDS > 1:
            slope_east_1, slope_north_1 = _fold_gradient_slope(
                grad_folds,
                p64,
                f,
                n_fields,
                mask,
                unit_east,
                unit_north,
                FOLDS,
                ORDER_1,
                1,
            )
            slope_east += slope_east_1
            slope_north += slope_north_1
        m_e = k00.to(dtype)[:, None] * slope_east + k01.to(dtype)[:, None] * slope_north
        m_n = k01.to(dtype)[:, None] * slope_east + k11.to(dtype)[:, None] * slope_north

    # For dx = x_q - x_p, differentiate steepness using scale * sign(dx) for the absolute fit
    # and 2 * scale^2 * dx for the squared fit. Add the derivative at q and subtract it at p.
    own = tl.zeros_like(x_p)
    for n in tl.static_range(NEIGHBOURS):
        q = tl.load(difference_index + p64 * NEIGHBOURS + n, mask=in_points, other=-1)
        valid = in_points & (q >= 0)
        q64 = tl.where(valid, q, 0).to(tl.int64)
        d0, d1, d2, scale, step_east, step_north = _design(
            geometry,
            px,
            py,
            pz,
            east_x,
            east_y,
            north_x,
            north_y,
            north_z,
            q64,
            valid,
            typical,
        )
        neighbour_mask = valid[:, None] & in_fields[None, :]
        x_q = tl.load(x + q64[:, None] * n_fields + f[None, :], mask=neighbour_mask, other=0.0)
        weight = d0.to(dtype)[:, None] * h_0 + d1.to(dtype)[:, None] * h_1 + d2.to(dtype)[:, None] * h_2
        if SQUARED:
            passed = weight * (2.0 * scale * scale).to(dtype)[:, None] * (x_q - x_p)
        else:
            passed = weight * scale.to(dtype)[:, None] * _sign(x_q - x_p)
        if FOLDS > 0:
            passed += step_east.to(dtype)[:, None] * m_e + step_north.to(dtype)[:, None] * m_n
        own -= passed
        tl.atomic_add(grad_x + q64[:, None] * n_fields + f[None, :], passed, mask=neighbour_mask, sem="relaxed")
    tl.atomic_add(grad_x + p64[:, None] * n_fields + f[None, :], own, mask=mask, sem="relaxed")


def _field_block(n_fields: int) -> int:
    return min(64, triton.next_power_of_2(n_fields))


def _constants(loss, alpha: float, members: int, reference: torch.Tensor) -> torch.Tensor:
    """Pack the six kernel constants in the precision of ``reference``.

    The entries are the member pair coefficient, ``NORM_EPSILON``, the trace weight, two harmonic
    scales (zero for unused orders) and ``ROOT_FLOOR`` for the squared fit. Passing them in a tensor
    preserves float64 precision when Triton would pass floating point scalars as float32.
    """
    coefficient = alpha / (members * (members - 1)) + (1.0 - alpha) / members**2
    scales = [*loss.fold_scales, 0.0, 0.0][:2]
    return torch.tensor(
        [coefficient, NORM_EPSILON, loss.steepness_weight, *scales, ROOT_FLOOR],
        device=reference.device,
        dtype=reference.dtype,
    )


def _fold_settings(loss) -> dict[str, int]:
    """Return the active harmonic count and orders for compilation. Unused orders default to 2."""
    orders = [*loss.fold_orders, 2, 2]
    return {"FOLDS": len(loss.fold_orders), "ORDER_0": orders[0], "ORDER_1": orders[1]}


def _fold_buffer(n_points: int, width: int, *others: int, reference: torch.Tensor) -> torch.Tensor:
    """Allocate ``[point, width, ...]`` for harmonic pairs, or one placeholder element when width is zero."""
    if width == 0:
        return torch.empty(1, device=reference.device, dtype=reference.dtype)
    return torch.empty(n_points, width, *others, device=reference.device, dtype=reference.dtype)


def orientation_forward(
    loss,
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pointwise scores and save their derivatives for the backward pass.

    ``loss`` supplies the ``GraphOrientationScoreLoss`` geometry and settings. The ensemble ``pred``
    has shape ``[b, t, e, grid, v]`` with at least two members and ``target`` has shape ``[b, t, grid, v]``.
    ``alpha`` weights the fair score as in ``pointwise_energy_score``.

    Return scores of shape ``[b, t, v, grid]`` and derivatives of shape ``[grid, (b t v), e, component]``.
    Each member has three derivatives for the tensor and two per active harmonic.
    """
    batch, times, members, n_points, variables = pred.shape
    if members < 2:
        msg = "The energy score needs at least two members."
        raise ValueError(msg)
    dtype = pred.dtype
    fields = torch.cat(
        [einops.rearrange(pred, "b t e g v -> g (b t v) e"), einops.rearrange(target, "b t g v -> g (b t v) 1")],
        dim=-1,
    ).contiguous()
    n_groups = fields.shape[1]
    n_fields = n_groups * (members + 1)

    settings = _fold_settings(loss)
    parts = 2 * settings["FOLDS"]
    constants = _constants(loss, alpha, members, pred)
    full = torch.empty(n_points, 6, n_fields, device=pred.device, dtype=dtype)
    folds = _fold_buffer(n_points, parts, n_fields, reference=pred)
    block_f = _field_block(n_fields)
    _fit_forward[(triton.cdiv(n_points, _BLOCK_POINTS), triton.cdiv(n_fields, block_f))](
        fields,
        loss.difference_index,
        loss.geometry,
        loss.typical_length,
        full,
        folds,
        constants,
        n_points,
        n_fields,
        NEIGHBOURS=loss.difference_index.shape[1],
        BLOCK_P=_BLOCK_POINTS,
        BLOCK_F=block_f,
        SQUARED=loss.squared,
        **settings,
    )

    score = torch.empty(n_points, n_groups, device=pred.device, dtype=dtype)
    slope = torch.empty(n_points, n_groups, members, 3 + parts, device=pred.device, dtype=dtype)
    _average_forward[(triton.cdiv(n_points, _BLOCK_POINTS), n_groups)](
        full,
        folds,
        loss.pooling_index,
        loss.geometry,
        score,
        slope,
        n_points,
        n_groups,
        constants,
        ROW=loss.pooling_index.shape[1],
        MEMBERS=members,
        MEMBERS_P2=_members_padded(members + 1),
        BLOCK_P=_BLOCK_POINTS,
        COMPONENTS=3 + parts,
        SQUARED=loss.squared,
        **settings,
    )
    score = einops.rearrange(score, "g (b t v) -> b t v g", b=batch, t=times, v=variables)
    return score, slope


def orientation_backward(loss, pred: torch.Tensor, grad: torch.Tensor, slope: torch.Tensor) -> torch.Tensor:
    """Return the loss gradient with respect to ``pred``, of shape ``[b, t, e, grid, v]``.

    ``grad`` is the incoming score gradient in ``[b, t, grid, v]`` order. ``slope`` holds the
    derivatives from ``orientation_forward`` for the same chunk of variables.
    """
    batch, times, members, n_points, variables = pred.shape
    dtype = pred.dtype
    grad_points = einops.rearrange(grad.to(dtype), "b t g v -> g (b t v)").contiguous()
    n_groups = grad_points.shape[1]

    settings = _fold_settings(loss)
    parts = 2 * settings["FOLDS"]
    constants = _constants(loss, 1.0 if loss.fair else 0.0, members, pred)
    grid = (triton.cdiv(n_points, _BLOCK_POINTS), n_groups)
    averaged_slope = torch.empty(n_points, 6, n_groups, members, device=pred.device, dtype=dtype)
    fold_slope = _fold_buffer(n_points, parts, n_groups, members, reference=pred)
    _average_slope[grid](
        grad_points,
        slope,
        loss.geometry,
        averaged_slope,
        fold_slope,
        n_points,
        n_groups,
        constants,
        MEMBERS=members,
        MEMBERS_P2=_members_padded(members),
        BLOCK_P=_BLOCK_POINTS,
        FOLDS=settings["FOLDS"],
        COMPONENTS=3 + parts,
        SQUARED=loss.squared,
    )
    grad_local = torch.empty(n_points, 3, n_groups, members, device=pred.device, dtype=dtype)
    grad_folds = _fold_buffer(n_points, parts, n_groups, members, reference=pred)
    _average_backward[grid](
        averaged_slope,
        fold_slope,
        loss.reverse_start,
        loss.reverse_pooling,
        loss.geometry,
        grad_local,
        grad_folds,
        n_points,
        n_groups,
        MEMBERS=members,
        MEMBERS_P2=_members_padded(members),
        BLOCK_P=_BLOCK_POINTS,
        **settings,
    )
    del averaged_slope, fold_slope

    x = einops.rearrange(pred, "b t e g v -> g (b t v) e").contiguous()
    n_fields = n_groups * members
    grad_x = torch.zeros_like(x)
    block_f = _field_block(n_fields)
    _fit_backward[(triton.cdiv(n_points, _BLOCK_POINTS), triton.cdiv(n_fields, block_f))](
        x,
        grad_local,
        grad_folds,
        loss.difference_index,
        loss.geometry,
        loss.typical_length,
        constants,
        grad_x,
        n_points,
        n_fields,
        NEIGHBOURS=loss.difference_index.shape[1],
        BLOCK_P=_BLOCK_POINTS,
        BLOCK_F=block_f,
        SQUARED=loss.squared,
        **settings,
    )
    return einops.rearrange(grad_x, "g (b t v) e -> b t e g v", b=batch, t=times, v=variables)
