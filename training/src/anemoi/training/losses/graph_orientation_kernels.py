# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# Triton kernels take untyped pointers and name their compile-time constants in capitals.
# ruff: noqa: ANN001, ANN202, N803

"""Triton kernels for the graph orientation score, forward and backward.

The fields of a chunk are laid out point by point, ``[point, group, member]``, where a group is one (batch, time,
variable) and, in the forward pass, the truth is the last member. Each program handles a block of points, and
the fields sit side by side in a second axis. The kernels keep only the neighbour lists and the geometry table
of ``GraphOrientationScoreLoss``; the fit, the local east and north directions and the averaging weights are
worked out from the positions of the points as they go, in float64. The kernels are:

1. ``_fit_forward``: for each point, the least-squares fit of the steepness towards its difference neighbours,
   written in three dimensions as the six entries of a symmetric matrix. The fit solves the 3 x 3 normal
   equations of the point, built in the same pass over its neighbours as the differences.
2. ``_average_forward``: for each point, the weighted average of those entries over its pooling neighbours, read
   off as the vector of the score, and the energy score of the members' vectors against the truth's with its slope
   with respect to each member's vector. Nothing between the average and the score is written out.
3. ``_average_slope``: for each point, the slope with respect to its six averaged entries.
4. ``_average_backward``: for each point, the slope with respect to its own six entries, gathered from every point
   whose average it is part of (a reverse list of the pooling neighbours), read back to its three fitted numbers.
5. ``_fit_backward``: for each point, the slope with respect to the three fitted numbers, taken back through the
   normal equations to its differences, and added into its own value and its neighbours' values.

With ``steepness_fit: squared``, kernel 1 fits the squared steepnesses, and kernel 2 replaces the averaged matrix by
its square root before the score; it then keeps the slope of the score with respect to the averaged numbers that go
into the square root, so kernel 3 reads them as they are. Kernel 5 takes the slope of a squared steepness back to
the difference.

With ``fold_weights``, each kernel also handles up to two n-fold parts. Kernel 1 fits the local gradient g to the
plain differences, in the same pass, and writes |g| (cos n a, sin n a) for each order n; kernel 2 averages these
parts, each turned into the averaging point's east and north directions, and scores them with the rest of the
vector; kernels 3 to 5 take the slope back the same way. The turn needs no angles: its cosine and sine are the
averaged point's east direction measured along the averaging point's east and north directions, and the turn by n
times the angle is their complex power. Without n-fold parts none of this is compiled in.

Kernel 5 adds into places that other programs add into as well, so the order of those sums, and the last bits of
the gradients, can change from run to run. Every other sum is taken by one program in a fixed order. Loads and
sums of fields use their precision, float32 or float64.
"""

import einops
import torch
import triton
import triton.language as tl

from anemoi.training.losses.energy_score import NORM_EPSILON
from anemoi.training.losses.graph_orientation_score import ROOT_FLOOR

_BLOCK_POINTS = 32
# Columns of the geometry table: position (3), east direction x and y (2), inverse squared reach, inverse sum.
_GEOMETRY = tl.constexpr(7)


def _members_padded(members: int) -> int:
    """Size of a member axis in the kernels: a power of two, at least 4.

    Member axes of length 2 in three-dimensional blocks gave wrong sums in an earlier kernel (Triton 3.5.1), so
    the axis is padded to at least 4, with the extra entries masked.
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
    """Position, east direction (whose z part is 0) and north direction, the position crossed with east."""
    x, y, z = _position(geometry, p, mask)
    east_x = tl.load(geometry + p * _GEOMETRY + 3, mask=mask, other=0.0)
    east_y = tl.load(geometry + p * _GEOMETRY + 4, mask=mask, other=0.0)
    return x, y, z, east_x, east_y, -z * east_y, z * east_x, x * east_y - y * east_x


@triton.jit
def _design(geometry, x, y, z, east_x, east_y, north_x, north_y, north_z, q, valid, typical_length):
    """Fit row, factor 1 / distance and step towards neighbour q.

    The fit row is (u_e^2, u_n^2, 2 u_e u_n) for the unit direction u towards q, and the step is given by its east and
    north parts. All are 0 where ``valid`` is False.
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
    """(re + i im) to an even power ORDER of at least 2, multiplied out."""
    square_re = re * re - im * im
    square_im = 2.0 * re * im
    out_re = square_re
    out_im = square_im
    for _ in tl.static_range(ORDER // 2 - 1):
        out_re, out_im = out_re * square_re - out_im * square_im, out_re * square_im + out_im * square_re
    return out_re, out_im


@triton.jit
def _turn(east_x, east_y, east_x_there, east_y_there, north_x, north_y, ORDER: tl.constexpr):
    """Cosine and sine of ORDER times the turn from this point's east direction to the east direction ``there``.

    The turn is measured in this point's tangent plane; east directions have no z part.
    """
    along_east = east_x_there * east_x + east_y_there * east_y
    along_north = east_x_there * north_x + east_y_there * north_y
    length = tl.sqrt(along_east * along_east + along_north * along_north)
    # Empty slots load zeros; they get no turn rather than 0 / 0, and their weight is 0 anyway.
    inverse = tl.where(length > 0.0, 1.0 / length, 0.0)
    return _power(along_east * inverse, along_north * inverse, ORDER)


@triton.jit
def _gradient_inverse(h00, h01, h11, mask):
    """Inverse of the symmetric 2 x 2 normal matrices of the gradient fit, as (k00, k01, k11); 0 outside ``mask``."""
    determinant = h00 * h11 - h01 * h01
    scale = tl.where(mask, 1.0 / tl.where(mask, determinant, 1.0), 0.0)
    return h11 * scale, -h01 * scale, h00 * scale


@triton.jit
def _inverse(g00, g11, g22, g01, g02, g12, mask):
    """Inverse of the symmetric 3 x 3 matrices with these entries, as the same six entries; 0 outside ``mask``."""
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
    """``[point, entry]`` array with x, y or z of each point, for coordinate index i of each entry."""
    return tl.where(i[None, :] == 0, x[:, None], tl.where(i[None, :] == 1, y[:, None], z[:, None]))


@triton.jit
def _entry_weights(east_x, east_y, north_x, north_y, north_z):
    """Weights ``[point, entry]`` over the six distinct entries (a, b) of a symmetric 3 x 3 matrix M.

    The entries are (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), padded to 8 with zeros. ``basis_*`` give M
    from (J_ee, J_nn, J_en): M = J_ee e e^T + J_nn n n^T + J_en (e n^T + n e^T). ``vector_*`` read J_ee - J_nn,
    2 J_en and the total steepness J_ee + J_nn back from the entries, counting each off-diagonal entry twice.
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
    """Weight of neighbour q in the average of the point at (x, y, z); 0 where ``valid`` is False."""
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
    folds,  # [point, 2 FOLDS, field]: (c, s) of each n-fold part; unused without them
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
    # Normal equations of the gradient fit, sum of s s^T over the steps s to the neighbours, and sum of s times the
    # plain difference.
    h00 = tl.zeros([BLOCK_P], dtype=tl.float64)
    h01 = tl.zeros_like(h00)
    h11 = tl.zeros_like(h00)
    along_east = tl.zeros_like(x_p)
    along_north = tl.zeros_like(x_p)

    # Normal equations of the fit, G = sum of d d^T over the fit rows d, and the right-hand sides sum of d s.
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
    full,  # [point, 6, group, member + 1], the truth last
    folds,  # [point, 2 FOLDS, group, member + 1]; unused without n-fold parts
    pooling_index,  # [point, ROW], -1 for empty slots
    geometry,  # [point, _GEOMETRY], float64
    score,  # [point, group]
    slope,  # [point, group, member, COMPONENTS]
    n_points,
    n_groups,
    constants,  # [6], see _constants
    ROW: tl.constexpr,
    MEMBERS: tl.constexpr,
    MEMBERS_P2: tl.constexpr,  # padded size of member + truth
    BLOCK_P: tl.constexpr,
    FOLDS: tl.constexpr,
    ORDER_0: tl.constexpr,
    ORDER_1: tl.constexpr,
    COMPONENTS: tl.constexpr,  # 3 + 2 FOLDS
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

    # Weighted average of the six entries over the pooling neighbours, [point, entry, member], and of the n-fold
    # parts, each turned into this point's directions first, [point, member].
    averaged = tl.zeros([BLOCK_P, 8, MEMBERS_P2], dtype=dtype)
    fold_c0 = tl.zeros([BLOCK_P, MEMBERS_P2], dtype=dtype)
    fold_s0 = tl.zeros_like(fold_c0)
    fold_c1 = tl.zeros_like(fold_c0)
    fold_s1 = tl.zeros_like(fold_c0)
    # Each order's scale goes onto the weights inside the sums, as the steepness weight below: with Triton 3.5.1,
    # scaling the sums afterwards gave slopes off by about 1e-8 in float64, though the score was right.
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

    # Vectors (J_ee - J_nn, 2 J_en, weighted J_ee + J_nn) of the members and the truth, [point, member].
    _, _, _, weights_0, weights_1, weights_2 = _entry_weights(east_x, east_y, north_x, north_y, north_z)
    v_0 = tl.sum(weights_0.to(dtype)[:, :, None] * averaged, axis=1)
    v_1 = tl.sum(weights_1.to(dtype)[:, :, None] * averaged, axis=1)
    if SQUARED:
        # The averages are (a, b, t) = (Q_ee - Q_nn, 2 Q_en, Q_ee + Q_nn) of the squared fit, and the vector is that
        # of the square root of Q with its eigenvalues below 0 set to 0, see GraphOrientationScoreLoss.square_root.
        root_floor = tl.load(constants + 5)
        a = v_0
        b = v_1
        trace = tl.sum(weights_2.to(dtype)[:, :, None] * averaged, axis=1)
        spread = tl.sqrt(a * a + b * b + norm_epsilon)
        rises = trace + spread >= 0.0
        both_rise = trace - spread >= 0.0
        larger = tl.where(rises, 0.5 * (trace + spread), 0.0)
        smaller = tl.where(both_rise, 0.5 * (trace - spread), 0.0)
        eigenvalue_sum = larger + smaller
        floor_squared = root_floor * root_floor
        root = tl.sqrt(larger * smaller + floor_squared * eigenvalue_sum * eigenvalue_sum + norm_epsilon)
        s = tl.sqrt(eigenvalue_sum + 2.0 * root + norm_epsilon)
        strength = (larger - smaller) / (s * spread)
        v_0 = strength * a
        v_1 = strength * b
        v_2 = steepness_weight * s
    else:
        # The weight goes onto the entry weights before the sum: with Triton 3.5.1, scaling the sum itself gave
        # slopes of this component that were off by about 1e-6 in float64, though the score was right.
        v_2 = tl.sum((steepness_weight * weights_2.to(dtype))[:, :, None] * averaged, axis=1)
    is_truth = (m == MEMBERS)[None, :]
    t_0 = tl.sum(tl.where(is_truth, v_0, 0.0), axis=1)
    t_1 = tl.sum(tl.where(is_truth, v_1, 0.0), axis=1)
    t_2 = tl.sum(tl.where(is_truth, v_2, 0.0), axis=1)

    # Energy score and its slope with respect to each member's vector.
    d_0 = v_0 - t_0[:, None]
    d_1 = v_1 - t_1[:, None]
    d_2 = v_2 - t_2[:, None]
    squared = d_0 * d_0 + d_1 * d_1 + d_2 * d_2
    pair_0 = v_0[:, :, None] - v_0[:, None, :]
    pair_1 = v_1[:, :, None] - v_1[:, None, :]
    pair_2 = v_2[:, :, None] - v_2[:, None, :]
    pair_squared = pair_0 * pair_0 + pair_1 * pair_1 + pair_2 * pair_2
    # The n-fold parts of the vectors: the turned averages, already times each order's scale.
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
    # Pairs of two different members. A member paired with itself is left out of the slopes: its difference is 0
    # in exact arithmetic, but the compiled kernel may work a member's vector out twice with rounding that differs in
    # the last bit, and such a difference divided by the tiny length it gives is not small.
    both = (is_member[:, None] & is_member[None, :] & (m[:, None] != m[None, :]))[None, :, :]
    slope_0 -= coefficient * tl.sum(tl.where(both, pair_0 / distance, 0.0), axis=2)
    slope_1 -= coefficient * tl.sum(tl.where(both, pair_1 / distance, 0.0), axis=2)
    slope_2 -= coefficient * tl.sum(tl.where(both, pair_2 / distance, 0.0), axis=2)
    if SQUARED:
        # From the slopes with respect to the vector (share a / spread, share b / spread, w s), where share is the
        # difference of the two eigenvalues divided by s, to those with respect to (a, b, t): through the unit
        # direction (a, b) / spread, through share and s to the two eigenvalues, and from those to t and the spread.
        share = (larger - smaller) / s
        slope_m = (slope_0 * a + slope_1 * b) / spread
        slope_s = steepness_weight * slope_2 - slope_m * share / s
        # The slopes of s with respect to the larger and the smaller eigenvalue.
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
    grad,  # [point, group]: slope of the loss with respect to each point's score
    slope,  # [point, group, member, COMPONENTS]
    geometry,  # [point, _GEOMETRY], float64
    averaged_slope,  # [point, 6, group, member]
    fold_slope,  # [point, 2 FOLDS, group, member]: slope with respect to the turned averages; unused without them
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

    # Slope with respect to the six averaged entries, divided by the sum of the averaging weights so that the
    # backward kernel needs only the weights before normalising.
    inverse_total = tl.load(geometry + p64 * _GEOMETRY + 6, mask=in_points, other=0.0)
    g = tl.load(grad + p64 * n_groups + group, mask=in_points, other=0.0) * inverse_total.to(dtype)
    where = ((p64[:, None] * n_groups + group) * MEMBERS + m[None, :]) * COMPONENTS
    member_mask = in_points[:, None] & is_member[None, :]
    g_0 = g[:, None] * tl.load(slope + where, mask=member_mask, other=0.0)
    g_1 = g[:, None] * tl.load(slope + where + 1, mask=member_mask, other=0.0)
    # The squared fit keeps the slope with respect to the total steepness itself, the weight already applied.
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
    fold_slope,  # [point, 2 FOLDS, group, member], from _average_slope; unused without n-fold parts
    reverse_start,  # [point + 1]: where each point's list of the points that average over it starts
    reverse_pooling,  # [entries]: those points
    geometry,  # [point, _GEOMETRY], float64
    grad_local,  # [point, 3, group, member]
    grad_folds,  # [point, 2 FOLDS, group, member]: slope with respect to this point's n-fold parts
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

    # Slope with respect to this point's six entries, gathered from every point p that averages over it, and with
    # respect to its n-fold parts, turned back from each p's directions.
    accumulated = tl.zeros([BLOCK_P, 8, MEMBERS_P2], dtype=dtype)
    fold_c0 = tl.zeros([BLOCK_P, MEMBERS_P2], dtype=dtype)
    fold_s0 = tl.zeros_like(fold_c0)
    fold_c1 = tl.zeros_like(fold_c0)
    fold_s1 = tl.zeros_like(fold_c0)
    for j in range(longest):
        valid = in_points & (j < count)
        p = tl.load(reverse_pooling + start + j, mask=valid, other=0).to(tl.int64)
        inverse_reach_squared = tl.load(geometry + p * _GEOMETRY + 5, mask=valid, other=0.0)
        # The weight before normalising; _average_slope has divided by the sum already.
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

    # Slope with respect to the three fitted numbers of this point.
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
    """Slope with respect to the gradient (east, north) from that with respect to the K-th n-fold part |g| u^n.

    With P = |g| u^n: dP/dg_e = (1 - n) u_e u^n + n u^(n - 1) and dP/dg_n = (1 - n) u_n u^n + i n u^(n - 1), both
    bounded where g is 0.
    """
    where = (p64[:, None] * 2 * FOLDS + 2 * K) * n_fields + f[None, :]
    slope_c = tl.load(grad_folds + where, mask=mask, other=0.0)
    slope_s = tl.load(grad_folds + where + n_fields, mask=mask, other=0.0)
    before_re, before_im = _power(unit_east, unit_north, ORDER - 2)
    # The powers n - 1 and n of u.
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
    grad_folds,  # [point, 2 FOLDS, field]; unused without n-fold parts
    difference_index,  # [point, NEIGHBOURS], -1 for empty slots
    geometry,  # [point, _GEOMETRY], float64
    typical_length,  # [1], float64
    constants,  # [6], see _constants
    grad_x,  # [point, field], zero on entry; the kernel adds into it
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

    # Through the normal equations: the fitted numbers are G^-1 times the right-hand sides, and G is symmetric.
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

    # Through the n-fold parts |g| u^n, u = g / |g|, to the gradient g, and through its fit, g = K times the sum of
    # the steps times the plain differences, with K the inverse normal matrix: slope (m_e, m_n) = K times the slope
    # with respect to g, which each step passes on to the difference towards its neighbour.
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

    # Each difference passes its slope to the neighbour's value and, with the opposite sign, to this one: that of
    # |x_q - x_p| scale is sign(x_q - x_p) scale, that of (x_q - x_p)^2 scale^2 is 2 (x_q - x_p) scale^2.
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
    """Numbers the kernels take from a tensor.

    They are the weight of the member pairs, the small term inside each length, the weight of the total steepness,
    the scales of the two n-fold parts (0 for parts that are left out) and the small term under the root of the
    determinant for the squared fit. Scalar arguments reach the kernels in float32, so these come in a tensor in the
    precision of ``reference``.
    """
    coefficient = alpha / (members * (members - 1)) + (1.0 - alpha) / members**2
    scales = [*loss.fold_scales, 0.0, 0.0][:2]
    return torch.tensor(
        [coefficient, NORM_EPSILON, loss.steepness_weight, *scales, ROOT_FLOOR],
        device=reference.device,
        dtype=reference.dtype,
    )


def _fold_settings(loss) -> dict[str, int]:
    """Number of n-fold parts and their orders, as compile-time constants (2 for an order that is not used)."""
    orders = [*loss.fold_orders, 2, 2]
    return {"FOLDS": len(loss.fold_orders), "ORDER_0": orders[0], "ORDER_1": orders[1]}


def _fold_buffer(n_points: int, width: int, *others: int, reference: torch.Tensor) -> torch.Tensor:
    """Buffer ``[point, width, ...]`` for the n-fold parts, or a single placeholder entry without them."""
    if width == 0:
        return torch.empty(1, device=reference.device, dtype=reference.dtype)
    return torch.empty(n_points, width, *others, device=reference.device, dtype=reference.dtype)


def orientation_forward(
    loss,
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores ``[b, t, v, grid]`` and slopes ``[grid, (b t v), e, component]`` of ensembles ``[b, t, e, grid, v]``.

    ``loss`` is a ``GraphOrientationScoreLoss``; ``target`` has shape ``[b, t, grid, v]``.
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
    """Slope with respect to ``pred`` ``[b, t, e, grid, v]`` from that with respect to the scores ``[b, t, grid, v]``.

    ``slope`` is the slope of each score with respect to the members' vectors, from ``orientation_forward``.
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
