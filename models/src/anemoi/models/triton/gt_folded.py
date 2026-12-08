# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Graph transformer attention with the edge projection worked out per node.

The graph transformer adds an edge embedding ``e = W a + b`` to the key and the value of
every edge, where ``a`` holds the few raw attributes of the edge (D numbers) and ``W``, ``b``
project them to the channels of each head. The projection is linear, so per head:

    score:  q . (k + W a + b)          = q . k + (W^T q) . a + q . b
    output: sum_j alpha_j (v_j + W a_j + b) = sum_j alpha_j v_j + [W b] (sum_j alpha_j [a_j 1])

The term ``q . b`` is the same for every neighbour of a node, so the softmax removes it. Inside
the kernels every edge carries one more attribute that is always 1, so the attention-weighted
average of the attributes ends in the sum of the weights: 1 for a node with edges and 0 for a node
without. Applying ``[W b]`` to that average per node, outside the kernels, adds the bias exactly
where the plain kernel would.

The forward kernel works out ``W^T q`` once per destination node. Per edge, the forward and
backward passes read and write D numbers, where the plain kernel in
:mod:`anemoi.models.triton.gt` reads and writes heads x channels.

The kernels can also apply the layer norms of the queries and keys (the graph transformer's
``qk_norm``) to each head's channels as they load them. A first kernel works out the mean and
spread of every node's query and key heads; the attention kernels apply them while loading, so
the normalised queries and keys never go to memory.

The results equal those of the plain kernel fed with ``W a + b`` up to rounding.
"""

from typing import Optional

import torch
from torch import Tensor
from torch import nn

from anemoi.models.triton.gt import build_masks_and_offsets
from anemoi.models.triton.gt import tl
from anemoi.models.triton.gt import triton

# Launch settings, the same on every GPU. They only change how the work is split up, so results are
# correct everywhere, but the speed was measured on an A100 only; other GPUs (H100, GH200) may run
# faster with other values. They are fixed numbers on purpose: the warp count changes the order in
# which sums inside a program are added up, so a choice made by timing at run time could differ
# between runs or ranks and change the results in the last bits.

# Warps per program of the forward, backward destination-pass and backward source-pass kernels,
# the fastest on an A100 for processor, encoder and decoder graphs with 16 heads of 64 channels.
FWD_WARPS = 2
BWD_DST_WARPS = 1
BWD_SRC_WARPS = 1

# Destination nodes per program, and per step within a program, when adding up the gradient of W
# through W^T q. Not tuned: this kernel takes a small share of the backward time.
WEIGHT_GRAD_NODES = 256
WEIGHT_GRAD_ROWS = 32


@triton.jit
def _tile_layout(H: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
    """Masks and offsets of the per-head tiles.

    Channel tiles are ``H_pad x C_pad``. ``W^T q`` (D columns) and the weighted attribute average
    (D + 1 columns) share tiles of ``H_pad x A_pad``, A_pad being D + 1 rounded up to a power of 2.
    Also returns a 2D mask of the real heads and channels, the channel numbers and the column
    numbers of one edge's attribute row.
    """
    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)
    _, H_D_mask, H_D_off = build_masks_and_offsets(H, D, H_pad, A_pad)
    _, H_DA_mask, H_DA_off = build_masks_and_offsets(H, D + 1, H_pad, A_pad)
    channels = tl.arange(0, C_pad)
    valid = (tl.arange(0, H_pad)[:, None] < H) & (channels[None, :] < C)
    cols = tl.arange(0, A_pad)
    return H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, valid, channels, cols


@triton.jit
def _load_edge_attributes(A_ptr, e_idx, cols, D: tl.constexpr):
    """One edge's raw attributes followed by a constant 1, padded with zeros, as a [1, A_pad] row."""
    a = tl.load(A_ptr + e_idx * D + cols, mask=cols < D, other=0.0).to(tl.float32)
    return tl.where(cols == D, 1.0, a)[None, :]


@triton.jit
def _load_norm(G_ptr, B_ptr, channels, C: tl.constexpr):
    """Scale and shift of a layer norm over the channels of a head, as [1, C_pad] rows."""
    gamma = tl.load(G_ptr + channels, mask=channels < C, other=0.0).to(tl.float32)
    beta = tl.load(B_ptr + channels, mask=channels < C, other=0.0).to(tl.float32)
    return gamma[None, :], beta[None, :]


@triton.jit
def _load_stats(STATS_ptr, node, H: tl.constexpr, H_mask):
    """Mean and 1 / spread of each head of one node, from a [N, H, 2] table."""
    H_pad: tl.constexpr = triton.next_power_of_2(H)
    off = (node * H + tl.arange(0, H_pad)) * 2
    mean = tl.load(STATS_ptr + off, mask=H_mask, other=0.0)
    rstd = tl.load(STATS_ptr + off + 1, mask=H_mask, other=0.0)
    return mean, rstd


@triton.jit
def _layer_norm(x, mean, rstd, gamma, beta, valid):
    """Layer norm of each head's channels from known statistics; returns the result and the normalised values."""
    x_hat = tl.where(valid, (x - mean[:, None]) * rstd[:, None], 0.0)
    return tl.where(valid, x_hat * gamma + beta, 0.0), x_hat


@triton.jit
def _head_norm_stats(
    X_ptr,  # [N, H, C]
    STATS_ptr,  # [N, H, 2], written: mean and 1 / spread of each head's channels
    N,
    eps,
    H: tl.constexpr,
    C: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    node = tl.program_id(0).to(tl.int64)
    if node >= N:
        return
    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)
    valid = (tl.arange(0, H_pad)[:, None] < H) & (tl.arange(0, C_pad)[None, :] < C)

    x = tl.load(X_ptr + node * H * C + H_C_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    mean = tl.sum(x, axis=-1) / C
    centred = tl.where(valid, x - mean[:, None], 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(centred * centred, axis=-1) / C + eps)
    off = (node * H + tl.arange(0, H_pad)) * 2
    tl.store(STATS_ptr + off, mean, mask=H_mask)
    tl.store(STATS_ptr + off + 1, rstd, mask=H_mask)


@triton.jit
def _layer_norm_backward(dy, x_hat, rstd, gamma, valid, C: tl.constexpr):
    """Gradient of a layer norm's input, and of its scale and shift summed over the heads."""
    g = tl.where(valid, dy * gamma, 0.0)
    mean_g = tl.sum(g, axis=-1) / C
    mean_gx = tl.sum(g * x_hat, axis=-1) / C
    dx = tl.where(valid, (g - mean_g[:, None] - x_hat * mean_gx[:, None]) * rstd[:, None], 0.0)
    d_gamma = tl.sum(dy * x_hat, axis=0)
    d_beta = tl.sum(tl.where(valid, dy, 0.0), axis=0)
    return dx, d_gamma, d_beta


@triton.jit
def _gt_folded_fwd(
    Q_ptr,  # [N_dst, H, C], before the query norm
    K_ptr,  # [N_src, H, C], before the key norm
    V_ptr,  # [N_src, H, C]
    A_ptr,  # [M, D], raw edge attributes in destination order
    WT_ptr,  # [D, H, C], edge projection weight
    QG_ptr,  # [C], query norm scale
    QB_ptr,  # [C], query norm shift
    KG_ptr,  # [C], key norm scale
    KB_ptr,  # [C], key norm shift
    Q_STATS_ptr,  # [N_dst, H, 2], mean and 1 / spread of each query head
    K_STATS_ptr,  # [N_src, H, 2], mean and 1 / spread of each key head
    M_ptr,  # [N_dst, H], log-sum-exp of the scores, for the backward pass
    QT_ptr,  # [N_dst, H, D], written: W^T q per head, for the backward pass
    ROW_ptr,  # [M], source node of each edge
    COLPTR_ptr,  # [N_dst + 1]
    OUT_ptr,  # [N_dst, H, C]
    OUT_A_ptr,  # [N_dst, H, D + 1], attention-weighted average of the edge attributes and of 1
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    NORM_Q: tl.constexpr,
    NORM_K: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    dst_idx = tl.program_id(0).to(tl.int64)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, valid, channels, cols = _tile_layout(H, C, D)

    dst_c = dst_idx * H * C + H_C_off
    dst_da = dst_idx * H * (D + 1) + H_DA_off
    m_off = dst_idx * H + tl.arange(0, H_pad)

    q = tl.load(Q_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    if NORM_Q:
        q_gamma, q_beta = _load_norm(QG_ptr, QB_ptr, channels, C)
        q_mean, q_rstd = _load_stats(Q_STATS_ptr, dst_idx, H, H_mask)
        q, _ = _layer_norm(q, q_mean, q_rstd, q_gamma, q_beta, valid)

    # W^T q, one edge attribute at a time.
    qt = tl.zeros((H_pad, A_pad), dtype=tl.float32)
    for d in tl.static_range(D):
        w = tl.load(WT_ptr + d * H * C + H_C_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        qt += tl.where(cols[None, :] == d, tl.sum(q * w, axis=-1)[:, None], 0.0)
    tl.store(QT_ptr + dst_idx * H * D + H_D_off, qt.reshape(H_pad * A_pad).to(QT_ptr.dtype.element_ty), mask=H_D_mask)

    neigh_start = tl.load(COLPTR_ptr + dst_idx)
    neigh_end = tl.load(COLPTR_ptr + dst_idx + 1)

    if neigh_end == neigh_start:
        tl.store(M_ptr + m_off, tl.zeros((H_pad,), dtype=tl.float32), mask=H_mask)
        tl.store(OUT_ptr + dst_c, tl.zeros((H_pad * C_pad,), dtype=tl.float32), mask=H_C_mask)
        tl.store(OUT_A_ptr + dst_da, tl.zeros((H_pad * A_pad,), dtype=tl.float32), mask=H_DA_mask)
        return

    if NORM_K:
        k_gamma, k_beta = _load_norm(KG_ptr, KB_ptr, channels, C)

    acc = tl.zeros((H_pad, C_pad), dtype=tl.float32)  # weighted sum of values, divided by l_i at the end
    acc_a = tl.zeros((H_pad, A_pad), dtype=tl.float32)  # weighted sum of edge attributes and of 1
    l_i = tl.zeros((H_pad,), dtype=tl.float32)  # sum of attention weights
    m_i = tl.full((H_pad,), value=-float("inf"), dtype=tl.float32)  # running maximum score
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))

    for e_idx in range(neigh_start, neigh_end):
        src_idx = tl.load(ROW_ptr + e_idx)
        src_c = src_idx * H * C + H_C_off
        k = tl.load(K_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        if NORM_K:
            k_mean, k_rstd = _load_stats(K_STATS_ptr, src_idx, H, H_mask)
            k, _ = _layer_norm(k, k_mean, k_rstd, k_gamma, k_beta, valid)
        v = tl.load(V_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        a = _load_edge_attributes(A_ptr, e_idx, cols, D)

        # qt is zero in the column of the constant 1, so that column leaves the score alone.
        s = (tl.sum(q * k, axis=-1) + tl.sum(qt * a, axis=-1)) * qk_scale  # [H]

        m_ij = tl.maximum(m_i, s)
        alpha = tl.exp(s - m_ij)
        correction = tl.exp(m_i - m_ij)

        acc = acc * correction[:, None] + alpha[:, None] * v
        acc_a = acc_a * correction[:, None] + alpha[:, None] * a
        l_i = l_i * correction + alpha
        m_i = m_ij

    acc = acc / l_i[:, None]
    acc_a = acc_a / l_i[:, None]
    tl.store(OUT_ptr + dst_c, acc.reshape(H_pad * C_pad), mask=H_C_mask)
    tl.store(OUT_A_ptr + dst_da, acc_a.reshape(H_pad * A_pad), mask=H_DA_mask)
    tl.store(M_ptr + m_off, m_i + tl.log(l_i), mask=H_mask)


@triton.jit
def _gt_folded_bwd_dst_pass(
    Q_ptr,
    K_ptr,
    V_ptr,
    A_ptr,
    WT_ptr,
    QG_ptr,
    QB_ptr,
    KG_ptr,
    KB_ptr,
    Q_STATS_ptr,
    K_STATS_ptr,
    QT_ptr,  # W^T q from the forward pass
    OUT_ptr,  # float32 output of the forward pass
    OUT_A_ptr,  # float32 weighted average of the edge attributes and of 1
    M_ptr,  # log-sum-exp of the scores
    ROW_ptr,
    COLPTR_ptr,
    D_OUT_ptr,  # [N_dst, H, C]
    D_OUT_A_ptr,  # [N_dst, H, D + 1]
    D_Q_ptr,  # [N_dst, H, C], written: gradient of the query before its norm
    D_QT_ptr,  # [N_dst, H, D], written: gradient of W^T q
    D_QG_ptr,  # [N_dst, C], written: this node's share of the query norm scale gradient
    D_QB_ptr,  # [N_dst, C], written: this node's share of the query norm shift gradient
    D_A_ptr,  # [M, D], written
    DELTA_ptr,  # [N_dst, H], written: <d_out, out> over values and edge attributes
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    NORM_Q: tl.constexpr,
    NORM_K: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    dst_idx = tl.program_id(0).to(tl.int64)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, valid, channels, cols = _tile_layout(H, C, D)

    dst_c = dst_idx * H * C + H_C_off
    dst_d = dst_idx * H * D + H_D_off
    dst_da = dst_idx * H * (D + 1) + H_DA_off
    m_off = dst_idx * H + tl.arange(0, H_pad)

    neigh_start = tl.load(COLPTR_ptr + dst_idx)
    neigh_end = tl.load(COLPTR_ptr + dst_idx + 1)

    if neigh_end == neigh_start:
        tl.store(DELTA_ptr + m_off, tl.zeros((H_pad,), dtype=tl.float32), mask=H_mask)
        zeros_c = tl.zeros((H_pad * C_pad,), dtype=tl.float32)
        tl.store(D_Q_ptr + dst_c, zeros_c.to(D_Q_ptr.dtype.element_ty), mask=H_C_mask)
        zeros_a = tl.zeros((H_pad * A_pad,), dtype=tl.float32)
        tl.store(D_QT_ptr + dst_d, zeros_a.to(D_QT_ptr.dtype.element_ty), mask=H_D_mask)
        if NORM_Q:
            zeros = tl.zeros((C_pad,), dtype=tl.float32)
            tl.store(D_QG_ptr + dst_idx * C + channels, zeros, mask=channels < C)
            tl.store(D_QB_ptr + dst_idx * C + channels, zeros, mask=channels < C)
        return

    d_out = tl.load(D_OUT_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    d_out_a = tl.load(D_OUT_A_ptr + dst_da, mask=H_DA_mask, other=0.0).to(tl.float32).reshape((H_pad, A_pad))
    out = tl.load(OUT_ptr + dst_c, mask=H_C_mask, other=0.0).reshape((H_pad, C_pad))
    out_a = tl.load(OUT_A_ptr + dst_da, mask=H_DA_mask, other=0.0).reshape((H_pad, A_pad))
    delta = tl.sum(d_out * out, axis=-1) + tl.sum(d_out_a * out_a, axis=-1)  # [H]

    q = tl.load(Q_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    if NORM_Q:
        q_gamma, q_beta = _load_norm(QG_ptr, QB_ptr, channels, C)
        q_mean, q_rstd = _load_stats(Q_STATS_ptr, dst_idx, H, H_mask)
        q, q_hat = _layer_norm(q, q_mean, q_rstd, q_gamma, q_beta, valid)
    if NORM_K:
        k_gamma, k_beta = _load_norm(KG_ptr, KB_ptr, channels, C)
    qt = tl.load(QT_ptr + dst_d, mask=H_D_mask, other=0.0).to(tl.float32).reshape((H_pad, A_pad))
    m = tl.load(M_ptr + m_off, mask=H_mask, other=0.0)

    dq = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    dqt = tl.zeros((H_pad, A_pad), dtype=tl.float32)
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))

    for e_idx in range(neigh_start, neigh_end):
        src_idx = tl.load(ROW_ptr + e_idx)
        src_c = src_idx * H * C + H_C_off
        k = tl.load(K_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        if NORM_K:
            k_mean, k_rstd = _load_stats(K_STATS_ptr, src_idx, H, H_mask)
            k, _ = _layer_norm(k, k_mean, k_rstd, k_gamma, k_beta, valid)
        v = tl.load(V_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        a = _load_edge_attributes(A_ptr, e_idx, cols, D)

        s = (tl.sum(q * k, axis=-1) + tl.sum(qt * a, axis=-1)) * qk_scale
        alpha = tl.exp(s - m)
        d_alpha = tl.sum(d_out * v, axis=-1) + tl.sum(d_out_a * a, axis=-1)
        d_s = alpha * (d_alpha - delta) * qk_scale  # gradient of the unscaled score, [H]

        dq += d_s[:, None] * k
        dqt += d_s[:, None] * a

        # Each edge has one destination, so its gradient is complete here; padded heads add zero,
        # and the column of the constant 1 is left out when storing.
        d_a = tl.sum(d_s[:, None] * qt + alpha[:, None] * d_out_a, axis=0)  # [A_pad]
        tl.store(D_A_ptr + e_idx * D + cols, d_a.to(D_A_ptr.dtype.element_ty), mask=cols < D)

    # The query also reaches the scores through W^T q.
    for d in tl.static_range(D):
        w = tl.load(WT_ptr + d * H * C + H_C_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        dq += tl.sum(tl.where(cols[None, :] == d, dqt, 0.0), axis=-1)[:, None] * w

    if NORM_Q:
        dq, d_gamma, d_beta = _layer_norm_backward(dq, q_hat, q_rstd, q_gamma, valid, C)
        tl.store(D_QG_ptr + dst_idx * C + channels, d_gamma, mask=channels < C)
        tl.store(D_QB_ptr + dst_idx * C + channels, d_beta, mask=channels < C)

    tl.store(DELTA_ptr + m_off, delta, mask=H_mask)
    tl.store(D_Q_ptr + dst_c, dq.reshape(H_pad * C_pad).to(D_Q_ptr.dtype.element_ty), mask=H_C_mask)
    tl.store(D_QT_ptr + dst_d, dqt.reshape(H_pad * A_pad).to(D_QT_ptr.dtype.element_ty), mask=H_D_mask)


@triton.jit
def _gt_folded_bwd_src_pass(
    Q_ptr,
    K_ptr,
    V_ptr,
    A_ptr,
    QG_ptr,
    QB_ptr,
    KG_ptr,
    KB_ptr,
    Q_STATS_ptr,
    K_STATS_ptr,
    QT_ptr,
    M_ptr,
    DELTA_ptr,
    ROWPTR_ptr,  # [N_src + 1]
    EDGE_IDS_ptr,  # [M], edge numbers grouped by source node
    EDGE_DST_ptr,  # [M], destination node of each edge
    D_OUT_ptr,
    D_OUT_A_ptr,
    D_K_ptr,  # [N_src, H, C], written: gradient of the key before its norm
    D_V_ptr,  # [N_src, H, C], written
    D_KG_ptr,  # [N_src, C], written: this node's share of the key norm scale gradient
    D_KB_ptr,  # [N_src, C], written: this node's share of the key norm shift gradient
    N_src,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    NORM_Q: tl.constexpr,
    NORM_K: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    src_idx = tl.program_id(0).to(tl.int64)
    if src_idx >= N_src:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, valid, channels, cols = _tile_layout(H, C, D)

    src_c = src_idx * H * C + H_C_off
    start = tl.load(ROWPTR_ptr + src_idx)
    end = tl.load(ROWPTR_ptr + src_idx + 1)

    k = tl.load(K_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    if NORM_K:
        k_gamma, k_beta = _load_norm(KG_ptr, KB_ptr, channels, C)
        k_mean, k_rstd = _load_stats(K_STATS_ptr, src_idx, H, H_mask)
        k, k_hat = _layer_norm(k, k_mean, k_rstd, k_gamma, k_beta, valid)
    if NORM_Q:
        q_gamma, q_beta = _load_norm(QG_ptr, QB_ptr, channels, C)
    v = tl.load(V_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    dk = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    dv = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))

    # The edges of one source node are scattered over the edge list, so they are found through EDGE_IDS.
    for i in range(start, end):
        e_idx = tl.load(EDGE_IDS_ptr + i)
        dst = tl.load(EDGE_DST_ptr + e_idx)
        dst_c = dst * H * C + H_C_off
        m_off = dst * H + tl.arange(0, H_pad)

        q = tl.load(Q_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        if NORM_Q:
            q_mean, q_rstd = _load_stats(Q_STATS_ptr, dst, H, H_mask)
            q, _ = _layer_norm(q, q_mean, q_rstd, q_gamma, q_beta, valid)
        qt = tl.load(QT_ptr + dst * H * D + H_D_off, mask=H_D_mask, other=0.0).to(tl.float32).reshape((H_pad, A_pad))
        d_out = tl.load(D_OUT_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        d_out_a = tl.load(D_OUT_A_ptr + dst * H * (D + 1) + H_DA_off, mask=H_DA_mask, other=0.0)
        d_out_a = d_out_a.to(tl.float32).reshape((H_pad, A_pad))
        m = tl.load(M_ptr + m_off, mask=H_mask, other=0.0)
        delta = tl.load(DELTA_ptr + m_off, mask=H_mask, other=0.0)
        a = _load_edge_attributes(A_ptr, e_idx, cols, D)

        s = (tl.sum(q * k, axis=-1) + tl.sum(qt * a, axis=-1)) * qk_scale
        alpha = tl.exp(s - m)
        d_alpha = tl.sum(d_out * v, axis=-1) + tl.sum(d_out_a * a, axis=-1)
        d_s = alpha * (d_alpha - delta) * qk_scale

        dk += d_s[:, None] * q
        dv += alpha[:, None] * d_out

    if NORM_K:
        dk, d_gamma, d_beta = _layer_norm_backward(dk, k_hat, k_rstd, k_gamma, valid, C)
        tl.store(D_KG_ptr + src_idx * C + channels, d_gamma, mask=channels < C)
        tl.store(D_KB_ptr + src_idx * C + channels, d_beta, mask=channels < C)

    tl.store(D_K_ptr + src_c, dk.reshape(H_pad * C_pad).to(D_K_ptr.dtype.element_ty), mask=H_C_mask)
    tl.store(D_V_ptr + src_c, dv.reshape(H_pad * C_pad).to(D_V_ptr.dtype.element_ty), mask=H_C_mask)


@triton.jit
def _gt_folded_qt_weight_grad(
    Q_ptr,  # [N_dst, H, C], before the query norm
    QG_ptr,
    QB_ptr,
    Q_STATS_ptr,
    D_QT_ptr,  # [N_dst, H, D], gradient of W^T q
    D_W_ptr,  # [num_blocks, H, C, D], written: each block's share of the gradient of W
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    NORM_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Gradient of W through W^T q, for one head and one block of destination nodes."""
    head = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)

    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    # tl.dot needs every side of the matrix product to be at least 16 long.
    USE_DOT: tl.constexpr = C_pad >= 16 and A_pad >= 16 and ROWS >= 16
    channels = tl.arange(0, C_pad)
    cols = tl.arange(0, A_pad)
    rows = tl.arange(0, ROWS)
    c_ok = channels[None, :] < C
    d_ok = cols[None, :] < D
    if NORM_Q:
        q_gamma = tl.load(QG_ptr + channels, mask=channels < C, other=0.0).to(tl.float32)[None, :]
        q_beta = tl.load(QB_ptr + channels, mask=channels < C, other=0.0).to(tl.float32)[None, :]

    acc = tl.zeros((C_pad, A_pad), dtype=tl.float32)
    for first in range(0, BLOCK_N, ROWS):
        node = block * BLOCK_N + first + rows
        node_ok = (node < N_dst)[:, None]
        q_off = (node[:, None] * H + head) * C + channels[None, :]
        q = tl.load(Q_ptr + q_off, mask=node_ok & c_ok, other=0.0).to(tl.float32)  # [ROWS, C_pad]
        if NORM_Q:
            stats = (node * H + head) * 2
            mean = tl.load(Q_STATS_ptr + stats, mask=node < N_dst, other=0.0)
            rstd = tl.load(Q_STATS_ptr + stats + 1, mask=node < N_dst, other=0.0)
            q = tl.where(node_ok & c_ok, (q - mean[:, None]) * rstd[:, None] * q_gamma + q_beta, 0.0)
        dqt_off = (node[:, None] * H + head) * D + cols[None, :]
        dqt = tl.load(D_QT_ptr + dqt_off, mask=node_ok & d_ok, other=0.0).to(tl.float32)  # [ROWS, A_pad]
        if USE_DOT:
            acc += tl.dot(tl.trans(q), dqt, input_precision="ieee")
        else:
            acc += tl.sum(q[:, :, None] * dqt[:, None, :], axis=0)

    out = D_W_ptr + ((block * H + head) * C + channels[:, None]) * D + cols[None, :]
    tl.store(out, acc, mask=(channels[:, None] < C) & d_ok)


##############################################
# PyTorch custom operators for the kernels #
##############################################


def _norm_stats(x: Tensor, gamma: Optional[Tensor], eps: float) -> Tensor:
    """Mean and 1 / spread of each head's channels, shape (N, H, 2); empty without a norm."""
    if gamma is None:
        return x.new_empty(0, dtype=torch.float32)
    N, H, C = x.shape
    stats = torch.empty((N, H, 2), device=x.device, dtype=torch.float32)
    _head_norm_stats[(N,)](x, stats, N, eps, H, C, num_warps=2)
    return stats


@torch.library.custom_op("anemoi::graph_transformer_folded_attention", mutates_args=(), device_types="cuda")
def graph_transformer_folded_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    wt: Tensor,
    q_gamma: Optional[Tensor],
    q_beta: Optional[Tensor],
    k_gamma: Optional[Tensor],
    k_beta: Optional[Tensor],
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_ids: Tensor,
    edge_dst: Tensor,
    q_eps: float,
    k_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Attention with keys ``(k_j, a_e)``, queries ``(q, W^T q)`` and values ``(v_j, [a_e 1])``.

    Parameters
    ----------
    q : Tensor
        Queries, shape (N_dst, H, C).
    k, v : Tensor
        Keys and values, shape (N_src, H, C).
    a : Tensor
        Raw edge attributes in destination order, shape (M, D), shared by all heads.
    wt : Tensor
        Edge projection weight, shape (D, H, C).
    q_gamma, q_beta, k_gamma, k_beta : Tensor, optional
        Scale and shift, shape (C,), of layer norms applied to each head's channels of the queries
        and keys. Without them, the queries and keys are used as they are.
    q_eps, k_eps : float
        Small numbers added to the variance by the layer norms.

    Returns
    -------
    out : Tensor
        Weighted average of the values, in the dtype of ``q``.
    out_a : Tensor
        Weighted average of the raw edge attributes followed by the sum of the attention weights
        (1, or 0 for a node without edges), float32, shape (N_dst, H, D + 1).
    qt : Tensor
        ``W^T q`` of the (normalised) queries, in the dtype of ``q``, shape (N_dst, H, D), kept for the
        backward pass.
    out_saved : Tensor
        Float32 copy of ``out``, kept for the backward pass.
    m : Tensor
        Float32 log-sum-exp of the scores, kept for the backward pass.
    q_stats, k_stats : Tensor
        Mean and 1 / spread of each query and key head, float32, shape (N, H, 2), kept for the
        backward pass; empty without the norm.
    """
    q, k, v, a = (x.contiguous() for x in (q, k, v, a))
    row, colptr = row.contiguous(), colptr.contiguous()
    # The kernels read W once per node, in the precision of the queries.
    wt = wt.to(q.dtype).contiguous()

    N_dst, H, C = q.shape
    D = a.shape[-1]
    out_saved = torch.empty((N_dst, H, C), device=q.device, dtype=torch.float32)
    out_a = torch.empty((N_dst, H, D + 1), device=q.device, dtype=torch.float32)
    qt = torch.empty((N_dst, H, D), device=q.device, dtype=q.dtype)
    m = torch.empty((N_dst, H), device=q.device, dtype=torch.float32)
    q_stats = _norm_stats(q, q_gamma, q_eps)
    k_stats = _norm_stats(k, k_gamma, k_eps)

    # The kernel skips the norm pointers when there is no norm; any tensor stands in for them.
    _gt_folded_fwd[(N_dst,)](
        q,
        k,
        v,
        a,
        wt,
        q_gamma if q_gamma is not None else q,
        q_beta if q_gamma is not None else q,
        k_gamma if k_gamma is not None else q,
        k_beta if k_gamma is not None else q,
        q_stats,
        k_stats,
        m,
        qt,
        row,
        colptr,
        out_saved,
        out_a,
        N_dst,
        H,
        C,
        D,
        q_gamma is not None,
        k_gamma is not None,
        num_warps=FWD_WARPS,
    )

    out = out_saved.to(q.dtype)
    # Outputs of a custom op must be separate tensors; ``.to`` returns ``out_saved`` itself for float32.
    if out is out_saved:
        out = out.clone()
    return out, out_a, qt, out_saved, m, q_stats, k_stats


@graph_transformer_folded_attention.register_fake
def _graph_transformer_folded_attention_fake(
    q, k, v, a, wt, q_gamma, q_beta, k_gamma, k_beta, row, colptr, rowptr, edge_ids, edge_dst, q_eps, k_eps
):
    N_dst, H, C = q.shape
    N_src = k.shape[0]
    D = a.shape[-1]

    def stats(n, gamma):
        return q.new_empty((n, H, 2) if gamma is not None else 0, dtype=torch.float32)

    out = torch.empty((N_dst, H, C), device=q.device, dtype=q.dtype)
    out_a = torch.empty((N_dst, H, D + 1), device=q.device, dtype=torch.float32)
    qt = torch.empty((N_dst, H, D), device=q.device, dtype=q.dtype)
    out_saved = torch.empty((N_dst, H, C), device=q.device, dtype=torch.float32)
    m = torch.empty((N_dst, H), device=q.device, dtype=torch.float32)
    return out, out_a, qt, out_saved, m, stats(N_dst, q_gamma), stats(N_src, k_gamma)


@torch.library.custom_op("anemoi::graph_transformer_folded_attention_backward", mutates_args=(), device_types="cuda")
def graph_transformer_folded_attention_backward(
    d_out: Tensor,
    d_out_a: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    wt: Tensor,
    q_gamma: Optional[Tensor],
    q_beta: Optional[Tensor],
    k_gamma: Optional[Tensor],
    k_beta: Optional[Tensor],
    qt: Tensor,
    out_saved: Tensor,
    out_a: Tensor,
    m: Tensor,
    q_stats: Tensor,
    k_stats: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_ids: Tensor,
    edge_dst: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Gradients of :func:`graph_transformer_folded_attention`.

    Returns the gradients of ``q``, ``k``, ``v``, ``a``, ``wt``, ``q_gamma``, ``q_beta``, ``k_gamma``
    and ``k_beta``; those of absent norms are empty.

    The first pass runs over destination nodes and writes the gradients of ``q`` and of every edge's
    raw attributes. The second runs over source nodes and adds up the gradients of ``k`` and ``v``.
    A third kernel adds up the gradient of ``W`` through ``W^T q`` over blocks of destination nodes.
    """
    d_out, d_out_a = d_out.contiguous(), d_out_a.contiguous()
    norm_q, norm_k = q_gamma is not None, k_gamma is not None

    N_dst, H, C = q.shape
    N_src = k.shape[0]
    D = a.shape[-1]
    unused = q.new_empty(0, dtype=torch.float32)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    da = torch.empty_like(a)
    dqt = torch.empty((N_dst, H, D), device=q.device, dtype=q.dtype)
    delta = torch.empty((N_dst, H), device=q.device, dtype=torch.float32)
    dq_gamma = torch.empty((N_dst, C), device=q.device, dtype=torch.float32) if norm_q else unused
    dq_beta = torch.empty((N_dst, C), device=q.device, dtype=torch.float32) if norm_q else unused
    dk_gamma = torch.empty((N_src, C), device=q.device, dtype=torch.float32) if norm_k else unused
    dk_beta = torch.empty((N_src, C), device=q.device, dtype=torch.float32) if norm_k else unused

    qg, qb = (q_gamma, q_beta) if norm_q else (q, q)
    kg, kb = (k_gamma, k_beta) if norm_k else (q, q)
    w_kernel = wt.to(q.dtype).contiguous()

    _gt_folded_bwd_dst_pass[(N_dst,)](
        q,
        k,
        v,
        a,
        w_kernel,
        qg,
        qb,
        kg,
        kb,
        q_stats,
        k_stats,
        qt,
        out_saved,
        out_a,
        m,
        row,
        colptr,
        d_out,
        d_out_a,
        dq,
        dqt,
        dq_gamma,
        dq_beta,
        da,
        delta,
        N_dst,
        H,
        C,
        D,
        norm_q,
        norm_k,
        num_warps=BWD_DST_WARPS,
    )
    _gt_folded_bwd_src_pass[(N_src,)](
        q,
        k,
        v,
        a,
        qg,
        qb,
        kg,
        kb,
        q_stats,
        k_stats,
        qt,
        m,
        delta,
        rowptr,
        edge_ids,
        edge_dst,
        d_out,
        d_out_a,
        dk,
        dv,
        dk_gamma,
        dk_beta,
        N_src,
        H,
        C,
        D,
        norm_q,
        norm_k,
        num_warps=BWD_SRC_WARPS,
    )

    num_blocks = triton.cdiv(N_dst, WEIGHT_GRAD_NODES)
    dw_blocks = torch.empty((num_blocks, H, C, D), device=q.device, dtype=torch.float32)
    _gt_folded_qt_weight_grad[(H, num_blocks)](
        q, qg, qb, q_stats, dqt, dw_blocks, N_dst, H, C, D, norm_q, WEIGHT_GRAD_NODES, WEIGHT_GRAD_ROWS
    )
    dwt = dw_blocks.sum(0).permute(2, 0, 1).to(wt.dtype)

    def total(partial, like):
        # Outputs of a custom op must be separate tensors, so every absent gradient gets its own.
        return partial.sum(0).to(like.dtype) if like is not None else q.new_empty(0)

    return (
        dq,
        dk,
        dv,
        da,
        dwt,
        total(dq_gamma, q_gamma),
        total(dq_beta, q_beta),
        total(dk_gamma, k_gamma),
        total(dk_beta, k_beta),
    )


@graph_transformer_folded_attention_backward.register_fake
def _graph_transformer_folded_attention_backward_fake(
    d_out,
    d_out_a,
    q,
    k,
    v,
    a,
    wt,
    q_gamma,
    q_beta,
    k_gamma,
    k_beta,
    qt,
    out_saved,
    out_a,
    m,
    q_stats,
    k_stats,
    row,
    colptr,
    rowptr,
    edge_ids,
    edge_dst,
):
    def like(t):
        return torch.empty_like(t) if t is not None else q.new_empty(0)

    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(a),
        torch.empty_like(wt),
        like(q_gamma),
        like(q_beta),
        like(k_gamma),
        like(k_beta),
    )


def _graph_transformer_folded_attention_backward(ctx, d_out, d_out_a, *_unused_output_grads):
    # Activation checkpointing allows the saved tensors to be read only once.
    saved = ctx.saved_tensors
    dq, dk, dv, da, dwt, *norm_grads = graph_transformer_folded_attention_backward(d_out, d_out_a, *saved)
    norms = saved[5:9]
    norm_grads = tuple(grad if t is not None else None for grad, t in zip(norm_grads, norms, strict=True))
    return (dq, dk, dv, da, dwt, *norm_grads, None, None, None, None, None, None, None)


def _graph_transformer_folded_attention_setup_context(ctx, inputs, output):
    q, k, v, a, wt, q_gamma, q_beta, k_gamma, k_beta, row, colptr, rowptr, edge_ids, edge_dst, _q_eps, _k_eps = inputs
    _out, out_a, qt, out_saved, m, q_stats, k_stats = output
    # The backward kernels assume a contiguous layout; the inputs given here are the caller's tensors.
    q, k, v, a, wt = (x.contiguous() for x in (q, k, v, a, wt))
    row, colptr, rowptr, edge_ids, edge_dst = (x.contiguous() for x in (row, colptr, rowptr, edge_ids, edge_dst))
    # Saved in the order of the backward operator's arguments after the two output gradients.
    ctx.save_for_backward(
        q,
        k,
        v,
        a,
        wt,
        q_gamma,
        q_beta,
        k_gamma,
        k_beta,
        qt,
        out_saved,
        out_a,
        m,
        q_stats,
        k_stats,
        row,
        colptr,
        rowptr,
        edge_ids,
        edge_dst,
    )


graph_transformer_folded_attention.register_autograd(
    _graph_transformer_folded_attention_backward,
    setup_context=_graph_transformer_folded_attention_setup_context,
)


#########################
# Interface for blocks #
#########################


def _layer_norm_parameters(norm: Optional[nn.LayerNorm], channels: int, like: Tensor):
    """Scale, shift and epsilon of a layer norm, with a scale of ones and a shift of zeros where it has none."""
    if norm is None:
        return None, None, 0.0
    assert tuple(norm.normalized_shape) == (channels,), "the norm must work on the channels of one head"
    gamma = norm.weight if norm.weight is not None else torch.ones(channels, device=like.device, dtype=like.dtype)
    beta = norm.bias if norm.bias is not None else torch.zeros(channels, device=like.device, dtype=like.dtype)
    return gamma, beta, float(norm.eps)


def graph_transformer_folded_attention_conv(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    edge_attr: Tensor,
    edge_weight: Tensor,
    edge_bias: Tensor,
    csc: tuple[Tensor, Tensor],
    reverse: tuple[Tensor, Tensor, Tensor],
    query_norm: Optional[nn.LayerNorm] = None,
    key_norm: Optional[nn.LayerNorm] = None,
) -> Tensor:
    """Graph transformer attention with edge embeddings ``edge_attr @ W^T + b`` added to keys and values.

    Gives the same result as :func:`anemoi.models.triton.gt.graph_transformer_attention_conv` called with
    the edge embeddings, without building them.

    Parameters
    ----------
    query : Tensor
        Shape (N_dst, H, C).
    key, value : Tensor
        Shape (N_src, H, C).
    edge_attr : Tensor
        Raw edge attributes in destination order, shape (M, D).
    edge_weight : Tensor
        Edge projection weight of each head, shape (H, C, D).
    edge_bias : Tensor
        Edge projection bias of each head, shape (H, C).
    csc, reverse : tuple
        Graph layout from :func:`anemoi.models.triton.utils.edge_index_to_csc` with ``reverse=True``.
    query_norm, key_norm : nn.LayerNorm, optional
        Layer norms over the channels of each head, applied to the queries and keys inside the kernels.
    """
    row, colptr = csc
    rowptr, edge_ids, edge_dst = reverse
    n_dst, heads, channels = query.shape

    q_gamma, q_beta, q_eps = _layer_norm_parameters(query_norm, channels, edge_weight)
    k_gamma, k_beta, k_eps = _layer_norm_parameters(key_norm, channels, edge_weight)
    out, out_edge, *_saved = graph_transformer_folded_attention(
        query,
        key,
        value,
        edge_attr,
        edge_weight.permute(2, 0, 1),
        q_gamma,
        q_beta,
        k_gamma,
        k_beta,
        row,
        colptr,
        rowptr,
        edge_ids,
        edge_dst,
        q_eps,
        k_eps,
    )
    # The last column of out_edge is 1 for a node with edges and 0 for one without, which takes the
    # bias to exactly the nodes that get it from the plain kernel. Each head's projection is one
    # block of a block-diagonal matrix, so all heads are projected in a single matrix product that
    # reads the node tensor once; it also multiplies the zeros off the diagonal, but it is still much
    # faster than one thin product per head, above all for the weight gradient, which adds up over
    # all nodes.
    projection = torch.cat((edge_weight, edge_bias[..., None]), dim=-1).transpose(1, 2)
    out = torch.addmm(
        out.reshape(n_dst, -1),
        out_edge.reshape(n_dst, -1).to(projection.dtype),
        torch.block_diag(*projection.unbind(0)),
    )
    return out.view(n_dst, heads, channels).to(query.dtype)
