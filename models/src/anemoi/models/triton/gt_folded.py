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

The kernels read the D raw attributes of each edge together with ``W^T q``, which is worked out
once per destination node. Per edge, the forward and backward passes read and write D numbers,
where the plain kernel in :mod:`anemoi.models.triton.gt` reads and writes heads x channels.

The results equal those of the plain kernel fed with ``W a + b`` up to rounding.
"""

import torch
from torch import Tensor

from anemoi.models.triton.gt import build_masks_and_offsets
from anemoi.models.triton.gt import tl
from anemoi.models.triton.gt import triton

# Warps per program of the forward, backward destination-pass and backward source-pass kernels,
# the fastest on an A100 for processor, encoder and decoder graphs with 16 heads of 64 channels.
FWD_WARPS = 2
BWD_DST_WARPS = 1
BWD_SRC_WARPS = 1


@triton.jit
def _tile_layout(H: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
    """Masks and offsets of the per-head tiles.

    Channel tiles are ``H_pad x C_pad``. ``W^T q`` (D columns) and the weighted attribute average
    (D + 1 columns) share tiles of ``H_pad x A_pad``, A_pad being D + 1 rounded up to a power of 2.
    Also returns the column numbers of one edge's attribute row.
    """
    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)
    _, H_D_mask, H_D_off = build_masks_and_offsets(H, D, H_pad, A_pad)
    _, H_DA_mask, H_DA_off = build_masks_and_offsets(H, D + 1, H_pad, A_pad)
    cols = tl.arange(0, A_pad)
    return H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, cols


@triton.jit
def _load_edge_attributes(A_ptr, e_idx, cols, D: tl.constexpr):
    """One edge's raw attributes followed by a constant 1, padded with zeros, as a [1, A_pad] row."""
    a = tl.load(A_ptr + e_idx * D + cols, mask=cols < D, other=0.0).to(tl.float32)
    return tl.where(cols == D, 1.0, a)[None, :]


@triton.jit
def _gt_folded_fwd(
    Q_ptr,  # [N_dst, H, C]
    QT_ptr,  # [N_dst, H, D], W^T q per head
    K_ptr,  # [N_src, H, C]
    V_ptr,  # [N_src, H, C]
    A_ptr,  # [M, D], raw edge attributes in destination order
    M_ptr,  # [N_dst, H], log-sum-exp of the scores, for the backward pass
    ROW_ptr,  # [M], source node of each edge
    COLPTR_ptr,  # [N_dst + 1]
    OUT_ptr,  # [N_dst, H, C]
    OUT_A_ptr,  # [N_dst, H, D + 1], attention-weighted average of the edge attributes and of 1
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    dst_idx = tl.program_id(0).to(tl.int64)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, cols = _tile_layout(H, C, D)

    dst_c = dst_idx * H * C + H_C_off
    dst_da = dst_idx * H * (D + 1) + H_DA_off
    m_off = dst_idx * H + tl.arange(0, H_pad)

    neigh_start = tl.load(COLPTR_ptr + dst_idx)
    neigh_end = tl.load(COLPTR_ptr + dst_idx + 1)

    if neigh_end == neigh_start:
        tl.store(M_ptr + m_off, tl.zeros((H_pad,), dtype=tl.float32), mask=H_mask)
        tl.store(OUT_ptr + dst_c, tl.zeros((H_pad * C_pad,), dtype=tl.float32), mask=H_C_mask)
        tl.store(OUT_A_ptr + dst_da, tl.zeros((H_pad * A_pad,), dtype=tl.float32), mask=H_DA_mask)
        return

    q = tl.load(Q_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    qt_off = dst_idx * H * D + H_D_off
    qt = tl.load(QT_ptr + qt_off, mask=H_D_mask, other=0.0).to(tl.float32).reshape((H_pad, A_pad))

    acc = tl.zeros((H_pad, C_pad), dtype=tl.float32)  # weighted sum of values, divided by l_i at the end
    acc_a = tl.zeros((H_pad, A_pad), dtype=tl.float32)  # weighted sum of edge attributes and of 1
    l_i = tl.zeros((H_pad,), dtype=tl.float32)  # sum of attention weights
    m_i = tl.full((H_pad,), value=-float("inf"), dtype=tl.float32)  # running maximum score
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))

    for e_idx in range(neigh_start, neigh_end):
        src_idx = tl.load(ROW_ptr + e_idx)
        src_c = src_idx * H * C + H_C_off
        k = tl.load(K_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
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
    QT_ptr,
    K_ptr,
    V_ptr,
    A_ptr,
    OUT_ptr,  # float32 output of the forward pass
    OUT_A_ptr,  # float32 weighted average of the edge attributes and of 1
    M_ptr,  # log-sum-exp of the scores
    ROW_ptr,
    COLPTR_ptr,
    D_OUT_ptr,  # [N_dst, H, C]
    D_OUT_A_ptr,  # [N_dst, H, D + 1]
    D_Q_ptr,  # [N_dst, H, C], written
    D_QT_ptr,  # [N_dst, H, D], written
    D_A_ptr,  # [M, D], written
    DELTA_ptr,  # [N_dst, H], written: <d_out, out> over values and edge attributes
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    dst_idx = tl.program_id(0).to(tl.int64)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, cols = _tile_layout(H, C, D)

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
        return

    d_out = tl.load(D_OUT_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    d_out_a = tl.load(D_OUT_A_ptr + dst_da, mask=H_DA_mask, other=0.0).to(tl.float32).reshape((H_pad, A_pad))
    out = tl.load(OUT_ptr + dst_c, mask=H_C_mask, other=0.0).reshape((H_pad, C_pad))
    out_a = tl.load(OUT_A_ptr + dst_da, mask=H_DA_mask, other=0.0).reshape((H_pad, A_pad))
    delta = tl.sum(d_out * out, axis=-1) + tl.sum(d_out_a * out_a, axis=-1)  # [H]

    q = tl.load(Q_ptr + dst_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    qt = tl.load(QT_ptr + dst_d, mask=H_D_mask, other=0.0).to(tl.float32).reshape((H_pad, A_pad))
    m = tl.load(M_ptr + m_off, mask=H_mask, other=0.0)

    dq = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    dqt = tl.zeros((H_pad, A_pad), dtype=tl.float32)
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))

    for e_idx in range(neigh_start, neigh_end):
        src_idx = tl.load(ROW_ptr + e_idx)
        src_c = src_idx * H * C + H_C_off
        k = tl.load(K_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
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

    tl.store(DELTA_ptr + m_off, delta, mask=H_mask)
    tl.store(D_Q_ptr + dst_c, dq.reshape(H_pad * C_pad).to(D_Q_ptr.dtype.element_ty), mask=H_C_mask)
    tl.store(D_QT_ptr + dst_d, dqt.reshape(H_pad * A_pad).to(D_QT_ptr.dtype.element_ty), mask=H_D_mask)


@triton.jit
def _gt_folded_bwd_src_pass(
    Q_ptr,
    QT_ptr,
    K_ptr,
    V_ptr,
    A_ptr,
    M_ptr,
    DELTA_ptr,
    ROWPTR_ptr,  # [N_src + 1]
    EDGE_IDS_ptr,  # [M], edge numbers grouped by source node
    EDGE_DST_ptr,  # [M], destination node of each edge
    D_OUT_ptr,
    D_OUT_A_ptr,
    D_K_ptr,  # [N_src, H, C], written
    D_V_ptr,  # [N_src, H, C], written
    N_src,
    H: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
):
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    src_idx = tl.program_id(0).to(tl.int64)
    if src_idx >= N_src:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    A_pad: tl.constexpr = triton.next_power_of_2(D + 1)
    H_mask, H_C_mask, H_C_off, H_D_mask, H_D_off, H_DA_mask, H_DA_off, cols = _tile_layout(H, C, D)

    src_c = src_idx * H * C + H_C_off
    start = tl.load(ROWPTR_ptr + src_idx)
    end = tl.load(ROWPTR_ptr + src_idx + 1)

    k = tl.load(K_ptr + src_c, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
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
        qt = tl.load(QT_ptr + dst * H * D + H_D_off, mask=H_D_mask, other=0.0)
        qt = qt.to(tl.float32).reshape((H_pad, A_pad))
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

    tl.store(D_K_ptr + src_c, dk.reshape(H_pad * C_pad).to(D_K_ptr.dtype.element_ty), mask=H_C_mask)
    tl.store(D_V_ptr + src_c, dv.reshape(H_pad * C_pad).to(D_V_ptr.dtype.element_ty), mask=H_C_mask)


##############################################
# PyTorch custom operators for the kernels #
##############################################


@torch.library.custom_op("anemoi::graph_transformer_folded_attention", mutates_args=(), device_types="cuda")
def graph_transformer_folded_attention(
    q: Tensor,
    qt: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_ids: Tensor,
    edge_dst: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Attention with keys ``(k_j, a_e)``, queries ``(q, qt)`` and values ``(v_j, [a_e 1])``.

    Parameters
    ----------
    q : Tensor
        Queries, shape (N_dst, H, C).
    qt : Tensor
        Queries mapped to the raw edge attributes, ``W^T q`` per head, shape (N_dst, H, D).
    k, v : Tensor
        Keys and values, shape (N_src, H, C).
    a : Tensor
        Raw edge attributes in destination order, shape (M, D), shared by all heads.

    Returns
    -------
    out : Tensor
        Weighted average of the values, in the dtype of ``q``.
    out_a : Tensor
        Weighted average of the raw edge attributes followed by the sum of the attention weights
        (1, or 0 for a node without edges), float32, shape (N_dst, H, D + 1).
    out_saved : Tensor
        Float32 copy of ``out``, kept for the backward pass.
    m : Tensor
        Float32 log-sum-exp of the scores, kept for the backward pass.
    """
    q, qt, k, v, a = (x.contiguous() for x in (q, qt, k, v, a))
    row, colptr = row.contiguous(), colptr.contiguous()

    N_dst, H, C = q.shape
    D = a.shape[-1]
    out_saved = torch.empty((N_dst, H, C), device=q.device, dtype=torch.float32)
    out_a = torch.empty((N_dst, H, D + 1), device=q.device, dtype=torch.float32)
    m = torch.empty((N_dst, H), device=q.device, dtype=torch.float32)

    _gt_folded_fwd[(N_dst,)](q, qt, k, v, a, m, row, colptr, out_saved, out_a, N_dst, H, C, D, num_warps=FWD_WARPS)

    out = out_saved.to(q.dtype)
    # Outputs of a custom op must be separate tensors; ``.to`` returns ``out_saved`` itself for float32.
    if out is out_saved:
        out = out.clone()
    return out, out_a, out_saved, m


@graph_transformer_folded_attention.register_fake
def _graph_transformer_folded_attention_fake(q, qt, k, v, a, row, colptr, rowptr, edge_ids, edge_dst):
    N_dst, H, C = q.shape
    D = a.shape[-1]
    out = torch.empty((N_dst, H, C), device=q.device, dtype=q.dtype)
    out_a = torch.empty((N_dst, H, D + 1), device=q.device, dtype=torch.float32)
    out_saved = torch.empty((N_dst, H, C), device=q.device, dtype=torch.float32)
    m = torch.empty((N_dst, H), device=q.device, dtype=torch.float32)
    return out, out_a, out_saved, m


@torch.library.custom_op("anemoi::graph_transformer_folded_attention_backward", mutates_args=(), device_types="cuda")
def graph_transformer_folded_attention_backward(
    d_out: Tensor,
    d_out_a: Tensor,
    q: Tensor,
    qt: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    out_saved: Tensor,
    out_a: Tensor,
    m: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_ids: Tensor,
    edge_dst: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Gradients of :func:`graph_transformer_folded_attention` for ``q``, ``qt``, ``k``, ``v`` and ``a``.

    The first pass runs over destination nodes and writes the gradients of ``q``, ``qt`` and of every
    edge's raw attributes. The second runs over source nodes and adds up the gradients of ``k`` and ``v``.
    """
    d_out, d_out_a = d_out.contiguous(), d_out_a.contiguous()

    N_dst, H, C = q.shape
    N_src = k.shape[0]
    D = a.shape[-1]

    dq = torch.empty_like(q)
    dqt = torch.empty_like(qt)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    da = torch.empty_like(a)
    delta = torch.empty((N_dst, H), device=q.device, dtype=torch.float32)

    _gt_folded_bwd_dst_pass[(N_dst,)](
        q,
        qt,
        k,
        v,
        a,
        out_saved,
        out_a,
        m,
        row,
        colptr,
        d_out,
        d_out_a,
        dq,
        dqt,
        da,
        delta,
        N_dst,
        H,
        C,
        D,
        num_warps=BWD_DST_WARPS,
    )
    _gt_folded_bwd_src_pass[(N_src,)](
        q,
        qt,
        k,
        v,
        a,
        m,
        delta,
        rowptr,
        edge_ids,
        edge_dst,
        d_out,
        d_out_a,
        dk,
        dv,
        N_src,
        H,
        C,
        D,
        num_warps=BWD_SRC_WARPS,
    )
    return dq, dqt, dk, dv, da


@graph_transformer_folded_attention_backward.register_fake
def _graph_transformer_folded_attention_backward_fake(
    d_out, d_out_a, q, qt, k, v, a, out_saved, out_a, m, row, colptr, rowptr, edge_ids, edge_dst
):
    return torch.empty_like(q), torch.empty_like(qt), torch.empty_like(k), torch.empty_like(v), torch.empty_like(a)


def _graph_transformer_folded_attention_backward(ctx, d_out, d_out_a, _d_out_saved, _d_m):
    q, qt, k, v, a, out_saved, out_a, m, row, colptr, rowptr, edge_ids, edge_dst = ctx.saved_tensors
    dq, dqt, dk, dv, da = graph_transformer_folded_attention_backward(
        d_out, d_out_a, q, qt, k, v, a, out_saved, out_a, m, row, colptr, rowptr, edge_ids, edge_dst
    )
    return dq, dqt, dk, dv, da, None, None, None, None, None


def _graph_transformer_folded_attention_setup_context(ctx, inputs, output):
    q, qt, k, v, a, row, colptr, rowptr, edge_ids, edge_dst = inputs
    _out, out_a, out_saved, m = output
    # The backward kernels assume a contiguous layout; the inputs given here are the caller's tensors.
    q, qt, k, v, a = (x.contiguous() for x in (q, qt, k, v, a))
    row, colptr, rowptr, edge_ids, edge_dst = (x.contiguous() for x in (row, colptr, rowptr, edge_ids, edge_dst))
    ctx.save_for_backward(q, qt, k, v, a, out_saved, out_a, m, row, colptr, rowptr, edge_ids, edge_dst)


graph_transformer_folded_attention.register_autograd(
    _graph_transformer_folded_attention_backward,
    setup_context=_graph_transformer_folded_attention_setup_context,
)


#########################
# Interface for blocks #
#########################


def graph_transformer_folded_attention_conv(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    edge_attr: Tensor,
    edge_weight: Tensor,
    edge_bias: Tensor,
    csc: tuple[Tensor, Tensor],
    reverse: tuple[Tensor, Tensor, Tensor],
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
    """
    row, colptr = csc
    rowptr, edge_ids, edge_dst = reverse

    n_dst, heads, channels = query.shape

    # Each head's projection is one block of a block-diagonal matrix, so all heads are projected in a
    # single matrix product that reads the node tensor once. The product also multiplies the zeros
    # off the diagonal, but it is still much faster than one thin product per head, above all for
    # the weight gradients, which add up over all nodes.
    query_edge = query.reshape(n_dst, -1) @ torch.block_diag(*edge_weight.unbind(0))
    out, out_edge, _out_saved, _m = graph_transformer_folded_attention(
        query, query_edge.view(n_dst, heads, -1), key, value, edge_attr, row, colptr, rowptr, edge_ids, edge_dst
    )
    # The last column of out_edge is 1 for a node with edges and 0 for one without, which takes the
    # bias to exactly the nodes that get it from the plain kernel.
    projection = torch.cat((edge_weight, edge_bias[..., None]), dim=-1).transpose(1, 2)
    out = torch.addmm(
        out.reshape(n_dst, -1),
        out_edge.reshape(n_dst, -1).to(projection.dtype),
        torch.block_diag(*projection.unbind(0)),
    )
    return out.view(n_dst, heads, channels).to(query.dtype)
