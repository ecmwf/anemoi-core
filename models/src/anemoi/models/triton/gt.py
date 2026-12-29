# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from typing import Optional

import torch
from torch import Tensor

LOGGER = logging.getLogger(__name__)


class DummyModule:
    """Dummy module to allow import of Triton modules when Triton is not available."""

    def __getattribute__(self, name):
        return DummyModule()

    def __call__(self, *_, **__):
        return DummyModule()

    def __getitem__(self, key):
        return DummyModule()


try:
    import triton
    import triton.language as tl
except ImportError as e:
    LOGGER.warning("Triton failed to import, do NOT attempt to use Triton backend: %s", e)
    triton = DummyModule()
    tl = DummyModule()


@triton.jit
def build_masks_and_offsets(H: tl.constexpr, C: tl.constexpr, H_pad: tl.constexpr, C_pad: tl.constexpr):
    """Pads H and C to the nearest power of 2 if needed.

    This is required to support non-square numbers of heads and/or channels.
    Returns a mask for H, H*C and an offset for accessing into a 2D H*C matrix, ignoring padded values

    masking apparently has a price, so if H and C are already powers of 2, nothing is returned
    If H is already a power of 2 but C is not, a simpler H*C mask is returned

    This function assumes a matrix layout of shape [H,C] for mask_H_C and H_C_off
    """

    # default mask (assume no padded values)
    H_mask = True
    H_C_mask = True

    if H == H_pad and C == C_pad:
        H_C_off = tl.arange(0, H * C)

    elif H == H_pad:  # just C is not square, we can avoid mask_H
        C_pad_off = tl.arange(0, C_pad)[None, :]  # (1, C_pad)
        H_off = tl.arange(0, H)[:, None]  # (H, 1)

        # 2D mask for H * C
        # e.g 1 2 X X
        #     5 6 X X
        #     X X X X
        # But this kernel loads in 1d, hence we reshape to 1d
        # shape (H_pad, 1) & shape (1, C_pad) => shape (H_pad, C_pad) => shape (H_pad * C_pad, )
        H_C_mask_2d = (C_pad_off < C) & (H_off < H)  # (H, C_pad)
        H_C_mask = tl.reshape(H_C_mask_2d, (H * C_pad,))
        H_C_off = tl.reshape(H_off * C + C_pad_off, (H * C_pad,))

    else:  # H and C both not square
        H_pad_off = tl.arange(0, H_pad)[:, None]
        C_pad_off = tl.arange(0, C_pad)[None, :]

        # mask for H
        H_mask = tl.arange(0, H_pad) < H

        # 2D mask for H * C
        # e.g 1 2 X X
        #     5 6 X X
        #     X X X X
        # But this kernel loads in 1d, hence we reshape to 1d
        # shape (H_pad, 1) & shape (1, C_pad) => shape (H_pad, C_pad) => shape (H_pad * C_pad, )
        H_C_mask_2d = (C_pad_off < C) & (H_pad_off < H)  # (H, C_pad)
        H_C_mask = tl.reshape(H_C_mask_2d, (H_pad * C_pad,))

        # tl.arange(H_pad, C_pad) doesnt work, because the arrays its offseting into aren't padded
        # Therefore we make our own range, using unpadded major dimension (C)
        H_C_off = tl.reshape(H_pad_off * C + C_pad_off, (H_pad * C_pad,))

    return H_mask, H_C_mask, H_C_off


@triton.jit
def _c_mask(C: tl.constexpr, C_pad: tl.constexpr):
    """Mask over the (padded) channel dim; ``True`` when C is a power of two."""
    if C == C_pad:
        C_mask = True
    else:
        C_mask = tl.arange(0, C_pad) < C
    return C_mask


@triton.jit
def _rows_mask(e_mask, mask, PADDED: tl.constexpr):
    """[BLOCK_E, X] mask from a per-edge mask and an H (or H*C) padding mask.

    Combining with a plain ``True`` padding mask would not broadcast, hence the constexpr branch.
    """
    if PADDED:
        rows_mask = e_mask[:, None] & mask[None, :]
    else:
        rows_mask = e_mask[:, None]
    return rows_mask


@triton.jit
def _ln_rows(x, C: tl.constexpr, C_pad: tl.constexpr, EPS: tl.constexpr):
    """LayerNorm statistics over the last dim of an fp32 (R, C_pad) block.

    Two-pass (centred) variance, which avoids the E[x^2] - E[x]^2 cancellation. Padded
    channels must be zero on input and are zero in the returned x_hat.
    Returns (x_hat, rstd).
    """
    mean = tl.sum(x, axis=-1) / C
    xc = x - mean[:, None]
    if C != C_pad:
        xc = tl.where((tl.arange(0, C_pad) < C)[None, :], xc, 0.0)
    rstd = tl.math.rsqrt(tl.sum(xc * xc, axis=-1) / C + EPS)
    return xc * rstd[:, None], rstd


# Softmax bookkeeping. The forward saves two fp32 numbers per (dst, head), the largest raw
# score m = max_i <q, ke_i> and 1 / l with l = sum_i exp2((s_i - m) * scale), and the
# backward rebuilds alpha_i = exp2((s_i - m) * scale) / l from them. Both details matter once
# logits are large (nearly one-hot attention), where the output still looks right but the
# gradients do not: a single fp32 m * scale + log2(l) rounds log2(l) away, and scaling the
# scores before subtracting the maximum rounds away the gaps between them. log2(e) is folded
# into the scale, so that exp2 can be used.


@triton.jit
def _gt_fwd(
    Q_ptr,  # [N_dst, H, C]
    K_ptr,  # [N_src, H, C] (fp32 LN(k) * gamma_k rows if K_PRENORM)
    V_ptr,  # [N_src, H, C]
    E_ptr,  # [M, H, C]
    M_ptr,  # [N_dst, 2, H] OUT fp32 (largest raw score m, 1 / l) of the softmax
    ROW_ptr,  # [M]
    COLPTR_ptr,  # [N_dst+1]
    OUT_ptr,  # [N_dst, H, C]
    GQ_ptr,  # [C] fp32 LayerNorm weight for q (QK_NORM only)
    GK_ptr,  # [C] fp32 LayerNorm weight for k (QK_NORM only)
    KSTAT_ptr,  # [N_src, 2, H] fp32 (mean, rstd) of the k rows (K_STATS only)
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    out_dtype: tl.constexpr,
    QK_NORM: tl.constexpr = False,
    EPS: tl.constexpr = 1e-5,
    K_PRENORM: tl.constexpr = False,
    K_STATS: tl.constexpr = False,
    PREFETCH: tl.constexpr = False,
    EV_STREAM: tl.constexpr = "",  # cache policy of the once-touched per-edge e rows
    LOOP_STAGES: tl.constexpr = 1,  # software-pipelining depth of the edge loop
    UNROLL: tl.constexpr = 1,
):
    """Online-softmax forward, one program per dst node.

    With QK_NORM the attention runs on LN(q) * gamma_q and LN(k) * gamma_k (LayerNorm over
    C per head, no bias, fp32), normalised in registers where each row is loaded; the edge
    features are added to the normalised keys.
    """
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    dst_idx = tl.program_id(0).to(tl.int64)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)

    dst_off = dst_idx * H * C + H_C_off

    neigh_start = tl.load(COLPTR_ptr + dst_idx)
    neigh_end = tl.load(COLPTR_ptr + dst_idx + 1)
    num_edges = neigh_end - neigh_start

    if num_edges == 0:
        zeros = tl.zeros((H_pad,), dtype=tl.float32)  # m initialised as torch.float32
        tl.store(M_ptr + dst_idx * 2 * H + tl.arange(0, H_pad), zeros, mask=H_mask)
        tl.store(M_ptr + dst_idx * 2 * H + H + tl.arange(0, H_pad), zeros, mask=H_mask)
        zeros = tl.zeros((H_pad * C_pad,), dtype=out_dtype)
        tl.store(OUT_ptr + dst_off, zeros, mask=H_C_mask)
        return

    h_off = tl.arange(0, H_pad)
    q = tl.load(Q_ptr + dst_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    if QK_NORM:
        c_off = tl.arange(0, C_pad)
        C_mask = _c_mask(C, C_pad)
        gq = tl.load(GQ_ptr + c_off, mask=C_mask, other=0.0)[None, :]
        gk = tl.load(GK_ptr + c_off, mask=C_mask, other=0.0)[None, :]
        q_n, _q_rstd = _ln_rows(q, C, C_pad, EPS)
        q = q_n * gq
    acc = tl.zeros((H_pad, C_pad), dtype=tl.float32)  # output accumulator, pending normalization by l_i
    l_i = tl.zeros((H_pad,), dtype=tl.float32)  # sum of attention weights
    m_i = tl.full((H_pad,), value=-float("inf"), dtype=tl.float32)  # running max of the raw scores

    qk_scale: tl.constexpr = (1.0 / tl.sqrt(float(C))) * 1.44269504089
    edge_ptr = E_ptr + neigh_start * H * C + H_C_off  # pointer to first edge_attr
    e_idx = neigh_start  # first edge index

    if PREFETCH:
        # Software pipeline: the next edge's (row index, k, v, e) loads are issued
        # before this edge's math, so the gather latency overlaps the LayerNorm work.
        src_off = tl.load(ROW_ptr + e_idx) * H * C + H_C_off
        k_nx = tl.load(K_ptr + src_off, mask=H_C_mask, other=0.0)
        v_nx = tl.load(V_ptr + src_off, mask=H_C_mask, other=0.0)
        e_nx = tl.load(edge_ptr, mask=H_C_mask, other=0.0, eviction_policy=EV_STREAM)
    for i in tl.range(0, num_edges, num_stages=LOOP_STAGES, loop_unroll_factor=UNROLL):
        if PREFETCH:
            k_raw = k_nx
            v_raw = v_nx
            e_raw = e_nx
            nx = i + 1 < num_edges
            src_off = tl.load(ROW_ptr + e_idx + 1, mask=nx, other=0) * H * C + H_C_off
            k_nx = tl.load(K_ptr + src_off, mask=nx & H_C_mask, other=0.0)
            v_nx = tl.load(V_ptr + src_off, mask=nx & H_C_mask, other=0.0)
            e_nx = tl.load(edge_ptr + H * C, mask=nx & H_C_mask, other=0.0, eviction_policy=EV_STREAM)
        else:
            e_raw = tl.load(edge_ptr, mask=H_C_mask, other=0.0, eviction_policy=EV_STREAM)
            src_i = tl.load(ROW_ptr + e_idx)
            src_off = src_i * H * C + H_C_off
            k_raw = tl.load(K_ptr + src_off, mask=H_C_mask, other=0.0)
            v_raw = tl.load(V_ptr + src_off, mask=H_C_mask, other=0.0)
            if K_STATS:
                ks_mean = tl.load(KSTAT_ptr + src_i * 2 * H + h_off, mask=H_mask, other=0.0)
                ks_rstd = tl.load(KSTAT_ptr + src_i * 2 * H + H + h_off, mask=H_mask, other=0.0)
        e = e_raw.to(tl.float32).reshape((H_pad, C_pad))
        k = k_raw.to(tl.float32).reshape((H_pad, C_pad))
        v = v_raw.to(tl.float32).reshape((H_pad, C_pad))

        v_e = v + e
        if QK_NORM and K_STATS:  # the exact _ln_rows arithmetic, stats precomputed
            k = (k - ks_mean[:, None]) * ks_rstd[:, None] * gk
        elif QK_NORM and not K_PRENORM:
            k_n, _k_rstd = _ln_rows(k, C, C_pad, EPS)
            k = k_n * gk
        k_e = k + e
        qk = tl.sum(q * k_e, axis=-1)  # raw (unscaled) scores, shape: [H]

        m_ij = tl.maximum(m_i, qk)  # new running max
        # subtract first, then scale: differences of nearby raw scores are exact
        alpha_ij = tl.math.exp2((qk - m_ij) * qk_scale)  # attention weight for current edge
        correction = tl.math.exp2((m_i - m_ij) * qk_scale)  # correction factor for previous accumulations

        # update accumulators with correction
        acc = acc * correction[:, None]
        l_i = l_i * correction

        # add current contribution, update running max
        acc = acc + alpha_ij[:, None] * v_e
        l_i = l_i + alpha_ij
        m_i = m_ij

        # move to next edge
        edge_ptr += H * C
        e_idx += 1

    # final normalization: divide by sum of attention weights
    inv_l = 1.0 / l_i
    acc = acc * inv_l[:, None]
    tl.store(OUT_ptr + dst_off, acc.to(out_dtype).reshape(H_pad * C_pad), mask=H_C_mask)

    # store m_i and 1 / l_i for backward, as two numbers
    tl.store(M_ptr + dst_idx * 2 * H + h_off, m_i, mask=H_mask)
    tl.store(M_ptr + dst_idx * 2 * H + H + h_off, inv_l, mask=H_mask)


@triton.jit
def _gt_bwd_dst_pass(
    Q_ptr,
    K_ptr,  # (fp32 LN(k) * gamma_k rows if K_PRENORM)
    V_ptr,
    E_ptr,
    M_ptr,  # [N_dst, 2, H] fp32 (m, 1 / l) saved by the forward
    ROW_ptr,  # [M] (edge -> src)
    COLPTR_ptr,  # [N_dst + 1]
    D_OUT_ptr,  # [N_dst * H * C]
    D_Q_ptr,  # OUT
    D_E_ptr,  # OUT [M * H * C] per-edge dE; stores are contiguous in CSC order here
    ALPHA_ptr,  # OUT fp32 per-edge alpha in CSR order (row stride AS), for the src pass
    DS_ptr,  # OUT fp32 per-edge dS (alpha folded in) in CSR order (row stride AS), for the src pass
    CSRPOS_ptr,  # [M] CSC edge id -> CSR slot; makes the src pass's reads contiguous
    GQ_ptr,  # [C] fp32 (QK_NORM only, as are the next three)
    GK_ptr,  # [C] fp32
    KSTAT_ptr,  # [N_src, 2, H] fp32 (mean, rstd) of the k rows (K_STATS only)
    QSTAT_ptr,  # OUT [N_dst, 2, H] fp32 (mean, rstd) of the q rows, for the src pass
    DGQ_ptr,  # [DG_SLOTS or N_dst, C] fp32 zeroed dgamma_q accumulators (program p adds into slot p % DG_SLOTS)
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    out_dtype: tl.constexpr,
    QK_NORM: tl.constexpr = False,
    EPS: tl.constexpr = 1e-5,
    K_PRENORM: tl.constexpr = False,
    K_STATS: tl.constexpr = False,
    BLOCK_E2: tl.constexpr = 4,
    EV_STREAM: tl.constexpr = "",  # cache policy of the once-touched per-edge e / dE rows
    LOOP_STAGES: tl.constexpr = 1,  # software-pipelining depth of the edge loop
    DG_SLOTS: tl.constexpr = 1,  # 0: one slot per program (deterministic)
    UNROLL: tl.constexpr = 1,
    AS: tl.constexpr = 0,  # per-edge stride (elements) of the ALPHA / DS rows
):
    """Backward over each dst node's in-edges: dQ, dE and the per-edge (alpha, dS) handoff."""
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    dst_idx = tl.program_id(0).to(tl.int64)
    if dst_idx >= N_dst:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)

    qk_scale_grad: tl.constexpr = 1.0 / tl.sqrt(float(C))
    qk_scale: tl.constexpr = (1.0 / tl.sqrt(float(C))) * 1.44269504089
    dst_off = dst_idx * H * C + H_C_off

    neigh_start = tl.load(COLPTR_ptr + dst_idx)
    neigh_end = tl.load(COLPTR_ptr + dst_idx + 1)
    num_edges = neigh_end - neigh_start

    if num_edges == 0:
        # no incident edges: dQ = 0, and there are no per-edge outputs to write
        tl.store(D_Q_ptr + dst_off, tl.zeros((H_pad * C_pad,), dtype=out_dtype), mask=H_C_mask)
        return

    h_off = tl.arange(0, H_pad)
    d_out = tl.load(D_OUT_ptr + dst_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))

    q = tl.load(Q_ptr + dst_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    if QK_NORM:
        c_off = tl.arange(0, C_pad)
        C_mask = _c_mask(C, C_pad)
        gq = tl.load(GQ_ptr + c_off, mask=C_mask, other=0.0)[None, :]
        gk = tl.load(GK_ptr + c_off, mask=C_mask, other=0.0)[None, :]
        q_mean = tl.sum(q, axis=-1) / C
        q_xhat, q_rstd = _ln_rows(q, C, C_pad, EPS)
        tl.store(QSTAT_ptr + dst_idx * 2 * H + h_off, q_mean, mask=H_mask)
        tl.store(QSTAT_ptr + dst_idx * 2 * H + H + h_off, q_rstd, mask=H_mask)
        q = q_xhat * gq
    # D = <d_out, out> = sum_i alpha_i dalpha_i / sum_i alpha_i is built in the same loop
    # from the very alphas used for dS, so no fp32 copy of the forward output is saved.
    # dq = sum_i alpha_i (dalpha_i - D) ke_i is the alpha-weighted covariance of dalpha and
    # ke. It is accumulated with Welford's update around the running weighted means of both,
    # so it carries only their spread: an offset shared by all values or by all keys does not
    # cost precision, and a node with a single edge gets exactly zero.
    acc_a = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    ke_mean = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    l_sum = tl.zeros((H_pad,), dtype=tl.float32)
    d_mean = tl.zeros((H_pad,), dtype=tl.float32)

    # m_j and 1 / l_j are per-destination, so they are loaded once instead of on every edge
    m_j = tl.load(M_ptr + dst_idx * 2 * H + h_off, mask=H_mask, other=0.0)
    inv_l = tl.load(M_ptr + dst_idx * 2 * H + H + h_off, mask=H_mask, other=0.0)
    edge_ptr = E_ptr + neigh_start * H * C + H_C_off  # pointer to first edge_attr
    e_idx = neigh_start  # first edge index

    for i in tl.range(0, num_edges, num_stages=LOOP_STAGES, loop_unroll_factor=UNROLL):
        e_raw = tl.load(edge_ptr, mask=H_C_mask, other=0.0, eviction_policy=EV_STREAM)
        src_i = tl.load(ROW_ptr + e_idx)
        src_off = src_i * H * C + H_C_off
        k_raw = tl.load(K_ptr + src_off, mask=H_C_mask, other=0.0)
        v_raw = tl.load(V_ptr + src_off, mask=H_C_mask, other=0.0)
        if K_STATS:
            ks_mean = tl.load(KSTAT_ptr + src_i * 2 * H + h_off, mask=H_mask, other=0.0)
            ks_rstd = tl.load(KSTAT_ptr + src_i * 2 * H + H + h_off, mask=H_mask, other=0.0)
        e = e_raw.to(tl.float32).reshape((H_pad, C_pad))
        k = k_raw.to(tl.float32).reshape((H_pad, C_pad))
        if QK_NORM and K_STATS:  # the exact _ln_rows arithmetic, stats precomputed
            k = (k - ks_mean[:, None]) * ks_rstd[:, None] * gk
        elif QK_NORM and not K_PRENORM:
            k_n, _k_rstd = _ln_rows(k, C, C_pad, EPS)
            k = k_n * gk

        ke = k + e
        # raw score, and alpha exactly as the forward had it
        s_ij = tl.sum(q * ke, axis=-1)
        alpha_ij = tl.math.exp2((s_ij - m_j) * qk_scale) * inv_l

        v = v_raw.to(tl.float32).reshape((H_pad, C_pad))
        ve = v + e

        dalpha = tl.sum(d_out * ve, axis=-1)
        # Hand (alpha, dalpha) over to the src pass in CSR slots (the second loop below
        # turns dalpha into dS): the scattered store is fire-and-forget here, whereas a
        # scattered load would sit on the critical path of the latency-bound src pass. Storing
        # before the per-channel updates keeps fewer registers live through them.
        pos = tl.load(CSRPOS_ptr + e_idx)
        tl.store(ALPHA_ptr + pos * AS + h_off, alpha_ij, mask=H_mask)
        tl.store(DS_ptr + pos * AS + h_off, dalpha, mask=H_mask)

        # Welford update; weight = alpha / l_sum and rest = 1 - weight, formed from the weights
        # themselves because rest is tiny where attention is nearly one-hot. Sums below the
        # smallest normal fp32 are ignored, as their inverse can overflow. Both branches give
        # the same values; the operation order is the fastest one measured for each.
        dalpha_c = dalpha - d_mean
        at = alpha_ij * dalpha_c
        l_prev = l_sum
        l_sum += alpha_ij
        if QK_NORM:
            usable = l_sum > 1.2e-38
            weight = tl.where(usable, alpha_ij / l_sum, 0.0)
            rest = tl.where(usable, l_prev / l_sum, 0.0)
            ke_c = ke - ke_mean
            acc_a += (at * rest)[:, None] * ke_c
            ke_mean += weight[:, None] * ke_c
            d_mean += dalpha_c * weight
        else:
            inv_l_sum = tl.where(l_sum > 1.2e-38, 1.0 / l_sum, 0.0)
            ke_c = ke - ke_mean
            acc_a += (at * (l_prev * inv_l_sum))[:, None] * ke_c
            ke_mean += (alpha_ij * inv_l_sum)[:, None] * ke_c
            d_mean += at * inv_l_sum

        edge_ptr += H * C
        e_idx += 1

    dq = acc_a * qk_scale_grad

    # Second, light loop: finalise dS = alpha (dalpha - D) for the src pass and write
    # dE = alpha d_out + dS q / sqrt(C) (contiguous in CSC order). The (alpha, dalpha)
    # reads are this program's own L2-hot stores. BLOCK_E2 edges per step (statically
    # unrolled, masked): their loads and stores are independent, so a step keeps
    # BLOCK_E2 chains in flight.
    tl.debug_barrier()
    q_s = q * qk_scale_grad
    for i0 in range(0, num_edges, BLOCK_E2):
        for j in tl.static_range(BLOCK_E2):
            ok = i0 + j < num_edges
            pos = tl.load(CSRPOS_ptr + neigh_start + i0 + j, mask=ok, other=0)
            alpha_ij = tl.load(ALPHA_ptr + pos * AS + h_off, mask=ok & H_mask, other=0.0)
            dS = alpha_ij * (tl.load(DS_ptr + pos * AS + h_off, mask=ok & H_mask, other=0.0) - d_mean)
            tl.store(DS_ptr + pos * AS + h_off, dS, mask=ok & H_mask)
            dV_edge = alpha_ij[:, None] * d_out
            dK_edge = dS[:, None] * q_s
            tl.store(
                D_E_ptr + (neigh_start + i0 + j) * H * C + H_C_off,
                (dV_edge + dK_edge).to(out_dtype).reshape(H_pad * C_pad),
                mask=ok & H_C_mask,
                eviction_policy=EV_STREAM,
            )

    if QK_NORM:
        # LayerNorm backward: dq = rstd * (g*dqh - mean(g*dqh) - xhat*mean(g*dqh*xhat))
        tl.atomic_add(
            DGQ_ptr + (dst_idx % DG_SLOTS if DG_SLOTS > 0 else dst_idx) * C + c_off,
            tl.sum(dq * q_xhat, axis=0),
            mask=c_off < C,
            sem="relaxed",
        )
        gdy = dq * gq
        c1 = tl.sum(gdy, axis=-1) / C
        c2 = tl.sum(gdy * q_xhat, axis=-1) / C
        dq = q_rstd[:, None] * (gdy - c1[:, None] - q_xhat * c2[:, None])

    tl.store(D_Q_ptr + dst_off, dq.to(out_dtype).reshape(H_pad * C_pad), mask=H_C_mask)


@triton.jit
def _gt_bwd_src_pass(
    Q_ptr,  # [N_dst * H * C]
    ROWPTR_ptr,  # [N_src+1]
    EDGE_DST_ptr,  # [M] dst node per CSR slot (contiguous reads)
    ALPHA_ptr,  # fp32 per-edge alpha from the dst pass, CSR order (row stride AS)
    DS_ptr,  # fp32 per-edge dS (alpha folded in) from the dst pass, CSR order (row stride AS)
    D_OUT_ptr,  # [N_dst * H * C]
    D_K_ptr,  # OUT [N_src * H * C]
    D_V_ptr,  # OUT [N_src * H * C]
    K_ptr,  # [N_src, H, C] (QK_NORM only, as are the next four)
    GQ_ptr,  # [C] fp32
    GK_ptr,  # [C] fp32
    QSTAT_ptr,  # [N_dst, 2, H] fp32 (mean, rstd) of the q rows, from the dst pass
    DGK_ptr,  # [DG_SLOTS or N_src, C] fp32 zeroed dgamma_k accumulators (slot = program % DG_SLOTS)
    N_src,
    H: tl.constexpr,
    C: tl.constexpr,
    out_dtype: tl.constexpr,
    BLOCK_E: tl.constexpr,
    QK_NORM: tl.constexpr = False,
    EPS: tl.constexpr = 1e-5,
    DG_SLOTS: tl.constexpr = 1,  # 0: one slot per program (deterministic)
    AS: tl.constexpr = 0,  # per-edge stride (elements) of the ALPHA / DS rows
):
    """Accumulate dK and dV per source node from the dst pass's per-edge (alpha, dS).

    Everything this pass needs is precomputed by ``_gt_bwd_dst_pass``, so it only
    gathers the dst-side ``q``/``d_out`` rows and streams ``alpha``/``dS`` in CSR
    order. ``dE`` is written by the dst pass, where those stores are contiguous.
    With QK_NORM the k LayerNorm backward runs as an epilogue on the accumulated dK.
    """
    # The offset of a node's values reaches 2**31 on large graphs, so the node number is 64-bit.
    src_idx = tl.program_id(0).to(tl.int64)
    if src_idx >= N_src:
        return

    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)

    start = tl.load(ROWPTR_ptr + src_idx)
    end = tl.load(ROWPTR_ptr + src_idx + 1)
    num_edges = end - start

    src_off = src_idx * H * C + H_C_off

    if num_edges == 0:
        zeros = tl.zeros((H_pad * C_pad,), dtype=out_dtype)
        tl.store(D_K_ptr + src_off, zeros, mask=H_C_mask)
        tl.store(D_V_ptr + src_off, zeros, mask=H_C_mask)
        return

    accK = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    accV = tl.zeros((H_pad, C_pad), dtype=tl.float32)

    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))
    h_off = tl.arange(0, H_pad)
    if QK_NORM:
        c_off = tl.arange(0, C_pad)
        C_mask = _c_mask(C, C_pad)
        gq = tl.reshape(tl.load(GQ_ptr + c_off, mask=C_mask, other=0.0), (1, 1, C_pad))

    # Tiled over the source node's edge list: this kernel launches few programs, each
    # running a long serial chain of indirect gathers (edge_dst -> q/d_out row), and
    # tiling lets BLOCK_E of those gathers be in flight at once. The forward and dst
    # passes are already bandwidth-saturated and gain nothing from the same treatment,
    # but this one runs well below the HBM floor.
    num_tiles = (num_edges + BLOCK_E - 1) // BLOCK_E
    for t in range(num_tiles):
        csr_slots = start + t * BLOCK_E + tl.arange(0, BLOCK_E)
        e_mask = csr_slots < end
        dst = tl.load(EDGE_DST_ptr + csr_slots, mask=e_mask, other=0)

        # [BLOCK_E, H_pad * C_pad] gathers of the dst-side rows
        row_offs = dst[:, None] * H * C + H_C_off[None, :]
        row_mask = _rows_mask(e_mask, H_C_mask, H != H_pad or C != C_pad)
        ah_mask = _rows_mask(e_mask, H_mask, H != H_pad)

        q = tl.load(Q_ptr + row_offs, mask=row_mask, other=0.0).to(tl.float32).reshape((BLOCK_E, H_pad, C_pad))
        if QK_NORM:
            st_offs = dst[:, None] * 2 * H + h_off[None, :]
            q_mean = tl.load(QSTAT_ptr + st_offs, mask=ah_mask, other=0.0)
            q_rstd = tl.load(QSTAT_ptr + st_offs + H, mask=ah_mask, other=0.0)
            q = (q - tl.reshape(q_mean, (BLOCK_E, H_pad, 1))) * tl.reshape(q_rstd, (BLOCK_E, H_pad, 1)) * gq

        # contiguous streaming reads (CSR order); masked-off lanes contribute zero
        ah_offs = csr_slots[:, None] * AS + h_off[None, :]
        alpha_ij = tl.load(ALPHA_ptr + ah_offs, mask=ah_mask, other=0.0)
        dS = tl.load(DS_ptr + ah_offs, mask=ah_mask, other=0.0)

        accK += tl.sum(tl.reshape(dS, (BLOCK_E, H_pad, 1)) * q, axis=0) * qk_scale
        d_out = tl.load(D_OUT_ptr + row_offs, mask=row_mask, other=0.0).to(tl.float32).reshape((BLOCK_E, H_pad, C_pad))
        accV += tl.sum(tl.reshape(alpha_ij, (BLOCK_E, H_pad, 1)) * d_out, axis=0)

    if QK_NORM:
        gk = tl.load(GK_ptr + c_off, mask=C_mask, other=0.0)[None, :]
        k = tl.load(K_ptr + src_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
        k_xhat, k_rstd = _ln_rows(k, C, C_pad, EPS)
        tl.atomic_add(
            DGK_ptr + (src_idx % DG_SLOTS if DG_SLOTS > 0 else src_idx) * C + c_off,
            tl.sum(accK * k_xhat, axis=0),
            mask=c_off < C,
            sem="relaxed",
        )
        gdy = accK * gk
        c1 = tl.sum(gdy, axis=-1) / C
        c2 = tl.sum(gdy * k_xhat, axis=-1) / C
        accK = k_rstd[:, None] * (gdy - c1[:, None] - k_xhat * c2[:, None])

    # write final accumulated per-src grads
    tl.store(D_K_ptr + src_off, accK.to(out_dtype).reshape(H_pad * C_pad), mask=H_C_mask)
    tl.store(D_V_ptr + src_off, accV.to(out_dtype).reshape(H_pad * C_pad), mask=H_C_mask)


@triton.jit
def _ln_k_prenorm(K_ptr, GK_ptr, KN_ptr, H: tl.constexpr, C: tl.constexpr, EPS: tl.constexpr):
    """KN = LN(K) * gamma_k in fp32, one program per src row.

    These are the exact values the attention kernels would otherwise recompute on every gather of the row.
    """
    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    _H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)
    off = tl.program_id(0).to(tl.int64) * H * C + H_C_off
    k = tl.load(K_ptr + off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    gk = tl.load(GK_ptr + tl.arange(0, C_pad), mask=_c_mask(C, C_pad), other=0.0)[None, :]
    k_n, _k_rstd = _ln_rows(k, C, C_pad, EPS)
    tl.store(KN_ptr + off, (k_n * gk).reshape(H_pad * C_pad), mask=H_C_mask)


@triton.jit
def _ln_k_stats(K_ptr, KSTAT_ptr, H: tl.constexpr, C: tl.constexpr, EPS: tl.constexpr):
    """KSTAT[src] = (mean, rstd) of each k head row, exactly as _ln_rows has them."""
    H_pad: tl.constexpr = triton.next_power_of_2(H)
    C_pad: tl.constexpr = triton.next_power_of_2(C)
    H_mask, H_C_mask, H_C_off = build_masks_and_offsets(H, C, H_pad, C_pad)
    row = tl.program_id(0).to(tl.int64)
    k = tl.load(K_ptr + row * H * C + H_C_off, mask=H_C_mask, other=0.0).to(tl.float32).reshape((H_pad, C_pad))
    mean = tl.sum(k, axis=-1) / C
    _k_n, rstd = _ln_rows(k, C, C_pad, EPS)
    h_off = tl.arange(0, H_pad)
    tl.store(KSTAT_ptr + row * 2 * H + h_off, mean, mask=H_mask)
    tl.store(KSTAT_ptr + row * 2 * H + H + h_off, rstd, mask=H_mask)


#################
# Kernel launch #
#################

# dGamma: each program atomically adds its [C] partial into slot pid % DG_SLOTS of a
# small zeroed buffer (summed after): spread enough that the fp32 atomics don't
# serialise, without an [N, C] partials round trip through HBM. The summation order,
# and hence the last bits of dgamma, is not deterministic; under
# torch.use_deterministic_algorithms every program gets its own slot instead (one add
# onto zero each, then a deterministic sum), at the cost of [N, C] fp32 partials.
DG_SLOTS = 2048


def _torch_dtype_to_triton(dtype):
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float32:
        return tl.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def _k_prenorm(k: Tensor, gk: Optional[Tensor], eps: float, num_edges: int):
    """Per-src-row k LayerNorm precompute, when keys are gathered often enough to amortise it.

    Returns (kn, kstat): kn = fp32 LN(k) * gk rows (mean src degree >= 16), or kstat = fp32
    (mean, rstd) [N_src, 2, H] (mean src degree 4..16); (None, None) means the kernels
    normalise each k row as it is gathered. All three give the same values. Up to degree
    16 the stats (low-precision k gathers plus an elementwise normalise) beat the fp32
    rows (twice the gather bytes, no math); beyond, the saved math wins.
    """
    N_src, H, C = k.shape
    if gk is None or num_edges < 4 * N_src:
        return None, None
    if num_edges < 16 * N_src:
        kstat = torch.empty((N_src, 2, H), device=k.device, dtype=torch.float32)
        _ln_k_stats[(N_src,)](k, kstat, H, C, eps)
        return None, kstat
    kn = torch.empty(k.shape, device=k.device, dtype=torch.float32)
    _ln_k_prenorm[(N_src,)](k, gk, kn, H, C, eps)
    return kn, None


def _attn_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    row: Tensor,
    colptr: Tensor,
    gq: Optional[Tensor] = None,
    gk: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Launch the forward; with gq/gk the attention runs on LN(q) * gq, LN(k) * gk.

    Returns (out in q.dtype, m). The backward needs only m: it rebuilds <d_out, out>
    from the alphas, so no fp32 copy of the output is kept.
    """
    q, k, v, e = (x.contiguous() for x in (q, k, v, e))
    row, colptr = row.contiguous(), colptr.contiguous()
    qk_norm = gq is not None

    N_dst, H, C = q.shape
    M_edges = row.shape[0]
    out = torch.empty_like(q)
    m = torch.empty((N_dst, 2, H), device=q.device, dtype=torch.float32)
    kn, kstat = _k_prenorm(k, gk, eps, M_edges)
    # The heuristics below follow the mean degrees (shape-derived, no host sync).
    # Evict-first on the once-read e rows keeps them from pushing the gathered k/v out
    # of L2; measured to pay at dst degree >= 4 only.
    stream_ev = "evict_first" if M_edges >= 4 * N_dst else ""
    # Loop pipelining in the forward measured a win only without qk-norm at moderate
    # dst degree (processor-like graphs); elsewhere neutral to +2.5%.
    fwd_stages = 3 if not qk_norm and 4 * N_dst <= M_edges < 16 * N_dst else 1
    _gt_fwd[(N_dst,)](
        q,
        k if kn is None else kn,
        v,
        e,
        m,
        row,
        colptr,
        out,
        gq if qk_norm else q,
        gk if qk_norm else q,
        q if kstat is None else kstat,
        N_dst,
        H,
        C,
        _torch_dtype_to_triton(q.dtype),
        QK_NORM=qk_norm,
        EPS=eps,
        K_PRENORM=kn is not None,
        K_STATS=kstat is not None,
        # prefetch pays only where each gather carries LayerNorm work to hide it behind
        PREFETCH=qk_norm and kn is None and kstat is None,
        EV_STREAM=stream_ev,
        LOOP_STAGES=fwd_stages,
        UNROLL=2 if not qk_norm and M_edges >= 16 * N_dst else 1,
    )
    return out, m


def _attn_backward(
    d_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    m: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
    gq: Optional[Tensor] = None,
    gk: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
    """Launch the two backward passes. Returns (dQ, dK, dV, dE, dGq, dGk); dGq/dGk are None without qk-norm."""
    d_out = d_out.contiguous()
    qk_norm = gq is not None
    out_dtype = _torch_dtype_to_triton(d_out.dtype)

    N_dst, H, C = q.shape
    N_src = k.shape[0]
    M_edges = row.shape[0]
    dQ = torch.empty_like(q)
    dK = torch.empty_like(k)
    dV = torch.empty_like(v)
    dE = torch.empty_like(e)
    # Per-edge (alpha, dS) handoff from the dst pass to the src pass. The dst pass
    # computes both anyway, which lets the src pass drop its k/v/e/m loads and its
    # recomputation of the scores. Kept in CSR order so the src pass reads them as a
    # contiguous stream, and interleaved [M, 2, H] so an edge's pair shares a cache line.
    # This costs 2 * M * H fp32, i.e. 2/C of the dE allocated above.
    ad = torch.empty((M_edges, 2, H), device=q.device, dtype=torch.float32)
    alpha_e, dS_e, a_stride = ad[:, 0], ad[:, 1], 2 * H
    if qk_norm:
        q_stat = torch.empty((N_dst, 2, H), device=q.device, dtype=torch.float32)
        # atomics from ~1e6 programs onto just C addresses would serialise (see DG_SLOTS)
        deterministic = torch.are_deterministic_algorithms_enabled()
        dg_slots = 0 if deterministic else DG_SLOTS
        dgq_part = torch.zeros((N_dst if deterministic else DG_SLOTS, C), device=q.device, dtype=torch.float32)
        dgk_part = torch.zeros((N_src if deterministic else DG_SLOTS, C), device=q.device, dtype=torch.float32)
    else:
        q_stat = dgq_part = dgk_part = gq = gk = alpha_e  # unused dummies
        dg_slots = 1

    # qk-norm adds per-row LayerNorm work and registers: at low dst degree the dst pass
    # is occupancy-bound and does better with 2 warps per program.
    dst_warps = 2 if qk_norm and M_edges < 8 * N_dst else 4
    kn, kstat = _k_prenorm(k, gk if qk_norm else None, eps, M_edges)
    # Edge-blocked (alpha, dS, dE) epilogue loop; a lone [4, H, C] dE tile only adds
    # registers at degree ~3 (spills at 2 warps / C=128).
    dst_block_e2 = 4 if M_edges >= 4 * N_dst else 1
    stream_ev = "evict_first" if M_edges >= 4 * N_dst else ""  # as in _attn_forward
    # Register caps (ptxas maxnreg), measured per variant: they buy occupancy for these
    # latency-bound loops. None = compiler default.
    if qk_norm:
        dst_regs = 128 if dst_warps == 2 else (72 if kn is None and kstat is None else None)
    else:
        dst_regs = 72 if M_edges < 4 * N_dst else None
    # Triton's loop pipelining (3 stages; it also beats a hand-written next-edge
    # prefetch here) pays except for qk-norm at dst degree < 4.
    dst_stages = 1 if qk_norm and M_edges < 4 * N_dst else 3

    # Pass A: destination nodes (computes dQ and dE, and emits the per-edge handoff)
    _gt_bwd_dst_pass[(N_dst,)](
        q,
        k if kn is None else kn,
        v,
        e,
        m,
        row,
        colptr,
        d_out,
        dQ,
        dE,
        alpha_e,
        dS_e,
        csr_pos,
        gq,
        gk,
        q if kstat is None else kstat,
        q_stat,
        dgq_part,
        N_dst,
        H,
        C,
        out_dtype,
        QK_NORM=qk_norm,
        EPS=eps,
        K_PRENORM=kn is not None,
        K_STATS=kstat is not None,
        BLOCK_E2=dst_block_e2,
        EV_STREAM=stream_ev,
        LOOP_STAGES=dst_stages,
        DG_SLOTS=dg_slots,
        # 2x unrolled edge loop: measured -2% without qk-norm at dst degree >= 16 only
        UNROLL=2 if not qk_norm and M_edges >= 16 * N_dst else 1,
        AS=a_stride,
        num_warps=dst_warps,
        maxnreg=dst_regs,
    )
    del kn, kstat

    # Pass B: source nodes (accumulate dK, dV)
    # The tile width follows the mean source degree: high-degree sources are few
    # programs with long gather chains and profit from concurrent gathers, whereas at
    # degree ~1 the masked-off lanes are pure overhead.
    src_block_e = 4 if M_edges >= 4 * N_src else 1
    src_warps = 1 if qk_norm and src_block_e == 1 else 4
    src_regs = 96 if not qk_norm and src_block_e == 4 else None
    _gt_bwd_src_pass[(N_src,)](
        q,
        rowptr,
        edge_dst_csr,
        alpha_e,
        dS_e,
        d_out,
        dK,
        dV,
        k,
        gq,
        gk,
        q_stat,
        dgk_part,
        N_src,
        H,
        C,
        out_dtype,
        BLOCK_E=src_block_e,
        QK_NORM=qk_norm,
        EPS=eps,
        DG_SLOTS=dg_slots,
        AS=a_stride,
        num_warps=src_warps,
        maxnreg=src_regs,
    )
    dGq = dgq_part.sum(0) if qk_norm else None
    dGk = dgk_part.sum(0) if qk_norm else None
    return dQ, dK, dV, dE, dGq, dGk


#########################################
# PyTorch Custom Operator for Triton GT #
#########################################
# These functions wrap the Triton kernels in PyTorch custom ops,
# so that they can be used in a PyTorch autograd graph and compiled with torch.compile.
# They include '_fake' versions which just do the relevant memory allocations
# and return empty tensors, for use in torch.compile tracing.
# The '_setup_context' function saves the necessary tensors for the backward pass.
# for more details on pytorch custom ops see https://docs.pytorch.org/tutorials/advanced/python_custom_ops_functional.html


@torch.library.custom_op("anemoi::graph_transformer_attention", mutates_args=(), device_types="cuda")
def graph_transformer_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
) -> tuple[Tensor, Tensor]:
    """Opaque custom op wrapping the Triton GraphTransformer attention.

    Returns
    -------
    out : Tensor
        Attention output in ``q.dtype``.
    m : Tensor
        Float32 [N_dst, 2, H] softmax state (largest raw score, 1 / sum), kept for the backward pass.
    """
    return _attn_forward(q, k, v, e, row, colptr)


@graph_transformer_attention.register_fake
def _graph_transformer_attention_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
) -> tuple[Tensor, Tensor]:
    N_dst, H, C = q.shape
    out = torch.empty((N_dst, H, C), device=q.device, dtype=q.dtype)
    m = torch.empty((N_dst, 2, H), device=q.device, dtype=torch.float32)
    return out, m


@torch.library.custom_op("anemoi::graph_transformer_attention_backward", mutates_args=(), device_types="cuda")
def graph_transformer_attention_backward(
    d_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    m: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Opaque custom op wrapping the Triton GraphTransformer backward kernels.

    Registered as its own custom op so that AOTAutograd does not trace into the
    raw Triton kernel launches when compiling the backward graph.
    """
    dQ, dK, dV, dE, _, _ = _attn_backward(d_out, q, k, v, e, m, row, colptr, rowptr, edge_dst_csr, csr_pos)
    return dQ, dK, dV, dE


@graph_transformer_attention_backward.register_fake
def _graph_transformer_attention_backward_fake(
    d_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    m: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(e),
    )


def _graph_transformer_attention_backward(ctx, d_out, _d_m):
    # Only the gradient w.r.t. the user-facing ``out`` is used; ``m`` is an internal
    # saved tensor that is not consumed downstream.
    q, k, v, e, m, row, colptr, rowptr, edge_dst_csr, csr_pos = ctx.saved_tensors

    dQ, dK, dV, dE = graph_transformer_attention_backward(
        d_out, q, k, v, e, m, row, colptr, rowptr, edge_dst_csr, csr_pos
    )

    # Gradients for (q, k, v, e, row, colptr, rowptr, edge_dst_csr, csr_pos).
    return dQ, dK, dV, dE, None, None, None, None, None


def _graph_transformer_attention_setup_context(ctx, inputs, output):
    q, k, v, e, row, colptr, rowptr, edge_dst_csr, csr_pos = inputs
    _out, m = output

    # The forward op makes contiguous copies internally, but those are not the tensors
    # passed here (setup_context receives the original op inputs). Save contiguous
    # versions so the Triton backward kernels, which assume a contiguous layout, receive
    # contiguous inputs.
    q, k, v, e = (x.contiguous() for x in (q, k, v, e))
    row, colptr, rowptr, edge_dst_csr, csr_pos = (x.contiguous() for x in (row, colptr, rowptr, edge_dst_csr, csr_pos))

    ctx.save_for_backward(q, k, v, e, m, row, colptr, rowptr, edge_dst_csr, csr_pos)


graph_transformer_attention.register_autograd(
    _graph_transformer_attention_backward,
    setup_context=_graph_transformer_attention_setup_context,
)


# GraphTransformer attention with the QK LayerNorm fused in #
#############################################################
# out = attention(LN(q) * gamma_q, LN(k) * gamma_k, v, e): LayerNorm over the channels
# of each head (no bias, ``eps``), with [C] weights shared across heads and the edge
# features added to the *normalised* keys, as GraphTransformer blocks with qk_norm do it.
# q and k are normalised in registers (fp32) wherever a row is loaded, and the LayerNorm
# backward runs as an epilogue of the dst pass (dQ) and of the src pass (dK). Unlike the
# unfused AutocastLayerNorm path, the normalised q/k are never rounded to the input dtype.


@torch.library.custom_op("anemoi::graph_transformer_attention_qk_norm", mutates_args=(), device_types="cuda")
def graph_transformer_attention_qk_norm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    gamma_q: Tensor,
    gamma_k: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Opaque custom op wrapping the Triton GraphTransformer attention with fused QK LayerNorm.

    Returns
    -------
    out : Tensor
        Attention output in ``q.dtype``.
    m : Tensor
        Float32 [N_dst, 2, H] softmax state (largest raw score, 1 / sum), kept for the backward pass.
    """
    gq, gk = (g.float().contiguous() for g in (gamma_q, gamma_k))
    return _attn_forward(q, k, v, e, row, colptr, gq, gk, eps)


@graph_transformer_attention_qk_norm.register_fake
def _graph_transformer_attention_qk_norm_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    gamma_q: Tensor,
    gamma_k: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    N_dst, H, C = q.shape
    out = torch.empty((N_dst, H, C), device=q.device, dtype=q.dtype)
    m = torch.empty((N_dst, 2, H), device=q.device, dtype=torch.float32)
    return out, m


@torch.library.custom_op("anemoi::graph_transformer_attention_qk_norm_backward", mutates_args=(), device_types="cuda")
def graph_transformer_attention_qk_norm_backward(
    d_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    gamma_q: Tensor,
    gamma_k: Tensor,
    m: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Opaque custom op wrapping the Triton backward kernels with fused QK LayerNorm."""
    gq, gk = (g.float().contiguous() for g in (gamma_q, gamma_k))
    dQ, dK, dV, dE, dGq, dGk = _attn_backward(
        d_out, q, k, v, e, m, row, colptr, rowptr, edge_dst_csr, csr_pos, gq, gk, eps
    )
    return dQ, dK, dV, dE, dGq.to(gamma_q.dtype), dGk.to(gamma_k.dtype)


@graph_transformer_attention_qk_norm_backward.register_fake
def _graph_transformer_attention_qk_norm_backward_fake(
    d_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    e: Tensor,
    gamma_q: Tensor,
    gamma_k: Tensor,
    m: Tensor,
    row: Tensor,
    colptr: Tensor,
    rowptr: Tensor,
    edge_dst_csr: Tensor,
    csr_pos: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(e),
        torch.empty_like(gamma_q),
        torch.empty_like(gamma_k),
    )


def _graph_transformer_attention_qk_norm_backward(ctx, d_out, _d_m):
    q, k, v, e, gamma_q, gamma_k, m, row, colptr, rowptr, edge_dst_csr, csr_pos = ctx.saved_tensors

    dQ, dK, dV, dE, dGq, dGk = graph_transformer_attention_qk_norm_backward(
        d_out, q, k, v, e, gamma_q, gamma_k, m, row, colptr, rowptr, edge_dst_csr, csr_pos, ctx.eps
    )

    # Gradients for (q, k, v, e, gamma_q, gamma_k, row, colptr, rowptr, edge_dst_csr, csr_pos, eps).
    return dQ, dK, dV, dE, dGq, dGk, None, None, None, None, None, None


def _graph_transformer_attention_qk_norm_setup_context(ctx, inputs, output):
    q, k, v, e, gamma_q, gamma_k, row, colptr, rowptr, edge_dst_csr, csr_pos, eps = inputs
    _out, m = output

    # contiguous copies for the Triton backward kernels, as in the op without qk-norm
    q, k, v, e = (x.contiguous() for x in (q, k, v, e))
    row, colptr, rowptr, edge_dst_csr, csr_pos = (x.contiguous() for x in (row, colptr, rowptr, edge_dst_csr, csr_pos))

    ctx.eps = eps
    ctx.save_for_backward(q, k, v, e, gamma_q, gamma_k, m, row, colptr, rowptr, edge_dst_csr, csr_pos)


graph_transformer_attention_qk_norm.register_autograd(
    _graph_transformer_attention_qk_norm_backward,
    setup_context=_graph_transformer_attention_qk_norm_setup_context,
)


#######################
# Triton GT interface #
#######################


def graph_transformer_attention_conv(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    edges: Tensor,
    csc: tuple[Tensor, Tensor],
    reverse: tuple[Tensor, Tensor, Tensor, Tensor],
    gamma_q: Optional[Tensor] = None,
    gamma_k: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    """torch.compile-friendly GraphTransformer attention.

    With ``gamma_q``/``gamma_k`` ([C] LayerNorm weights) the query/key LayerNorm is fused
    into the attention kernels; ``query`` and ``key`` are then the un-normalised projections.
    """
    row, colptr = csc
    # edge_ids is only needed to build the two CSR-ordered tensors below
    rowptr, _edge_ids, edge_dst_csr, csr_pos = reverse
    if gamma_q is None:
        assert gamma_k is None, "gamma_q and gamma_k must be given together"
        out, _m = graph_transformer_attention(query, key, value, edges, row, colptr, rowptr, edge_dst_csr, csr_pos)
    else:
        assert gamma_k is not None, "gamma_q and gamma_k must be given together"
        out, _m = graph_transformer_attention_qk_norm(
            query, key, value, edges, gamma_q, gamma_k, row, colptr, rowptr, edge_dst_csr, csr_pos, eps
        )
    return out
