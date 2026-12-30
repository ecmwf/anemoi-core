# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Fused edge projection + graph-transformer attention (inference only, forward only).

Derivative of the ``_gt_fwd`` kernel in ``anemoi.models.triton.gt``.

``GraphTransformerBaseBlock`` computes ``edges = lin_edge(edge_attr)`` ([num_edges, heads*channels]),
writes it to memory, and the attention kernel reads it back. ``lin_edge`` is a ``Linear(K, heads*channels)``
with a tiny K (for example an edge length and two direction components), so every edge feature
is a small function of K numbers. This kernel loads ``W`` and ``b`` (a small, cache-resident tensor) and computes
``e = sum_k a_k * W_k + b`` on the fly, so the [num_edges, heads*channels] tensor is never created
(15 GB bf16 for 7.5M edges at 1024 channels).

Supports any edge dimension ``K <= FUSED_MAX_EDGE_DIM`` (unrolled), any heads/channels (padded to powers
of two), with or without bias. For bf16 queries the projection is rounded to bf16 like the GEMM it
replaces (``emulate_bf16``); float16 is not supported. Requires destination-sorted edges (CSC without permutation).
"""

import torch

from anemoi.models.triton.gt import build_masks_and_offsets, tl, triton

FUSED_MAX_EDGE_DIM = 16


@triton.jit
def _gt_fwd_fused_edges(
    Q_ptr,
    K_ptr,
    V_ptr,
    A_ptr,
    W_ptr,
    B_ptr,
    ROW_ptr,
    COLPTR_ptr,
    OUT_ptr,
    N_dst,
    H: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    EMUL_: tl.constexpr,
    out_ty: tl.constexpr,
):
    pid = tl.program_id(0)
    dst_idx = pid.to(tl.int64)  # int64: dst_idx*H*C overflows int32 for >2.09M destination nodes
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
        zeros = tl.zeros((H_pad * C_pad,), dtype=out_ty)
        tl.store(OUT_ptr + dst_off, zeros, mask=H_C_mask)
        return
    q = tl.load(Q_ptr + dst_off, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))
    # lin_edge weight [H*C, K] row-major, bias [H*C]; the weight columns are loop-invariant loads
    bb = tl.load(B_ptr + H_C_off, mask=H_C_mask).to(tl.float32)
    if EMUL_:
        bb = bb.to(tl.bfloat16).to(tl.float32)
    bb = bb.reshape((H_pad, C_pad))
    acc = tl.zeros((H_pad, C_pad), dtype=tl.float32)
    l_i = tl.zeros((H_pad,), dtype=tl.float32)
    m_i = tl.full((H_pad,), value=-float("inf"), dtype=tl.float32)
    e_idx = neigh_start
    qk_scale: tl.constexpr = 1.0 / tl.sqrt(float(C))
    for _ in range(num_edges):
        e = tl.zeros((H_pad, C_pad), dtype=tl.float32)
        for kk in tl.static_range(K):  # unrolled; summation order ((a0*w0 + a1*w1) + a2*w2) + b
            ak = tl.load(A_ptr + e_idx * K + kk).to(tl.float32)
            wk = tl.load(W_ptr + H_C_off * K + kk, mask=H_C_mask).to(tl.float32)
            if EMUL_:
                ak = ak.to(tl.bfloat16).to(tl.float32)
                wk = wk.to(tl.bfloat16).to(tl.float32)
            e = e + ak * wk.reshape((H_pad, C_pad))
        e = e + bb
        if EMUL_:
            e = e.to(tl.bfloat16).to(tl.float32)
        src_idx = tl.load(ROW_ptr + e_idx)
        src_off = src_idx * H * C + H_C_off
        k = tl.load(K_ptr + src_off, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))
        v = tl.load(V_ptr + src_off, mask=H_C_mask).to(tl.float32).reshape((H_pad, C_pad))
        k_e = k + e
        v_e = v + e
        qk = tl.sum(q * k_e, axis=-1) * qk_scale
        m_ij = tl.maximum(m_i, qk)
        alpha_ij = tl.exp(qk - m_ij)
        correction = tl.exp(m_i - m_ij)
        acc = acc * correction[:, None]
        l_i = l_i * correction
        acc = acc + alpha_ij[:, None] * v_e
        l_i = l_i + alpha_ij
        m_i = m_ij
        e_idx += 1
    acc = acc / l_i[:, None]
    tl.store(OUT_ptr + dst_off, acc.to(out_ty).reshape(H_pad * C_pad), mask=H_C_mask)


# Only these query dtypes are supported: the bf16 rounding of the projection (``emulate_bf16``) is only
# defined for bf16, and fp16 would silently be treated like bf16.
_TL_DTYPES = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16}


@torch.library.custom_op("anemoi::graph_transformer_attention_fused_edges", mutates_args=(), device_types="cuda")
def graph_transformer_attention_fused_edges(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    row: torch.Tensor,
    colptr: torch.Tensor,
    emulate_bf16: bool,
) -> torch.Tensor:
    """Attention over CSC-ordered edges with the edge projection computed in-kernel.

    Parameters
    ----------
    q, k, v : Tensor
        [num_nodes, heads, channels]; ``q`` is the destination side.
    a : Tensor
        Raw edge attributes [num_edges, K] in destination-sorted (CSC) order.
    w, b : Tensor
        ``lin_edge`` weight [heads*channels, K] and bias [heads*channels].
    row, colptr : Tensor
        int64 CSC arrays: source node per edge, and per-destination edge offsets
        (absolute, so a destination range can be passed as ``colptr[d0:d1 + 1]``).
    emulate_bf16 : bool
        Round the projection to bf16 like the bf16 GEMM it replaces; must be True for bf16 queries and False for float32.
    """
    assert row.dtype == torch.int64 and colptr.dtype == torch.int64, "row/colptr must be int64"
    assert q.dtype in _TL_DTYPES, f"query dtype {q.dtype} is not supported, use float32 or bfloat16"
    assert emulate_bf16 == (q.dtype == torch.bfloat16), "emulate_bf16 must be set exactly for bfloat16 queries"
    q, k, v, a, w, b, row, colptr = (x.contiguous() for x in (q, k, v, a, w, b, row, colptr))
    n_dst, H, C = q.shape
    assert a.ndim == 2 and w.shape == (H * C, a.shape[1]) and b.shape == (H * C,), (
        f"edge/weight shapes {tuple(a.shape)} {tuple(w.shape)} {tuple(b.shape)} do not match H*C={H * C}"
    )
    out = torch.empty((n_dst, H, C), device=q.device, dtype=q.dtype)
    if n_dst == 0:  # a chunk without destination nodes: an empty launch grid is invalid
        return out
    with torch.cuda.device(q.device):
        _gt_fwd_fused_edges[(n_dst,)](
            q, k, v, a, w, b, row, colptr, out, n_dst, H, C, a.shape[1], emulate_bf16, _TL_DTYPES[q.dtype]
        )
    return out


@graph_transformer_attention_fused_edges.register_fake
def _(q, k, v, a, w, b, row, colptr, emulate_bf16):
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


def supports_fused_edges(edge_dim: int) -> bool:
    """Whether the fused kernel can handle a ``lin_edge`` with ``edge_dim`` input features."""
    return 1 <= edge_dim <= FUSED_MAX_EDGE_DIM
