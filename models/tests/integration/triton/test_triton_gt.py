# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Tuple

import pytest
import torch
import torch.nn.functional as F

from anemoi.models.layers.conv import GraphTransformerConv
from anemoi.models.triton.utils import edge_index_to_csc, is_triton_available

if is_triton_available():
    from anemoi.models.triton.gt import (
        graph_transformer_attention,
        graph_transformer_attention_conv,
        graph_transformer_attention_qk_norm,
    )


@pytest.fixture(autouse=True)
def setup_torch():
    """Skip when CUDA/Triton are unavailable and set up torch defaults for each test.

    The default device and dtype apply only while the test runs, so tests collected after this file
    in the same process still start from torch's defaults.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not is_triton_available():
        pytest.skip("Triton not available")
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with torch.device("cuda"):
            yield
    finally:
        torch.set_default_dtype(dtype)


def build_bipartite_graph(n_src: int, n_dst: int) -> Tuple[torch.Tensor, int]:
    """Build random bipartite graph and return edge_index and number of edges."""
    edges = []
    for dst in range(n_dst):
        deg = torch.randint(0, n_src, (1,)).item()
        srcs = torch.randperm(n_src)[:deg]
        edges.extend([(src.item(), dst) for src in srcs])

    edge_index = torch.tensor(edges, dtype=torch.long).t()
    return edge_index, edge_index.shape[1]


def build_regular_bipartite_graph(n_src: int, n_dst: int, degree: int) -> Tuple[torch.Tensor, int]:
    """Build a bipartite graph where every dst node has exactly ``degree`` in-edges.

    Unlike ``build_bipartite_graph`` the edge count is deterministic, which pins down
    the mean source degree and hence the tile width the backward src pass selects.
    """
    edges = [(src, dst) for dst in range(n_dst) for src in torch.randperm(n_src)[:degree].tolist()]
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    return edge_index, edge_index.shape[1]


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src,n_dst,h,d",
    [
        (4, 10, 2, 4),
        (4, 10, 6, 4),  # tests num_heads != pow_of_2
        (4, 10, 2, 6),  # tests  num_channels != pow_of_2
        (4, 10, 6, 6),  # tests num_heads * num_channels != pow_of_2
    ],
)
def test_graph_transformer_forward(n_src: int, n_dst: int, h: int, d: int):
    """Test forward pass of Triton GT."""
    edge_index, m = build_bipartite_graph(n_src, n_dst)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)

    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr = torch.randn((m, h, d), requires_grad=True)

    edge_attr_csc = edge_attr[perm]
    out_triton = graph_transformer_attention_conv(query, key, value, edge_attr_csc, csc, reverse)

    # Verify output shape
    assert out_triton.shape == (n_dst, h, d), f"Expected shape {(n_dst, h, d)}, got {out_triton.shape}"

    # Verify output is not NaN or Inf
    assert torch.isfinite(out_triton).all(), "Output contains NaN or Inf"


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src,n_dst,h,d",
    [
        (4, 10, 2, 4),
    ],
)
def test_graph_transformer_backward(n_src: int, n_dst: int, h: int, d: int):
    """Test backward pass of Triton GT."""
    edge_index, m = build_bipartite_graph(n_src, n_dst)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)

    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr = torch.randn((m, h, d), requires_grad=True)

    edge_attr_csc = edge_attr[perm]
    out_triton = graph_transformer_attention_conv(query, key, value, edge_attr_csc, csc, reverse)
    loss = out_triton.pow(2).sum()
    loss.backward()

    # Verify gradients exist and are not NaN
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert key.grad is not None and torch.isfinite(key.grad).all()
    assert value.grad is not None and torch.isfinite(value.grad).all()
    assert edge_attr.grad is not None and torch.isfinite(edge_attr.grad).all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src,n_dst,h,d",
    [
        (4, 10, 2, 4),
        (4, 10, 6, 4),
        (4, 10, 2, 6),
        (4, 10, 6, 6),
    ],
)
def test_graph_transformer_vs_reference_forward(n_src: int, n_dst: int, h: int, d: int):
    """Test that triton Triton GT matches reference implementation."""
    edge_index, m = build_bipartite_graph(n_src, n_dst)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)

    # Custom implementation
    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr = torch.randn((m, h, d), requires_grad=True)

    edge_attr_csc = edge_attr[perm]
    out_triton = graph_transformer_attention_conv(query, key, value, edge_attr_csc, csc, reverse)

    # Reference pyg implementation
    gt_ref = GraphTransformerConv(out_channels=d)
    out_ref = gt_ref.forward(query, key, value, edge_attr, edge_index)

    tolerance = 1e-4
    torch.testing.assert_close(out_triton, out_ref, atol=tolerance, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src,n_dst,h,d",
    [
        (4, 10, 2, 4),
        (4, 10, 6, 4),
        (4, 10, 2, 6),
        (4, 10, 6, 6),
    ],
)
def test_graph_transformer_vs_reference_backward(n_src: int, n_dst: int, h: int, d: int):
    """Test that triton Triton GT matches reference implementation."""
    edge_index, m = build_bipartite_graph(n_src, n_dst)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)

    # Custom implementation
    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr = torch.randn((m, h, d), requires_grad=True)

    edge_attr_csc = edge_attr[perm]
    out_triton = graph_transformer_attention_conv(query, key, value, edge_attr_csc, csc, reverse)
    loss_triton = out_triton.pow(2).sum()
    loss_triton.backward()
    grads_triton = (query.grad.clone(), key.grad.clone(), value.grad.clone(), edge_attr.grad.clone())

    query.grad.zero_()
    key.grad.zero_()
    value.grad.zero_()
    edge_attr.grad.zero_()

    # Reference pyg implementation
    gt_ref = GraphTransformerConv(out_channels=d)
    out_ref = gt_ref.forward(query, key, value, edge_attr, edge_index)
    loss_ref = out_ref.pow(2).sum()
    loss_ref.backward()
    grads_ref = (query.grad.clone(), key.grad.clone(), value.grad.clone(), edge_attr.grad.clone())

    # Compare outputs and gradients
    tolerance = 1e-4
    torch.testing.assert_close(out_triton, out_ref, atol=tolerance, rtol=0)
    torch.testing.assert_close(grads_triton[0], grads_ref[0], atol=tolerance, rtol=0)  # queries
    torch.testing.assert_close(grads_triton[1], grads_ref[1], atol=tolerance, rtol=0)  # keys
    torch.testing.assert_close(grads_triton[2], grads_ref[2], atol=tolerance, rtol=0)  # values
    torch.testing.assert_close(grads_triton[3], grads_ref[3], atol=tolerance, rtol=0)  # edges


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src,n_dst,h,d",
    [
        (4, 10, 2, 4),
        (4, 10, 6, 4),
        (4, 10, 2, 6),
        (4, 10, 6, 6),
    ],
)
def test_graph_transformer_attention_opcheck(n_src: int, n_dst: int, h: int, d: int):
    """Check the ``graph_transformer_attention`` custom op is registered correctly.

    ``torch.library.opcheck`` validates the schema, fake/meta implementation and
    autograd registration of the operator.
    """
    edge_index, m = build_bipartite_graph(n_src, n_dst)
    (row, colptr), perm, (rowptr, _edge_ids, edge_dst_csr, csr_pos) = edge_index_to_csc(
        edge_index, num_nodes=(n_src, n_dst), reverse=True
    )

    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr_csc = torch.randn((m, h, d), requires_grad=True)

    torch.library.opcheck(
        graph_transformer_attention,
        (query, key, value, edge_attr_csc, row, colptr, rowptr, edge_dst_csr, csr_pos),
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "degree,expected_block_e",
    [
        (1, 1),  # mean src degree ~1: the src pass runs untiled
        (4, 4),  # every dst attends to every src: the src pass tiles its gathers
    ],
)
@pytest.mark.parametrize("h,d", [(2, 4), (6, 6)])
def test_graph_transformer_vs_reference_backward_src_tiling(degree: int, expected_block_e: int, h: int, d: int) -> None:
    """Backward matches the reference for both src-pass tile widths.

    The backward src pass picks ``BLOCK_E`` from the mean source degree, so both
    branches of that heuristic need covering, with and without H/C padding.
    """
    n_src, n_dst = 4, 8
    edge_index, m = build_regular_bipartite_graph(n_src, n_dst, degree)

    # guard the parametrisation against the heuristic in graph_transformer_attention_backward
    assert (4 if m >= 4 * n_src else 1) == expected_block_e

    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)

    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr = torch.randn((m, h, d), requires_grad=True)

    edge_attr_csc = edge_attr[perm]
    out_triton = graph_transformer_attention_conv(query, key, value, edge_attr_csc, csc, reverse)
    out_triton.pow(2).sum().backward()
    grads_triton = (query.grad.clone(), key.grad.clone(), value.grad.clone(), edge_attr.grad.clone())

    query.grad.zero_()
    key.grad.zero_()
    value.grad.zero_()
    edge_attr.grad.zero_()

    gt_ref = GraphTransformerConv(out_channels=d)
    out_ref = gt_ref.forward(query, key, value, edge_attr, edge_index)
    out_ref.pow(2).sum().backward()
    grads_ref = (query.grad.clone(), key.grad.clone(), value.grad.clone(), edge_attr.grad.clone())

    tolerance = 1e-4
    torch.testing.assert_close(out_triton, out_ref, atol=tolerance, rtol=0)
    for got, expected, name in zip(grads_triton, grads_ref, ("queries", "keys", "values", "edges")):
        torch.testing.assert_close(got, expected, atol=tolerance, rtol=0, msg=f"{name} gradient mismatch")


# (n_src, n_dst, dst degree): together they reach every degree-based dispatch of the
# kernels, i.e. mean dst degree < 4, 4..8, 8..16, >= 16 and mean src degree < 4 (k
# normalised per gather), 4..16 (k stats) and >= 16 (fp32 LN(k) rows).
DISPATCH_GRAPHS = [
    (64, 16, 2),
    (16, 64, 3),
    (8, 64, 6),
    (32, 32, 10),
    (24, 16, 20),
    (20, 40, 20),
]


def _qk_norm_reference(query, key, value, edge_attr, edge_index, gamma_q, gamma_k, eps=1e-5):
    """Unfused reference: fp32 LayerNorm of q and k over the head channels, then pyg attention."""
    d = query.shape[-1]
    q_hat = F.layer_norm(query, (d,), gamma_q, None, eps)
    k_hat = F.layer_norm(key, (d,), gamma_k, None, eps)
    return GraphTransformerConv(out_channels=d).forward(q_hat, k_hat, value, edge_attr, edge_index)


def _check_against_reference(edge_index, n_src, n_dst, h, d, qk_norm, tolerance=1e-4):
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    m = edge_index.shape[1]

    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr = torch.randn((m, h, d), requires_grad=True)
    leaves = [query, key, value, edge_attr]
    if qk_norm:
        gamma_q = (1.0 + 0.3 * torch.randn(d)).requires_grad_()
        gamma_k = (1.0 + 0.3 * torch.randn(d)).requires_grad_()
        leaves += [gamma_q, gamma_k]
        kwargs = {"gamma_q": gamma_q, "gamma_k": gamma_k}
    else:
        kwargs = {}
    # a dense upstream gradient: unlike out.sum() it exercises every gradient term
    d_out = torch.randn((n_dst, h, d))

    out_triton = graph_transformer_attention_conv(query, key, value, edge_attr[perm], csc, reverse, **kwargs)
    grads_triton = torch.autograd.grad(out_triton, leaves, d_out)

    if qk_norm:
        out_ref = _qk_norm_reference(query, key, value, edge_attr, edge_index, gamma_q, gamma_k)
    else:
        out_ref = GraphTransformerConv(out_channels=d).forward(query, key, value, edge_attr, edge_index)
    grads_ref = torch.autograd.grad(out_ref, leaves, d_out)

    torch.testing.assert_close(out_triton, out_ref, atol=tolerance, rtol=0)
    names = ("queries", "keys", "values", "edges", "gamma_q", "gamma_k")
    for got, expected, name in zip(grads_triton, grads_ref, names):
        # gamma grads sum over all rows, so they scale with the graph size
        atol = tolerance * max(1.0, expected.abs().max().item()) if name.startswith("gamma") else tolerance
        torch.testing.assert_close(got, expected, atol=atol, rtol=0, msg=f"{name} gradient mismatch")


@pytest.mark.slow
@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("h,d", [(2, 4), (4, 16), (6, 6)])
@pytest.mark.parametrize("n_src,n_dst,degree", DISPATCH_GRAPHS)
def test_graph_transformer_vs_reference_dispatch(n_src: int, n_dst: int, degree: int, h: int, d: int, qk_norm: bool):
    """Forward and backward match the reference on every degree-dependent kernel path."""
    edge_index, _m = build_regular_bipartite_graph(n_src, n_dst, degree)
    _check_against_reference(edge_index, n_src, n_dst, h, d, qk_norm)


@pytest.mark.slow
@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("h,d", [(2, 4), (6, 4), (2, 6), (6, 6)])
def test_graph_transformer_vs_reference_irregular(h: int, d: int, qk_norm: bool):
    """Random degrees, including dst nodes without edges and src nodes without edges."""
    n_src, n_dst = 12, 30
    edge_index, _m = build_bipartite_graph(n_src, n_dst)
    _check_against_reference(edge_index, n_src, n_dst, h, d, qk_norm)


@pytest.mark.slow
def test_graph_transformer_qk_norm_offset_inputs():
    """The LayerNorm uses centred (two-pass) statistics: a large common offset must not cost precision."""
    n_src, n_dst, h, d = 16, 64, 4, 16
    edge_index, m = build_regular_bipartite_graph(n_src, n_dst, 6)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    query = 3 * torch.randn((n_dst, h, d)) + 100
    key = 3 * torch.randn((n_src, h, d)) + 100
    value, edge_attr = torch.randn((n_src, h, d)), torch.randn((m, h, d))
    gamma_q, gamma_k = torch.ones(d), torch.ones(d)

    out = graph_transformer_attention_conv(
        query, key, value, edge_attr[perm], csc, reverse, gamma_q=gamma_q, gamma_k=gamma_k
    )
    q64, k64, v64, e64, gq64, gk64 = (x.double() for x in (query, key, value, edge_attr, gamma_q, gamma_k))
    out_ref = _qk_norm_reference(q64, k64, v64, e64, edge_index, gq64, gk64)
    torch.testing.assert_close(out.double(), out_ref, atol=1e-4, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_graph_transformer_qk_norm_low_precision(dtype: torch.dtype):
    """Low-precision inputs: fp32 math inside, outputs and gradients in the input dtype, gamma grads in fp32."""
    n_src, n_dst, h, d = 16, 64, 4, 16
    edge_index, m = build_regular_bipartite_graph(n_src, n_dst, 6)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    query = torch.randn((n_dst, h, d), dtype=dtype, requires_grad=True)
    key = torch.randn((n_src, h, d), dtype=dtype, requires_grad=True)
    value = torch.randn((n_src, h, d), dtype=dtype, requires_grad=True)
    edge_attr = torch.randn((m, h, d), dtype=dtype, requires_grad=True)
    gamma_q = torch.ones(d, requires_grad=True)
    gamma_k = torch.ones(d, requires_grad=True)
    leaves = (query, key, value, edge_attr, gamma_q, gamma_k)

    out = graph_transformer_attention_conv(
        query, key, value, edge_attr[perm], csc, reverse, gamma_q=gamma_q, gamma_k=gamma_k
    )
    assert out.dtype == dtype
    grads = torch.autograd.grad(out, leaves, torch.randn_like(out))
    for leaf, grad in zip(leaves, grads):
        assert grad.dtype == leaf.dtype
        assert torch.isfinite(grad).all()

    out_ref = _qk_norm_reference(
        *(x.detach().float() for x in (query, key, value, edge_attr)), edge_index, gamma_q.detach(), gamma_k.detach()
    )
    torch.testing.assert_close(out.float(), out_ref, atol=2e-2, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("h,d", [(2, 4), (6, 6)])
def test_graph_transformer_attention_qk_norm_opcheck(h: int, d: int):
    """Check the ``graph_transformer_attention_qk_norm`` custom op is registered correctly."""
    n_src, n_dst = 4, 10
    edge_index, m = build_bipartite_graph(n_src, n_dst)
    (row, colptr), perm, (rowptr, _edge_ids, edge_dst_csr, csr_pos) = edge_index_to_csc(
        edge_index, num_nodes=(n_src, n_dst), reverse=True
    )

    query = torch.randn((n_dst, h, d), requires_grad=True)
    key = torch.randn((n_src, h, d), requires_grad=True)
    value = torch.randn((n_src, h, d), requires_grad=True)
    edge_attr_csc = torch.randn((m, h, d), requires_grad=True)
    gamma_q = torch.randn(d, requires_grad=True)
    gamma_k = torch.randn(d, requires_grad=True)

    torch.library.opcheck(
        graph_transformer_attention_qk_norm,
        (query, key, value, edge_attr_csc, gamma_q, gamma_k, row, colptr, rowptr, edge_dst_csr, csr_pos, 1e-5),
    )


@pytest.mark.slow
def test_graph_transformer_qk_norm_deterministic_gamma_grads():
    """Under torch.use_deterministic_algorithms the gamma gradients are bitwise reproducible and match the default."""
    n_src, n_dst, h, d = 16, 64, 4, 16
    edge_index, m = build_regular_bipartite_graph(n_src, n_dst, 6)
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    query, key = torch.randn((n_dst, h, d)), torch.randn((n_src, h, d))
    value, edge_attr = torch.randn((n_src, h, d)), torch.randn((m, h, d))[perm]
    gamma_q = torch.randn(d, requires_grad=True)
    gamma_k = torch.randn(d, requires_grad=True)
    d_out = torch.randn((n_dst, h, d))

    def gamma_grads():
        out = graph_transformer_attention_conv(
            query, key, value, edge_attr, csc, reverse, gamma_q=gamma_q, gamma_k=gamma_k
        )
        return torch.autograd.grad(out, (gamma_q, gamma_k), d_out)

    default = gamma_grads()
    torch.use_deterministic_algorithms(True)
    try:
        first, second = gamma_grads(), gamma_grads()
    finally:
        torch.use_deterministic_algorithms(False)
    for a, b, c in zip(first, second, default):
        assert torch.equal(a, b)
        torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-5)


def _reference_for_destination(q, k, v, e, row, colptr, d_out, dst):
    """Float64 output and gradients of one destination node and its incoming edges."""
    start, end = int(colptr[dst]), int(colptr[dst + 1])
    srcs = row[start:end]
    qd, kd, vd, ed = (t.detach().double().requires_grad_() for t in (q[dst], k[srcs], v[srcs], e[start:end]))
    weights = torch.softmax(((kd + ed) * qd).sum(-1) / q.shape[-1] ** 0.5, dim=0)
    out = (weights[..., None] * (vd + ed)).sum(0)
    out.backward(d_out[dst].double())
    return out.detach(), qd.grad, kd.grad, vd.grad, ed.grad, srcs, start


def _run_large(n_src, n_dst, row, col):
    """Triton GT in bfloat16 with 4 heads of 64 channels, with all gradients."""
    (row, colptr), _, reverse = edge_index_to_csc(
        torch.stack([row, col]), num_nodes=(n_src, n_dst), reverse=True, edges_are_dst_sorted=True
    )
    shapes = ((n_dst, 4, 64), (n_src, 4, 64), (n_src, 4, 64), (row.numel(), 4, 64))
    q, k, v, e = (torch.randn(shape, dtype=torch.bfloat16, requires_grad=True) for shape in shapes)
    d_out = torch.randn(n_dst, 4, 64, dtype=torch.bfloat16)
    out = graph_transformer_attention_conv(q, k, v, e, (row, colptr), reverse)
    out.backward(d_out)
    return (q, k, v, e, row, colptr, d_out), out.detach()


def _assert_close(result, reference, name):
    error = (result.double() - reference).abs().max() / reference.abs().max().clamp_min(1e-12)
    assert error < 3e-2, f"{name}: largest error {float(error):.2e} relative to the largest value"


needs_40_gb = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 38 * 2**30,
    reason="needs a GPU with 40 GB",
)


@pytest.mark.slow
@needs_40_gb
def test_graph_transformer_destination_offsets_beyond_32_bits():
    """Destination nodes whose values lie more than 2**31 elements from the first node's."""
    n_src, n_dst = 1024, 8_400_000  # 8,400,000 * 4 * 64 > 2**31
    # Only the checked nodes get an edge; the others are written as zeros at the same large offsets.
    checked = torch.cat([torch.arange(64), torch.arange(n_dst - 64, n_dst)])
    (q, k, v, e, row, colptr, d_out), out = _run_large(n_src, n_dst, checked % n_src, checked)
    for dst in checked.tolist():
        ref_out, ref_dq, _, _, ref_de, _, start = _reference_for_destination(q, k, v, e, row, colptr, d_out, dst)
        _assert_close(out[dst], ref_out, f"out of node {dst}")
        _assert_close(q.grad[dst], ref_dq, f"dq of node {dst}")
        _assert_close(e.grad[start], ref_de[0], f"de of node {dst}")
    edgeless = slice(n_dst - 4096, n_dst - 64)
    assert not out[edgeless].any() and not q.grad[edgeless].any()


@pytest.mark.slow
@needs_40_gb
def test_graph_transformer_source_offsets_beyond_32_bits():
    """Source nodes whose values lie more than 2**31 elements from the first node's."""
    n_dst, per_dst = 1024, 8203
    n_src = n_dst * per_dst  # 8,399,872 * 4 * 64 > 2**31
    row = torch.arange(n_src).view(per_dst, n_dst).t().reshape(-1)
    col = torch.arange(n_dst).repeat_interleave(per_dst)
    (q, k, v, e, row, colptr, d_out), out = _run_large(n_src, n_dst, row, col)
    for src in list(range(64)) + list(range(n_src - 64, n_src)):
        dst = src % n_dst
        ref_out, _, ref_dk, ref_dv, ref_de, srcs, start = _reference_for_destination(
            q, k, v, e, row, colptr, d_out, dst
        )
        i = int((srcs == src).nonzero())
        _assert_close(out[dst], ref_out, f"out of node {dst}")
        _assert_close(k.grad[src], ref_dk[i], f"dk of node {src}")
        _assert_close(v.grad[src], ref_dv[i], f"dv of node {src}")
        _assert_close(e.grad[start + i], ref_de[i], f"de of node {src}")
