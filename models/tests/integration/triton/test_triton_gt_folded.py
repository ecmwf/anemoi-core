# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The folded-edge Triton GT gives the attention of the plain GT fed with the edge embeddings ``a W^T + b``."""

import pytest
import torch

from anemoi.models.layers.conv import GraphTransformerConv
from anemoi.models.triton.utils import edge_index_to_csc
from anemoi.models.triton.utils import is_triton_available

if is_triton_available():
    from anemoi.models.triton.gt import graph_transformer_attention_conv
    from anemoi.models.triton.gt_folded import graph_transformer_folded_attention
    from anemoi.models.triton.gt_folded import graph_transformer_folded_attention_conv


@pytest.fixture(autouse=True)
def setup_torch():
    """Skip when CUDA/Triton are unavailable; run each test on the GPU in float32."""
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


def random_bipartite_graph(n_src: int, n_dst: int, max_degree: int, seed: int) -> torch.Tensor:
    """Edges sorted by destination; every node gets between 0 and ``max_degree`` distinct sources, the last none."""
    generator = torch.Generator().manual_seed(seed)
    edges = []
    for dst in range(n_dst - 1):
        degree = int(torch.randint(0, max_degree + 1, (1,), generator=generator, device="cpu"))
        for src in torch.randperm(n_src, generator=generator, device="cpu")[:degree].tolist():
            edges.append((src, dst))
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def make_inputs(n_src, n_dst, h, c, d, num_edges, dtype=torch.float32):
    tensors = {
        "query": torch.randn(n_dst, h, c),
        "key": torch.randn(n_src, h, c),
        "value": torch.randn(n_src, h, c),
        "edge_attr": torch.randn(num_edges, d),
        "weight": torch.randn(h, c, d) / d**0.5,
        "bias": torch.randn(h, c),
    }
    return {name: t.to(dtype).requires_grad_() for name, t in tensors.items()}


def run_folded(inputs, edge_index, n_src, n_dst):
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    edge_attr = inputs["edge_attr"] if perm is None else inputs["edge_attr"][perm]
    return graph_transformer_folded_attention_conv(
        inputs["query"], inputs["key"], inputs["value"], edge_attr, inputs["weight"], inputs["bias"], csc, reverse
    )


def edge_embeddings(inputs):
    weight, bias = inputs["weight"], inputs["bias"]
    return torch.einsum("md,hcd->mhc", inputs["edge_attr"], weight) + bias


def run_reference(inputs, edge_index):
    """Float64 PyG attention with the edge embeddings built in full."""
    double = {name: t.detach().double().requires_grad_() for name, t in inputs.items()}
    out = GraphTransformerConv(out_channels=double["query"].shape[-1])(
        double["query"], double["key"], double["value"], edge_embeddings(double), edge_index
    )
    return double, out


def gradients(out, inputs, d_out):
    for t in inputs.values():
        t.grad = None
    out.backward(d_out.to(out.dtype))
    return {name: t.grad for name, t in inputs.items()}


@pytest.mark.slow
@pytest.mark.parametrize(
    "n_src,n_dst,h,c,d",
    [
        (7, 12, 2, 4, 4),
        (7, 12, 6, 4, 3),  # heads not a power of 2
        (7, 12, 2, 6, 11),  # channels and edge width not powers of 2
        (7, 12, 6, 6, 1),  # one edge attribute
        (40, 30, 16, 64, 11),  # the processor's shape
    ],
)
def test_folded_matches_reference(n_src, n_dst, h, c, d):
    """Output and the gradients of queries, keys, values, edge attributes and the edge projection."""
    edge_index = random_bipartite_graph(n_src, n_dst, max_degree=min(n_src, 9), seed=n_src * h + d)
    inputs = make_inputs(n_src, n_dst, h, c, d, edge_index.shape[1])
    d_out = torch.randn(n_dst, h, c)

    out = run_folded(inputs, edge_index, n_src, n_dst)
    grads = gradients(out, inputs, d_out)

    double, ref_out = run_reference(inputs, edge_index)
    ref_grads = gradients(ref_out, double, d_out)

    torch.testing.assert_close(out.double(), ref_out.detach(), atol=1e-4, rtol=1e-4)
    for name, grad in grads.items():
        torch.testing.assert_close(
            grad.double(), ref_grads[name], atol=2e-4, rtol=2e-4, msg=lambda m, n=name: f"{n}: {m}"
        )


@pytest.mark.slow
def test_folded_matches_plain_kernel_in_bfloat16():
    """In bfloat16 both kernels stay as close to the float64 reference as each other."""
    n_src, n_dst, h, c, d = 600, 400, 16, 64, 11
    edge_index = random_bipartite_graph(n_src, n_dst, max_degree=16, seed=1)
    inputs = make_inputs(n_src, n_dst, h, c, d, edge_index.shape[1], dtype=torch.bfloat16)
    d_out = torch.randn(n_dst, h, c)

    folded_out = run_folded(inputs, edge_index, n_src, n_dst)
    folded_grads = gradients(folded_out, inputs, d_out)

    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    embeddings = edge_embeddings(inputs)
    embeddings = embeddings if perm is None else embeddings[perm]
    plain_out = graph_transformer_attention_conv(
        inputs["query"], inputs["key"], inputs["value"], embeddings, csc, reverse
    )
    plain_grads = gradients(plain_out, inputs, d_out)

    double, ref_out = run_reference(inputs, edge_index)
    ref_grads = gradients(ref_out, double, d_out)

    def error(result, reference):
        return float((result.double() - reference).abs().max() / reference.abs().max())

    assert error(folded_out, ref_out.detach()) <= 2 * error(plain_out, ref_out.detach()) + 1e-3
    for name in inputs:
        folded_error = error(folded_grads[name], ref_grads[name])
        plain_error = error(plain_grads[name], ref_grads[name])
        assert folded_error <= 2 * plain_error + 1e-3, f"{name}: folded {folded_error:.2e}, plain {plain_error:.2e}"


@pytest.mark.slow
@pytest.mark.parametrize("h,c,d", [(2, 4, 4), (6, 6, 11)])
def test_folded_attention_opcheck(h, c, d):
    """Schema, fake implementation and autograd registration of the custom op."""
    n_src, n_dst = 5, 9
    edge_index = random_bipartite_graph(n_src, n_dst, max_degree=4, seed=h)
    (row, colptr), _, (rowptr, edge_ids, edge_dst) = edge_index_to_csc(
        edge_index, num_nodes=(n_src, n_dst), reverse=True
    )
    m = edge_index.shape[1]
    args = (
        torch.randn(n_dst, h, c, requires_grad=True),
        torch.randn(n_dst, h, d, requires_grad=True),
        torch.randn(n_src, h, c, requires_grad=True),
        torch.randn(n_src, h, c, requires_grad=True),
        torch.randn(m, d, requires_grad=True),
        row,
        colptr,
        rowptr,
        edge_ids,
        edge_dst,
    )
    torch.library.opcheck(graph_transformer_folded_attention, args)
