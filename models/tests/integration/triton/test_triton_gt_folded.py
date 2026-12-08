# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The folded-edge Triton GT gives the attention of the plain GT fed with the edge embeddings ``a W^T + b``."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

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


NORM_EPS = 1e-5


def make_inputs(n_src, n_dst, h, c, d, num_edges, dtype=torch.float32, qk_norm=False):
    tensors = {
        "query": torch.randn(n_dst, h, c),
        "key": torch.randn(n_src, h, c),
        "value": torch.randn(n_src, h, c),
        "edge_attr": torch.randn(num_edges, d),
        "weight": torch.randn(h, c, d) / d**0.5,
        "bias": torch.randn(h, c),
    }
    if qk_norm:
        # Queries and keys with an offset and a spread of their own, so the norms have work to do.
        tensors["query"] = 3 * tensors["query"] + 2
        tensors["key"] = 0.5 * tensors["key"] - 1
        tensors.update(
            q_gamma=1 + 0.3 * torch.randn(c),
            q_beta=0.3 * torch.randn(c),
            k_gamma=1 + 0.3 * torch.randn(c),
            k_beta=0.3 * torch.randn(c),
        )
    return {name: t.to(dtype).requires_grad_() for name, t in tensors.items()}


def layer_norms(inputs):
    """Stand-ins for the query and key layer norms, holding the test's own scale and shift tensors."""
    if "q_gamma" not in inputs:
        return None, None
    c = inputs["query"].shape[-1]
    return tuple(
        SimpleNamespace(weight=inputs[f"{x}_gamma"], bias=inputs[f"{x}_beta"], eps=NORM_EPS, normalized_shape=(c,))
        for x in ("q", "k")
    )


def run_folded(inputs, edge_index, n_src, n_dst):
    csc, perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    edge_attr = inputs["edge_attr"] if perm is None else inputs["edge_attr"][perm]
    return graph_transformer_folded_attention_conv(
        inputs["query"],
        inputs["key"],
        inputs["value"],
        edge_attr,
        inputs["weight"],
        inputs["bias"],
        csc,
        reverse,
        *layer_norms(inputs),
    )


def edge_embeddings(inputs):
    weight, bias = inputs["weight"], inputs["bias"]
    return torch.einsum("md,hcd->mhc", inputs["edge_attr"], weight) + bias


def run_reference(inputs, edge_index):
    """Float64 PyG attention with the edge embeddings built in full."""
    double = {name: t.detach().double().requires_grad_() for name, t in inputs.items()}
    query, key = double["query"], double["key"]
    c = query.shape[-1]
    if "q_gamma" in double:
        query = F.layer_norm(query, (c,), double["q_gamma"], double["q_beta"], NORM_EPS)
        key = F.layer_norm(key, (c,), double["k_gamma"], double["k_beta"], NORM_EPS)
    out = GraphTransformerConv(out_channels=c)(query, key, double["value"], edge_embeddings(double), edge_index)
    return double, out


def gradients(out, inputs, d_out):
    for t in inputs.values():
        t.grad = None
    out.backward(d_out.to(out.dtype))
    return {name: t.grad for name, t in inputs.items()}


@pytest.mark.slow
@pytest.mark.parametrize("qk_norm", [False, True], ids=["no_norm", "qk_norm"])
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
def test_folded_matches_reference(n_src, n_dst, h, c, d, qk_norm):
    """Output and the gradients of queries, keys, values, edge attributes, the edge projection and the norms."""
    edge_index = random_bipartite_graph(n_src, n_dst, max_degree=min(n_src, 9), seed=n_src * h + d)
    inputs = make_inputs(n_src, n_dst, h, c, d, edge_index.shape[1], qk_norm=qk_norm)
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


@pytest.mark.parametrize("qk_norm", [False, True], ids=["no_norm", "qk_norm"])
def test_folded_gradients_under_activation_checkpointing(qk_norm):
    """Recomputing the forward pass in the backward gives the same gradients as keeping it."""
    n_src, n_dst, h, c, d = 40, 30, 2, 8, 5
    edge_index = random_bipartite_graph(n_src, n_dst, max_degree=6, seed=3)
    inputs = make_inputs(n_src, n_dst, h, c, d, edge_index.shape[1], qk_norm=qk_norm)
    d_out = torch.randn(n_dst, h, c)

    grads = gradients(run_folded(inputs, edge_index, n_src, n_dst), inputs, d_out)
    out = checkpoint(run_folded, inputs, edge_index, n_src, n_dst, use_reentrant=False)
    checkpointed = gradients(out, inputs, d_out)

    for name, grad in grads.items():
        torch.testing.assert_close(checkpointed[name], grad, msg=lambda m, n=name: f"{n}: {m}")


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
@pytest.mark.parametrize("qk_norm", [False, True], ids=["no_norm", "qk_norm"])
@pytest.mark.parametrize("h,c,d", [(2, 4, 4), (6, 6, 11)])
def test_folded_attention_opcheck(h, c, d, qk_norm):
    """Schema, fake implementation and autograd registration of the custom op."""
    n_src, n_dst = 5, 9
    edge_index = random_bipartite_graph(n_src, n_dst, max_degree=4, seed=h)
    (row, colptr), _, (rowptr, edge_ids, edge_dst) = edge_index_to_csc(
        edge_index, num_nodes=(n_src, n_dst), reverse=True
    )
    m = edge_index.shape[1]
    norms = [torch.randn(c, requires_grad=True) if qk_norm else None for _ in range(4)]
    args = (
        torch.randn(n_dst, h, c, requires_grad=True),
        torch.randn(n_src, h, c, requires_grad=True),
        torch.randn(n_src, h, c, requires_grad=True),
        torch.randn(m, d, requires_grad=True),
        torch.randn(d, h, c, requires_grad=True),
        *norms,
        row,
        colptr,
        rowptr,
        edge_ids,
        edge_dst,
        NORM_EPS,
        NORM_EPS,
    )
    torch.library.opcheck(graph_transformer_folded_attention, args)
