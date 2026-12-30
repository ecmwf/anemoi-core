# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import anemoi.models.layers.block as block_module
from anemoi.models.layers.block import FusedEdges, GraphTransformerProcessorBlock
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.triton.utils import edge_index_to_csc, is_triton_available

requires_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_triton_available()), reason="needs CUDA and Triton"
)


def _graph(num_nodes: int, num_edges: int, device: str):
    dst = torch.sort(torch.randint(0, num_nodes, (num_edges,), device=device))[0]
    src = torch.randint(0, num_nodes, (num_edges,), device=device)
    return torch.stack([src, dst])


def _block(backend: str, edge_dim: int, heads: int = 4, channels: int = 16, qk_norm: bool = False):
    hidden = heads * channels
    return GraphTransformerProcessorBlock(
        in_channels=hidden,
        hidden_dim=2 * hidden,
        out_channels=hidden,
        num_heads=heads,
        edge_dim=edge_dim,
        qk_norm=qk_norm,
        layer_kernels=load_layer_kernels(),
        graph_attention_backend=backend,
    )


def test_cpu_inputs_never_take_the_fused_path() -> None:
    block = _block("triton_fused", edge_dim=3)
    x = torch.randn(5, 64)
    edge_attr = torch.randn(7, 3)
    _, _, _, edges = block.get_qkve(x, edge_attr)
    assert not isinstance(edges, FusedEdges)
    assert edges.shape == (7, 64)


@requires_gpu
def test_fused_path_is_taken_only_without_autograd() -> None:
    block = _block("triton_fused", edge_dim=3).cuda()
    if block.graph_attention_backend != "triton_fused":
        pytest.skip("backend was overridden")
    x = torch.randn(5, 64, device="cuda")
    edge_attr = torch.randn(7, 3, device="cuda")
    with torch.no_grad():
        assert isinstance(block.get_qkve(x, edge_attr)[3], FusedEdges)
    assert not isinstance(block.get_qkve(x, edge_attr)[3], FusedEdges)  # grad enabled, weights require grad


@requires_gpu
@pytest.mark.parametrize("heads,channels,edge_dim", [(4, 16, 3), (4, 16, 8), (2, 48, 1), (6, 40, 7), (8, 32, 13)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_chunks", [1, 3])
def test_fused_matches_unfused_attention(heads, channels, edge_dim, dtype, num_chunks) -> None:
    torch.manual_seed(0)
    num_nodes, num_edges = 300, 4000
    fused = _block("triton_fused", edge_dim, heads, channels, qk_norm=True).cuda().to(dtype).eval()
    plain = _block("triton", edge_dim, heads, channels, qk_norm=True).cuda().to(dtype).eval()
    plain.load_state_dict(fused.state_dict())
    if fused.graph_attention_backend != "triton_fused":
        pytest.skip("backend was overridden")

    x = torch.randn(num_nodes, heads * channels, device="cuda", dtype=dtype)
    edge_attr = torch.randn(num_edges, edge_dim, device="cuda", dtype=dtype)
    edge_index = _graph(num_nodes, num_edges, "cuda")

    outs = []
    with torch.no_grad():
        for block in (plain, fused):
            q, k, v, e = block.get_qkve(x, edge_attr)
            outs.append(
                block._forward_edges_sharded_attention(q, k, v, e, edge_index, num_nodes, num_chunks, True).float()
            )
    tol = 1e-4 if dtype == torch.float32 else 6e-2
    torch.testing.assert_close(outs[1], outs[0], atol=tol, rtol=tol)


@requires_gpu
def test_fused_chunked_is_bit_identical_to_single_launch() -> None:
    torch.manual_seed(1)
    num_nodes, num_edges, edge_dim = 500, 6000, 3
    block = _block("triton_fused", edge_dim).cuda().to(torch.bfloat16).eval()
    if block.graph_attention_backend != "triton_fused":
        pytest.skip("backend was overridden")
    x = torch.randn(num_nodes, 64, device="cuda", dtype=torch.bfloat16)
    edge_attr = torch.randn(num_edges, edge_dim, device="cuda", dtype=torch.bfloat16)
    edge_index = _graph(num_nodes, num_edges, "cuda")
    with torch.no_grad():
        q, k, v, e = block.get_qkve(x, edge_attr)
        ref = block._forward_edges_sharded_attention(q, k, v, e, edge_index, num_nodes, 1, True)
        for n in (2, 7, 1000):  # 1000 > num_nodes is clamped
            out = block._forward_edges_sharded_attention(q, k, v, e, edge_index, num_nodes, n, True)
            assert torch.equal(out, ref)


@requires_gpu
def test_unsorted_edges_are_declined_by_the_fused_path() -> None:
    num_nodes, num_edges, edge_dim = 100, 800, 3
    block = _block("triton_fused", edge_dim).cuda().eval()
    x = torch.randn(num_nodes, 64, device="cuda")
    edge_attr = torch.randn(num_edges, edge_dim, device="cuda")
    edge_index = _graph(num_nodes, num_edges, "cuda")
    with torch.no_grad():
        q, k, v, e = block.get_qkve(x, edge_attr)
        q, k, v, e = block.prepare_qkve_edge_sharding(q, k, v, e)
        assert isinstance(e, FusedEdges)
        # the caller then materialises the edges and takes the unfused path
        assert block._fused_attention_block(q, k, v, e, edge_index, num_nodes, 1, False) is None
        assert block._materialize_edges(e).shape == (num_edges, block.num_heads, block.out_channels_conv)


@requires_gpu
def test_kernel_matches_original_kernel_with_projected_edges() -> None:
    from anemoi.models.triton.gt import graph_transformer_attention_conv
    from anemoi.models.triton.gt_fused import graph_transformer_attention_fused_edges

    torch.manual_seed(0)
    H, C, K, N, M = 8, 32, 5, 1000, 12000
    edge_index = _graph(N, M, "cuda")
    csc, perm, rev = edge_index_to_csc(edge_index, num_nodes=(N, N), reverse=True, edges_are_dst_sorted=True)
    assert perm is None
    q, k, v = (torch.randn(N, H, C, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    a = torch.randn(M, K, device="cuda") * 2
    w = torch.randn(H * C, K, device="cuda") * 0.5
    for bias in (torch.randn(H * C, device="cuda") * 0.1, torch.zeros(H * C, device="cuda")):
        e = F.linear(a.bfloat16(), w.bfloat16(), bias.bfloat16()).view(M, H, C)
        ref = graph_transformer_attention_conv(q, k, v, e, csc, rev)
        out = graph_transformer_attention_fused_edges(q, k, v, a, w, bias, csc[0], csc[1], True)
        torch.testing.assert_close(out.float(), ref.float(), atol=6e-2, rtol=6e-2)
        assert (out.float() - ref.float()).abs().mean() < 1e-4


@requires_gpu
@pytest.mark.parametrize("sorted_edges", [True, False])
@pytest.mark.parametrize("num_chunks", [1, 3])
def test_unfused_fallback_of_fused_backend_matches_triton(sorted_edges, num_chunks) -> None:
    """Training (autograd) and unsorted edges take the unfused path; it must behave like the 'triton' backend."""
    torch.manual_seed(3)
    num_nodes, num_edges, edge_dim = 120, 900, 3
    fused = _block("triton_fused", edge_dim).cuda().eval()
    plain = _block("triton", edge_dim).cuda().eval()
    plain.load_state_dict(fused.state_dict())
    x = torch.randn(num_nodes, 64, device="cuda")
    edge_attr = torch.randn(num_edges, edge_dim, device="cuda")
    edge_index = _graph(num_nodes, num_edges, "cuda")
    if not sorted_edges:
        edge_index = edge_index[:, torch.randperm(num_edges, device="cuda")]
    if not sorted_edges and num_chunks > 1:
        pytest.skip("chunking requires destination-sorted edges")
    outs = []
    for block in (plain, fused):
        q, k, v, e = block.get_qkve(x, edge_attr)  # grad enabled: the fused backend must fall back
        assert not isinstance(e, FusedEdges)
        outs.append(block._forward_edges_sharded_attention(q, k, v, e, edge_index, num_nodes, num_chunks, sorted_edges))
    torch.testing.assert_close(outs[1], outs[0], atol=1e-5, rtol=1e-5)
    outs[1].sum().backward()  # the fallback is differentiable (training with triton_fused)


def _count_kernel_calls(monkeypatch) -> list:
    """Wrap the fused kernel entry point used by the block and record each launch."""
    calls = []
    original = block_module.graph_transformer_attention_fused_edges

    def wrapper(*args, **kwargs):
        calls.append(args[0].shape[0])  # destination nodes of this launch
        return original(*args, **kwargs)

    monkeypatch.setattr(block_module, "graph_transformer_attention_fused_edges", wrapper)
    return calls


@requires_gpu
@pytest.mark.parametrize("num_chunks", [1, 3])
def test_fused_kernel_is_launched_once_per_chunk(monkeypatch, num_chunks) -> None:
    num_nodes, num_edges, edge_dim = 90, 700, 3
    block = _block("triton_fused", edge_dim).cuda().eval()
    x = torch.randn(num_nodes, 64, device="cuda")
    edge_attr = torch.randn(num_edges, edge_dim, device="cuda")
    edge_index = _graph(num_nodes, num_edges, "cuda")
    calls = _count_kernel_calls(monkeypatch)
    with torch.no_grad():
        q, k, v, e = block.get_qkve(x, edge_attr)
        block._forward_edges_sharded_attention(q, k, v, e, edge_index, num_nodes, num_chunks, True)
    assert len(calls) == num_chunks
    assert sum(calls) == num_nodes


@requires_gpu
def test_unsorted_edges_do_not_launch_the_fused_kernel_and_log_once(monkeypatch, caplog) -> None:
    num_nodes, num_edges, edge_dim = 90, 700, 3
    block = _block("triton_fused", edge_dim).cuda().eval()
    x = torch.randn(num_nodes, 64, device="cuda")
    edge_attr = torch.randn(num_edges, edge_dim, device="cuda")
    edge_index = _graph(num_nodes, num_edges, "cuda")
    edge_index = edge_index[:, torch.randperm(num_edges, device="cuda")]
    calls = _count_kernel_calls(monkeypatch)
    with torch.no_grad(), caplog.at_level(logging.WARNING, logger=block_module.LOGGER.name):
        for _ in range(2):
            q, k, v, e = block.get_qkve(x, edge_attr)
            block._forward_edges_sharded_attention(q, k, v, e, edge_index, num_nodes, 1, False)
    assert calls == []
    assert len([r for r in caplog.records if "triton_fused falls back" in r.message]) == 1


def test_fallback_warning_is_logged_once_per_block(caplog) -> None:
    block = _block("triton_fused", edge_dim=3)
    with caplog.at_level(logging.WARNING, logger=block_module.LOGGER.name):
        assert block._fused_fallback("first reason") is None
        assert block._fused_fallback("second reason") is None
    assert [r.message for r in caplog.records if "triton_fused falls back" in r.message] == [
        "GraphTransformerProcessorBlock: triton_fused falls back to the unfused path: first reason."
    ]


@requires_gpu
def test_linear_subclass_is_not_fused() -> None:
    class ScaledLinear(nn.Linear):
        def forward(self, x):
            return 2 * super().forward(x)

    block = _block("triton_fused", edge_dim=3).cuda().eval()
    block.lin_edge = ScaledLinear(3, block.lin_edge.out_features).cuda()
    x = torch.randn(5, 64, device="cuda")
    edge_attr = torch.randn(7, 3, device="cuda")
    with torch.no_grad():
        assert not isinstance(block.get_qkve(x, edge_attr)[3], FusedEdges)


@requires_gpu
@pytest.mark.parametrize("edge_dim,fused", [(16, True), (17, False)])
def test_edge_dimension_limit(edge_dim, fused) -> None:
    block = _block("triton_fused", edge_dim).cuda().eval()
    x = torch.randn(5, 64, device="cuda")
    edge_attr = torch.randn(7, edge_dim, device="cuda")
    with torch.no_grad():
        assert isinstance(block.get_qkve(x, edge_attr)[3], FusedEdges) is fused


@requires_gpu
def test_kernel_rejects_float16() -> None:
    from anemoi.models.triton.gt_fused import graph_transformer_attention_fused_edges

    q = torch.randn(4, 2, 8, device="cuda", dtype=torch.float16)
    a = torch.randn(3, 2, device="cuda", dtype=torch.float16)
    w = torch.randn(16, 2, device="cuda", dtype=torch.float16)
    b = torch.zeros(16, device="cuda", dtype=torch.float16)
    row = torch.zeros(3, device="cuda", dtype=torch.int64)
    colptr = torch.tensor([0, 1, 2, 3, 3], device="cuda", dtype=torch.int64)
    with pytest.raises(AssertionError, match="float16"):
        graph_transformer_attention_fused_edges(q, q, q, a, w, b, row, colptr, False)


@requires_gpu
def test_kernel_with_no_destination_nodes_returns_an_empty_tensor() -> None:
    from anemoi.models.triton.gt_fused import graph_transformer_attention_fused_edges

    q = torch.empty(0, 2, 8, device="cuda")
    k = torch.randn(5, 2, 8, device="cuda")
    out = graph_transformer_attention_fused_edges(
        q,
        k,
        k,
        torch.empty(0, 2, device="cuda"),
        torch.randn(16, 2, device="cuda"),
        torch.zeros(16, device="cuda"),
        torch.empty(0, device="cuda", dtype=torch.int64),
        torch.zeros(1, device="cuda", dtype=torch.int64),
        False,
    )
    assert out.shape == (0, 2, 8)


def _float64_oracle(q, k, v, a, w, b, row, colptr):
    """Straightforward attention in float64: for each destination, softmax over its incoming edges."""
    num_dst, heads, channels = q.shape
    e = (a.double() @ w.double().T + b.double()).view(-1, heads, channels)
    out = torch.zeros(num_dst, heads, channels, dtype=torch.float64, device=q.device)
    for d in range(num_dst):
        lo, hi = int(colptr[d]), int(colptr[d + 1])
        if lo == hi:
            continue
        src = row[lo:hi]
        k_e, v_e = k[src].double() + e[lo:hi], v[src].double() + e[lo:hi]
        scores = (q[d].double() * k_e).sum(-1) / channels**0.5  # [edges, heads]
        out[d] = (torch.softmax(scores, dim=0).unsqueeze(-1) * v_e).sum(0)
    return out


@requires_gpu
@pytest.mark.parametrize("kind", ["zero_degree", "hub"])
def test_fp32_kernel_matches_a_float64_oracle(kind) -> None:
    from anemoi.models.triton.gt_fused import graph_transformer_attention_fused_edges

    torch.manual_seed(5)
    H, C, K, N = 4, 16, 3, 60
    if kind == "zero_degree":
        degrees = torch.randint(0, 6, (N,))
        degrees[::4] = 0  # a quarter of the destinations have no incoming edge
    else:
        degrees = torch.full((N,), 3)
        degrees[7] = 3000  # one hub, which exercises the running softmax over many edges
    colptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)]).cuda()
    M = int(colptr[-1])
    row = torch.randint(0, N, (M,), device="cuda")
    q, k, v = (torch.randn(N, H, C, device="cuda") for _ in range(3))
    a, w, b = torch.randn(M, K, device="cuda"), torch.randn(H * C, K, device="cuda"), torch.randn(H * C, device="cuda")
    out = graph_transformer_attention_fused_edges(q, k, v, a, w, b, row, colptr, False)
    ref = _float64_oracle(q, k, v, a, w, b, row, colptr)
    torch.testing.assert_close(out.double(), ref, atol=1e-5, rtol=1e-4)
    assert (out[degrees.cuda() == 0] == 0).all()
