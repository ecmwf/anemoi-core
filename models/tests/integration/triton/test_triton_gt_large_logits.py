# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Gradients of the Triton GraphTransformer kernels when the attention logits are large.

Large logits make attention nearly one-hot. Kernels that save the softmax state as one float32
number, or scale the scores before subtracting their maximum, then return wrong gradients while the
output still looks right (KohakuBlueleaf, KohakuFA, https://github.com/KohakuBlueleaf/KohakuFA,
docs/precision.md). These are the inputs and bounds of ``test_triton_attention_large_logits.py`` on
a complete bipartite graph, plus keys or values that share a large offset. The reference is dense
attention in float64 on the same rounded inputs.
"""

import math

import pytest
import torch

from anemoi.models.triton.utils import edge_index_to_csc, is_triton_available

if is_triton_available():
    from anemoi.models.triton.gt import graph_transformer_attention_conv

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not is_triton_available(), reason="CUDA and Triton needed"),
]

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


@pytest.fixture(autouse=True)
def _cuda_default_device():
    with torch.device("cuda"):
        yield


def _randn(shape, generator):
    return torch.randn(shape, generator=generator, device="cuda")


def _dense(qkv, grad_out, dtype, gammas=()):
    """Dense attention on [heads, nodes, channels] inputs in ``dtype``; returns out, dq, dk, dv and any gamma gradients."""
    leaves = [t.detach().to(dtype).requires_grad_() for t in (*qkv, *gammas)]
    q, k, v = leaves[:3]
    head_dim = q.shape[-1]
    if gammas:
        q, k = (torch.nn.functional.layer_norm(x, (head_dim,), g, None, 1e-5) for x, g in zip((q, k), leaves[3:]))
    out = ((q @ k.transpose(-1, -2)) * head_dim**-0.5).softmax(-1) @ v
    return [out.detach(), *torch.autograd.grad(out, leaves, grad_out.to(dtype))]


def _kernel(qkv, grad_out, gammas=()):
    """The Triton kernels on the complete bipartite graph with zero edge features, returned like ``_dense``."""
    q, k, v = (t.detach().transpose(0, 1).contiguous().requires_grad_() for t in qkv)
    n_dst, n_src = q.shape[0], k.shape[0]
    edge_index = torch.stack([torch.arange(n_src).repeat(n_dst), torch.arange(n_dst).repeat_interleave(n_src)])
    csc, _perm, reverse = edge_index_to_csc(edge_index, num_nodes=(n_src, n_dst), reverse=True)
    edges = torch.zeros(n_src * n_dst, *q.shape[1:], dtype=q.dtype)
    gammas = [g.detach().clone().requires_grad_() for g in gammas]
    kwargs = dict(zip(("gamma_q", "gamma_k"), gammas))
    out = graph_transformer_attention_conv(q, k, v, edges, csc, reverse, **kwargs)
    grads = torch.autograd.grad(out, (q, k, v, *gammas), grad_out.transpose(0, 1).contiguous())
    return [t.detach().transpose(0, 1) for t in (out, *grads[:3])] + list(grads[3:])


def _error(result, reference):
    """Relative error over the whole tensor."""
    return ((result.double() - reference).norm() / reference.norm()).item()


def _clustered_inputs(logit_size, dtype, n=512, heads=4, head_dim=64, jitter=3e-2):
    """KohakuFA's benchmark inputs: most rows are nearly one-hot and keys of the same cluster nearly tie."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    centres = _randn((heads, 16, head_dim), generator)
    centres = centres / centres.norm(dim=-1, keepdim=True)
    pick = torch.randint(0, 16, (heads, n), device="cuda", generator=generator)
    base = torch.gather(centres, 1, pick[..., None].expand(-1, -1, head_dim))
    radius = math.sqrt(logit_size * math.sqrt(head_dim))
    q, k = (radius * (base + jitter * _randn(base.shape, generator)) for _ in range(2))
    v, grad_out = _randn(base.shape, generator), _randn(base.shape, generator)
    return [t.to(dtype) for t in (q, k, v)], grad_out.to(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_two_keys_close_to_a_tie_at_large_scores(dtype):
    """One query sees two keys whose scaled scores are about 1.2e6 but only about 1 apart."""
    n, head_dim = 203, 32  # 1 / sqrt(32) is not a power of two, so scaling the scores rounds them
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.zeros(2, n, head_dim)
    k = torch.zeros_like(q)
    query, first, second = n // 2, n // 2 - 1, n // 2 - 3
    q[:, query, 0], q[:, query, 1] = 1024.0, 1.0
    k[:, first, 0] = 6400.0
    k[:, second, 0], k[:, second, 1] = 6400.0, -6.0
    qkv = [t.to(dtype) for t in (q, k, _randn(q.shape, generator))]
    grad_out = _randn(q.shape, generator).to(dtype)

    tolerance = {torch.float16: 2e-3, torch.bfloat16: 1e-2, torch.float32: 1e-5}[dtype]
    reference = _dense(qkv, grad_out, torch.float64)
    for name, result, ref in zip(("out", "dq", "dk", "dv"), _kernel(qkv, grad_out), reference):
        scale = ref.abs().max()
        torch.testing.assert_close(result.double() / scale, ref / scale, rtol=0, atol=tolerance, msg=name)


@pytest.mark.parametrize("dtype", DTYPES)
def test_kohakufa_huge_logits(dtype):
    """KohakuFA's regression test: rows nearly one-hot with scores around 1e7 (dQ is left out as there)."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    centres = _randn((2, 8, 64), generator)
    pick = torch.randint(0, 8, (2, 269), device="cuda", generator=generator)
    base = torch.gather(centres, 1, pick[..., None].expand(-1, -1, 64))
    q, k = (400 * (base + 1e-3 * _randn(base.shape, generator)) for _ in range(2))
    qkv = [t.to(dtype) for t in (q, k, _randn(base.shape, generator))]
    grad_out = _randn(base.shape, generator).to(dtype)

    results, reference = _kernel(qkv, grad_out), _dense(qkv, grad_out, torch.float64)
    for name, result, ref, bound in zip(("dk", "dv"), results[2:], reference[2:], (0.995, 0.9999)):
        cosine = torch.nn.functional.cosine_similarity(result.double().flatten(), ref.flatten(), dim=0)
        assert cosine > bound, name


@pytest.mark.parametrize("logit_size", [1e2, 1e5])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_track_dense_float32(dtype, fused, logit_size):
    """The kernels stay within a few times the error of dense float32 attention, with and without fused qk-norm.

    At logits of 1e2 the first edges of many nodes have weights that underflow, which must not give NaN.
    """
    if fused:  # the LayerNorm removes the inputs' magnitude, so its weights set the logit size
        qkv, grad_out = _clustered_inputs(8.0, dtype)
        gammas = [torch.full((64,), math.sqrt(logit_size / 8))] * 2
    else:
        qkv, grad_out = _clustered_inputs(logit_size, dtype)
        gammas = []
    results = _kernel(qkv, grad_out, gammas)
    reference = _dense(qkv, grad_out, torch.float64, gammas)
    plain = _dense(qkv, grad_out, torch.float32, gammas)
    names = ("dq", "dk", "dv", "dgamma_q", "dgamma_k")
    for name, result, ref, base in zip(names, results[1:], reference[1:], plain[1:]):
        assert torch.isfinite(result).all(), name
        assert _error(result, ref) <= 2.5 * _error(base.to(result.dtype), ref) + 1e-6, name


@pytest.mark.parametrize("dtype", DTYPES)
def test_scores_far_below_zero(dtype):
    """Raw scores of about -1.5e8, which softmax does not care about, from keys that share a large offset."""
    n, head_dim = 203, 32
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.zeros(2, n, head_dim)
    k = torch.zeros_like(q)
    q[..., 0], q[..., 1] = 16384.0, 1.0
    k[..., 0] = -9216.0
    k[..., 1] = 16.0 * torch.randint(-8, 9, k.shape[:-1], device="cuda", generator=generator)
    qkv = [t.to(dtype) for t in (q, k, _randn(q.shape, generator))]
    grad_out = _randn(q.shape, generator).to(dtype)

    tolerance = {torch.float16: 2e-3, torch.bfloat16: 1e-2, torch.float32: 1e-3}[dtype]
    reference = _dense(qkv, grad_out, torch.float64)
    for name, result, ref in zip(("out", "dq", "dk", "dv"), _kernel(qkv, grad_out), reference):
        assert _error(result, ref) <= tolerance, name


@pytest.mark.parametrize("shared", ["key", "value"])
def test_shared_offset(shared):
    """dQ and dK stay accurate when one key coordinate, or all values, share an offset of 100 times the spread."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, grad_out = (_randn((1, 300, 64), generator) for _ in range(4))
    if shared == "key":
        k[..., 0] = 100.0
    else:
        v = v + 100.0
    results, reference = _kernel((q, k, v), grad_out), _dense((q, k, v), grad_out, torch.float64)
    for name, result, ref in zip(("dq", "dk"), results[1:3], reference[1:3]):
        assert (result.double() - ref).abs().max() <= 5e-3 * ref.abs().max(), name
