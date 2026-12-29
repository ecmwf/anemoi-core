# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Gradients of the Triton attention kernels for float32 inputs with TF32 matrix products.

The backward kernels subtract a row correction from dP = dO @ V^T, and the dQ kernels subtract
(sum(dS) / sum(P)) * (P @ K) from dS @ K. Both cancel parts shared by all values or keys. A single
TF32 product rounds its inputs to a 10-bit mantissa first, so when values or keys share a large
offset the differences between them are rounded away before that cancellation, and dQ and dK come
out wrong by a few per cent. Each test fails when those products run as single TF32 products.

Covered: reduced-grid self and cross attention, icosahedral attention, and flash attention with a
sliding window, without one, causal, and between sequences of different lengths.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

from anemoi.models.triton.utils import is_hip, is_triton_available

if is_triton_available():
    from anemoi.models.layers.icosahedral_grid import IcosahedralNeighbourhood
    from anemoi.models.layers.reduced_grid import ReducedGrid
    from anemoi.models.triton.attention import TritonAttention
    from anemoi.models.triton.icosahedral_attention import icosahedral_attention
    from tests.integration.triton.test_triton_reduced_grid_attention import self_attention
    from tests.integration.triton.test_triton_reduced_grid_cross_attention import cross_attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not is_triton_available(), reason="CUDA and Triton needed"),
]

KERNELS = ["self", "cross", "icosahedral", "window", "global", "causal", "flash_cross"]
# Flash attention: (causal, window, queries, keys). The lengths are no multiple of a block size, and the
# window ends inside a block, so the partly filled last blocks and the window edges are covered.
FLASH = {
    "window": (False, 37, 300, 300),
    "global": (False, -1, 300, 300),
    "causal": (True, -1, 300, 300),
    "flash_cross": (False, -1, 97, 333),
}
HEAD_DIM = 64
# Largest difference from the float64 reference, relative to the largest reference gradient.
TOLERANCE = 5e-3


@dataclass
class Case:
    """Inputs of one kernel, the Triton kernel and a reference that runs in float64."""

    inputs: list[torch.Tensor]
    triton: Callable[..., torch.Tensor]
    reference: Callable[..., torch.Tensor]


@contextlib.contextmanager
def _float32_matmul_precision(precision):
    """PyTorch's float32 matmul precision set to ``precision`` inside the block, put back afterwards."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _randn(shape, generator):
    return torch.randn(shape, generator=generator, device="cuda", dtype=torch.float32)


def _case(kernel: str, seed: int = 0) -> Case:
    """One head of ``kernel`` with random float32 inputs."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if kernel in ("self", "cross"):
        query_grid = ReducedGrid.octahedral(16)
        key_grid = query_grid if kernel == "self" else ReducedGrid.octahedral(24)

        def attention(backend):
            if kernel == "self":
                return self_attention(query_grid, (5, 7), backend)
            return cross_attention(query_grid, key_grid, (5, 7), backend)

        triton, reference = attention("triton"), attention("sdpa")
        shapes = [(2, 1, query_grid.num_points, HEAD_DIM)] + [(2, 1, key_grid.num_points, HEAD_DIM)] * 2
        return Case(
            [_randn(shape, generator) for shape in shapes],
            lambda q, k, v: triton(q, k, v, q.shape[0]),
            lambda q, k, v: reference(q, k, v, q.shape[0]),
        )
    if kernel == "icosahedral":
        tables = IcosahedralNeighbourhood(3, 2)
        shard = tables.shard()
        mask = tables.mask(device="cuda")
        shape = (2, 1, tables.num_points, HEAD_DIM)
        return Case(
            [_randn(shape, generator) for _ in range(3)],
            lambda q, k, v: icosahedral_attention(q, k, v, shard),
            lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask),
        )
    causal, window, n_q, n_kv = FLASH[kernel]
    positions_q, positions_k = torch.arange(n_q, device="cuda"), torch.arange(n_kv, device="cuda")
    offsets = positions_q[:, None] - positions_k[None, :]
    mask = None
    if window >= 0:
        mask = offsets.abs() <= window
    elif causal:
        mask = offsets >= 0
    shapes = [(2, 1, n_q, HEAD_DIM), (2, 1, n_kv, HEAD_DIM), (2, 1, n_kv, HEAD_DIM)]
    scale = HEAD_DIM**-0.5
    return Case(
        [_randn(shape, generator) for shape in shapes],
        lambda q, k, v: TritonAttention.apply(q, k, v, causal, window, scale),
        lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale),
    )


def _gradients(function, inputs, grad_out):
    leaves = [x.detach().clone().requires_grad_(True) for x in inputs]
    out = function(*leaves)
    return list(torch.autograd.grad(out, leaves, grad_out))


def _relative(result, reference):
    return ((result.double() - reference).abs().max() / reference.abs().max()).item()


@pytest.fixture(autouse=True)
def _needs_tf32():
    if is_hip():
        pytest.skip("TF32 matrix products need an NVIDIA GPU")


@pytest.mark.parametrize("kernel", KERNELS)
def test_tf32_query_gradient_for_shared_key_coordinate(kernel):
    """Varying this query coordinate shifts every visible score equally, so its gradient is zero."""
    case = _case(kernel)
    q, k, _ = case.inputs
    q[..., 0] = 0
    k[..., 0] = 2048
    generator = torch.Generator(device="cuda").manual_seed(7)
    grad_out = _randn(q.shape, generator)
    expected = _gradients(case.reference, [x.double() for x in case.inputs], grad_out.double())[0]

    with _float32_matmul_precision("high"):
        dq = _gradients(case.triton, case.inputs, grad_out)[0]
    assert dq[..., 0].abs().max() < 1e-2 * expected.square().mean().sqrt()
    assert _relative(dq, expected) < TOLERANCE


@pytest.mark.parametrize("kernel", KERNELS)
def test_tf32_gradients_with_offset_values(kernel):
    """A value offset shared by all keys leaves dQ and dK unchanged."""
    case = _case(kernel)
    q, k, v = case.inputs
    generator = torch.Generator(device="cuda").manual_seed(7)
    v += 100 * _randn((v.shape[-1],), generator)
    grad_out = _randn(q.shape, generator)
    expected = _gradients(case.reference, [x.double() for x in case.inputs], grad_out.double())

    with _float32_matmul_precision("high"):
        actual = _gradients(case.triton, case.inputs, grad_out)
    for name, result, reference in zip(("dQ", "dK"), actual[:2], expected[:2]):
        error = _relative(result, reference)
        assert error < TOLERANCE, f"{name}: error {error:.2e}"
