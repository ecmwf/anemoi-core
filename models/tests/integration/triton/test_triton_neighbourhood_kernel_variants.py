# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Every variant of the neighbourhood attention kernels against the dense-mask reference.

The autotuner picks one tile configuration per problem size, so the other tile shapes would otherwise
never run in the tests. Each configuration is run here on its own. The kernels also switch to 64-bit
point offsets for tensors whose offsets reach 2**31; that path runs here on small inputs, and once on
a view whose offsets really are that large.
"""

import pytest
import torch

pytest.importorskip("triton")

from anemoi.models.layers.icosahedral_grid import IcosahedralNeighbourhood
from anemoi.models.triton import icosahedral_attention as ico
from anemoi.models.triton import reduced_grid_attention as rg
from anemoi.models.triton import reduced_grid_cross_attention as xg
from tests.integration.triton.test_triton_icosahedral_attention import _assert_close
from tests.integration.triton.test_triton_icosahedral_attention import _reference as _ico_reference
from tests.integration.triton.test_triton_icosahedral_attention import _triton as _ico_triton
from tests.integration.triton.test_triton_reduced_grid_attention import _grid
from tests.integration.triton.test_triton_reduced_grid_attention import _qkv
from tests.integration.triton.test_triton_reduced_grid_attention import self_attention
from tests.integration.triton.test_triton_reduced_grid_cross_attention import _run as _run_cross
from tests.integration.triton.test_triton_reduced_grid_cross_attention import _tensors
from tests.integration.triton.test_triton_reduced_grid_cross_attention import cross_attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

KERNELS = {
    "self": (rg._rg_fwd, rg._rg_bwd_dq, rg._rg_bwd_dkdv),
    "cross": (xg._xg_fwd, xg._xg_bwd_dq, xg._xg_bwd_dkdv),
    "icosahedral": (ico._ico_fwd, ico._ico_bwd_dq, ico._ico_bwd_dkdv),
}
SELF_CASES = [("O12", (3, 45)), ("H8", (5, 45))]  # windows wider than the polar rows
CROSS_CASES = [("O12", "O24", (7, 27)), ("H16", "H4", (3, 5))]  # coarse to fine and fine to coarse


def _tile_settings(kernels) -> list[dict]:
    """The tile shapes and BLOCK_ITER the autotuner chooses from; pipelining depth does not change the result."""
    settings = []
    for config in kernels[0].configs:
        if config.kwargs not in settings:
            settings.append(config.kwargs)
    return settings


def _pin(monkeypatch, kernels, setting: dict) -> None:
    """Leave each kernel one configuration, with ``setting`` and the fewest pipeline stages."""
    for kernel in kernels:
        matching = [c for c in kernel.configs if c.kwargs == setting]
        monkeypatch.setattr(kernel, "configs", [min(matching, key=lambda c: c.num_stages)])


def _ids(settings: list[dict]) -> list[str]:
    return ["-".join(f"{k}{v}" for k, v in s.items()) for s in settings]


def _run_self(grid_name, kernel_size, qkv, grad_out, backend):
    grid = _grid(grid_name)
    attention = self_attention(grid, kernel_size, backend=backend)
    leaves = [t.detach().clone().requires_grad_(True) for t in qkv]
    out = attention(*leaves, leaves[0].shape[0])
    out.backward(grad_out)
    return [out.detach()] + [t.grad for t in leaves]


def _check_self(grid_name, kernel_size):
    grid = _grid(grid_name)
    qkv = _qkv(grid.num_points, 32, torch.float32, batch=1, heads=2)
    grad_out = torch.randn_like(qkv[0])
    results = _run_self(grid_name, kernel_size, qkv, grad_out, "triton")
    references = _run_self(grid_name, kernel_size, [t.double() for t in qkv], grad_out.double(), "sdpa")
    for name, result, reference in zip(("out", "dq", "dk", "dv"), results, references):
        _assert_close(result, reference, 1e-4, f"{grid_name} {kernel_size} {name}")


def _check_cross(query_name, key_name, kernel_size):
    query_grid, key_grid = _grid(query_name), _grid(key_name)
    qkv = _tensors(query_grid, key_grid, 32, torch.float32, batch=1, heads=2)
    grad_out = torch.randn_like(qkv[0])
    results = _run_cross(cross_attention(query_grid, key_grid, kernel_size, "triton"), qkv, grad_out)
    references = _run_cross(
        cross_attention(query_grid, key_grid, kernel_size, "sdpa"), [t.double() for t in qkv], grad_out.double()
    )
    for name, result, reference in zip(("out", "dq", "dk", "dv"), results, references):
        _assert_close(result, reference, 1e-4, f"{query_name} to {key_name} {name}")


def _check_icosahedral(resolution=4, radius=3):
    tables = IcosahedralNeighbourhood(resolution, radius)
    qkv = _qkv(tables.num_points, 32, torch.float32, batch=1, heads=2)
    grad_out = torch.randn_like(qkv[0])
    out, _, (dq, dk, dv) = _ico_triton(tables, qkv, grad_out)
    for name, result, reference in zip(
        ("out", "dq", "dk", "dv"), (out, dq, dk, dv), _ico_reference(tables, qkv, grad_out)
    ):
        _assert_close(result, reference, 1e-4, name)


@pytest.mark.parametrize("setting", _tile_settings(KERNELS["self"]), ids=_ids(_tile_settings(KERNELS["self"])))
def test_every_self_attention_tile_setting(monkeypatch, setting):
    _pin(monkeypatch, KERNELS["self"], setting)
    for grid_name, kernel_size in SELF_CASES:
        _check_self(grid_name, kernel_size)


@pytest.mark.parametrize("setting", _tile_settings(KERNELS["cross"]), ids=_ids(_tile_settings(KERNELS["cross"])))
def test_every_cross_attention_tile_setting(monkeypatch, setting):
    _pin(monkeypatch, KERNELS["cross"], setting)
    for case in CROSS_CASES:
        _check_cross(*case)


@pytest.mark.parametrize(
    "setting", _tile_settings(KERNELS["icosahedral"]), ids=_ids(_tile_settings(KERNELS["icosahedral"]))
)
def test_every_icosahedral_tile_setting(monkeypatch, setting):
    _pin(monkeypatch, KERNELS["icosahedral"], setting)
    _check_icosahedral()


def test_64_bit_offsets_on_small_inputs(monkeypatch):
    """The 64-bit offset path, switched on for every input, gives the same results."""
    for module in (rg, xg, ico):
        monkeypatch.setattr(module, "_needs_wide", lambda *tensors: True)
    for grid_name, kernel_size in SELF_CASES:
        _check_self(grid_name, kernel_size)
    for case in CROSS_CASES:
        _check_cross(*case)
    _check_icosahedral()


def _views_far_apart(num_points: int, head_dim: int, count: int, dtype) -> list[torch.Tensor]:
    """``count`` ``(1, 1, points, head_dim)`` views into one buffer, with points so far apart that the
    offset of the last point is beyond 2**31 elements.
    """
    stride = 2**31 // (num_points - 1) + 1
    buffer = torch.empty(num_points, stride, device="cuda", dtype=dtype)
    generator = torch.Generator(device="cuda").manual_seed(0)
    views = []
    for i in range(count):
        view = buffer[:, i * head_dim : (i + 1) * head_dim]
        view.copy_(torch.randn(view.shape, generator=generator, device="cuda", dtype=dtype))
        views.append(view[None, None])
    return views


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 16 * 2**30,
    reason="needs a GPU with 16 GB",
)
def test_offsets_beyond_32_bits():
    """Queries, keys and values whose last point lies more than 2**31 elements from the first."""
    grid, kernel_size = _grid("O8"), (5, 7)
    qkv = _views_far_apart(grid.num_points, 32, 3, torch.bfloat16)
    assert rg._needs_wide(*qkv)
    grad_out = torch.randn(1, 1, grid.num_points, 32, device="cuda", dtype=torch.bfloat16)

    leaves = [t.detach().requires_grad_(True) for t in qkv]
    out = self_attention(grid, kernel_size, backend="triton")(*leaves, 1)
    out.backward(grad_out)
    results = [out.detach()] + [t.grad for t in leaves]
    references = _run_self("O8", kernel_size, [t.double() for t in qkv], grad_out.double(), "sdpa")
    for name, result, reference in zip(("out", "dq", "dk", "dv"), results, references):
        _assert_close(result, reference, 3e-2, name)
