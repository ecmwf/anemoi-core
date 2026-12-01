# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch

from anemoi.models.layers.reduced_grid import ReducedGrid
from anemoi.models.layers.reduced_grid import matching_position
from anemoi.models.layers.reduced_grid_neighbourhood import ReducedGridAttentionWrapper
from anemoi.models.layers.reduced_grid_neighbourhood import ReducedGridNeighbourhood
from anemoi.models.triton.utils import is_hip

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

CASES = [
    # grid, kernel size, head dim
    ("O8", (5, 7), 16),
    ("O16", (7, 13), 32),
    ("O24", (3, 19), 64),  # window nearly as wide as the polar rows
    ("O16", (9, 3), 32),
    ("O12", (1, 5), 32),
    ("O8", (5, 27), 32),  # window wider than the rows next to the poles
    ("O12", (3, 45), 32),  # window wider than twice the shortest row
    ("H4", (3, 5), 32),  # HEALPix, rings shifted by half a spacing
    ("H8", (5, 13), 64),
    ("H8", (5, 45), 32),  # window wider than the polar rings of 4, 8, ... points
    ("H16", (7, 13), 32),
]


def _family(grid: ReducedGrid) -> str:
    return "healpix" if grid.is_shifted else "octahedral"


def self_attention(grid: ReducedGrid, kernel_size, backend: str) -> ReducedGridAttentionWrapper:
    """Neighbourhood self attention on ``grid``, with the points in grid order."""
    neighbourhood = ReducedGridNeighbourhood(
        _family(grid), tuple(kernel_size), backend, grid, grid, is_self_attention=True
    )
    return ReducedGridAttentionWrapper(neighbourhood)


def cross_attention(
    query_grid: ReducedGrid, key_grid: ReducedGrid, kernel_size, backend: str
) -> ReducedGridAttentionWrapper:
    """Neighbourhood cross attention from ``query_grid`` to ``key_grid``, with the points in grid order."""
    neighbourhood = ReducedGridNeighbourhood(_family(key_grid), tuple(kernel_size), backend, query_grid, key_grid)
    return ReducedGridAttentionWrapper(neighbourhood)


def _grid(name: str) -> ReducedGrid:
    """``"O16"`` is the octahedral grid O16, ``"H8"`` the HEALPix grid with nside 8 in ring ordering."""
    return ReducedGrid.octahedral(int(name[1:])) if name[0] == "O" else ReducedGrid.healpix(int(name[1:]))


def _qkv(num_points, head_dim, dtype, batch=2, heads=3):
    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (batch, heads, num_points, head_dim)
    return [torch.randn(shape, generator=generator, device="cuda", dtype=dtype) for _ in range(3)]


def _run(backend, grid, kernel_size, qkv, grad_out):
    attention = self_attention(grid, kernel_size, backend=backend)
    qkv = [t.detach().clone().requires_grad_(True) for t in qkv]
    out = attention(*qkv, qkv[0].shape[0])
    out.backward(grad_out)
    return [out.detach()] + [t.grad for t in qkv]


@pytest.mark.parametrize(("grid_name", "kernel_size", "head_dim"), CASES)
@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, 1e-4), (torch.bfloat16, 3e-2)])
def test_triton_matches_dense_mask(grid_name, kernel_size, head_dim, dtype, tolerance):
    """Forward and gradients agree with the dense-mask reference computed in float64."""
    grid = _grid(grid_name)
    qkv = _qkv(grid.num_points, head_dim, dtype)
    grad_out = torch.randn_like(qkv[0])

    results = _run("triton", grid, kernel_size, qkv, grad_out)
    references = _run("sdpa", grid, kernel_size, [t.double() for t in qkv], grad_out.double())
    for name, result, reference in zip(("out", "dq", "dk", "dv"), results, references):
        scale = reference.abs().max()
        torch.testing.assert_close(result.double() / scale, reference / scale, rtol=tolerance, atol=tolerance, msg=name)


@pytest.mark.parametrize("grid_name", ["O16", "H8"])
def test_triton_float32_follows_torch_matmul_precision(grid_name):
    """Float32 inputs multiply in full float32 at "highest" and in TF32 at "high", as PyTorch's matmuls do."""
    if is_hip():
        pytest.skip("AMD GPUs always multiply float32 in full precision")
    grid, kernel_size = _grid(grid_name), (5, 7)
    qkv = _qkv(grid.num_points, 32, torch.float32)
    grad_out = torch.randn_like(qkv[0])
    references = _run("sdpa", grid, kernel_size, [t.double() for t in qkv], grad_out.double())

    full = _run("triton", grid, kernel_size, qkv, grad_out)
    torch.set_float32_matmul_precision("high")
    try:
        tf32 = _run("triton", grid, kernel_size, qkv, grad_out)
    finally:
        torch.set_float32_matmul_precision("highest")
    for name, a, b, reference in zip(("out", "dq", "dk", "dv"), full, tf32, references):
        scale = reference.abs().max()
        torch.testing.assert_close(a.double() / scale, reference / scale, rtol=1e-4, atol=1e-4, msg=name)
        torch.testing.assert_close(b.double() / scale, reference / scale, rtol=1e-2, atol=1e-2, msg=name)
        assert ((a - b).abs().max() / scale).item() > 1e-5, f"{name}: TF32 gave the full float32 result"


def test_triton_refuses_float64():
    grid = _grid("O8")
    qkv = _qkv(grid.num_points, 32, torch.float64)
    with pytest.raises(ValueError, match="sdpa"):
        self_attention(grid, (3, 5), backend="triton")(*qkv, qkv[0].shape[0])


def _relative_error(result, reference):
    return ((result.double() - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize("grid_name", ["O16", "H8"])
def test_triton_bfloat16_gradients_with_offset_keys(grid_name):
    """Keys sharing a large common offset do not leak it into dQ (GProj, https://arxiv.org/abs/2609.34272)."""
    grid, kernel_size, head_dim = _grid(grid_name), (5, 7), 64
    q, k, v = _qkv(grid.num_points, head_dim, torch.float32)
    offset = torch.randn(head_dim, generator=torch.Generator().manual_seed(1)).cuda()
    k = k + 100 * head_dim**0.5 * offset / offset.norm()
    qkv = [t.bfloat16() for t in (q, k, v)]
    grad_out = torch.randn_like(qkv[0])

    results = _run("triton", grid, kernel_size, qkv, grad_out)
    references = _run("sdpa", grid, kernel_size, [t.double() for t in qkv], grad_out.double())
    for name, result, reference in zip(("dq", "dk", "dv"), results[1:], references[1:]):
        assert _relative_error(result, reference) < 1e-2, name


@pytest.mark.parametrize("grid_name", ["O16", "H8"])
def test_triton_bfloat16_dk_with_nearly_one_hot_attention(grid_name):
    """The winning key retains its gradient when the saved output rounds to its value."""
    grid, kernel_size = _grid(grid_name), (5, 7)
    dense = self_attention(grid, kernel_size, backend="sdpa")
    query = grid.num_points // 2
    keys = dense.build_mask(torch.device("cuda"))[query].nonzero().flatten()[:2]
    q = torch.zeros(1, 1, grid.num_points, 64, device="cuda", dtype=torch.bfloat16)
    k, v, grad_out = torch.zeros_like(q), torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0] = 8.0
    k[..., 0] = -80.0
    k[..., keys[0], 0], k[..., keys[1], 0] = 0.0, -8.0
    v[..., keys[0], 0] = 1.0
    grad_out[..., query, 0] = 1.0

    # Scaling by 1/sqrt(64) gives logits 0, -8 and -80. The output rounds to 1 in BF16,
    # making uncorrected ds zero at the winning key, whose exact dK is about 3.35e-4.
    qkv = [q, k, v]
    _, _, dk, _ = _run("triton", grid, kernel_size, qkv, grad_out)
    _, _, reference, _ = _run("sdpa", grid, kernel_size, [t.double() for t in qkv], grad_out.double())
    torch.testing.assert_close(dk.double(), reference, rtol=1e-2, atol=1e-7)


@pytest.mark.parametrize("grid_name", ["O16", "H8"])
def test_triton_bfloat16_dq_ignores_a_key_coordinate_the_queries_do_not_see(grid_name):
    """With every query 0 in one coordinate and every key sharing a large value there, dQ is 0 in it."""
    grid, kernel_size = _grid(grid_name), (5, 7)
    q, k, v = _qkv(grid.num_points, 32, torch.float32)
    q[..., 0] = 0.0
    k[..., 0] = 4096.0
    qkv = [t.bfloat16() for t in (q, k, v)]

    _, dq, _, _ = _run("triton", grid, kernel_size, qkv, torch.randn_like(qkv[0]))
    dq = dq.double()
    assert dq[..., 0].abs().max() < 1e-2 * dq.pow(2).mean().sqrt()


@pytest.mark.parametrize("grid_name", ["O16", "H8"])
def test_triton_output_depends_only_on_keys_in_the_window(grid_name):
    """Changing one key and value changes exactly the outputs of the queries whose window holds it."""
    grid, kernel_size = _grid(grid_name), (5, 7)
    q, k, v = _qkv(grid.num_points, 32, torch.float32)
    attention = self_attention(grid, kernel_size, backend="triton")
    out = attention(q, k, v, q.shape[0])

    mask = self_attention(grid, kernel_size, backend="sdpa").build_mask(torch.device("cuda"))
    for key in (0, int(grid.row_starts[10]) + 3, grid.num_points - 1):
        k2, v2 = k.clone(), v.clone()
        k2[..., key, :] += 10.0
        v2[..., key, :] -= 10.0
        changed = (attention(q, k2, v2, q.shape[0]) - out).abs().amax(dim=(0, 1, 3)) > 0
        assert torch.equal(changed, mask[:, key]), f"key {key}"


def test_triton_on_o96_matches_brute_force():
    """At full O96 size, sampled outputs agree with attention worked out directly from the windows."""
    grid, kernel_size = ReducedGrid.octahedral(96), (7, 13)
    q, k, v = _qkv(grid.num_points, 64, torch.bfloat16, batch=1, heads=4)
    out = self_attention(grid, kernel_size, backend="triton")(q, k, v, q.shape[0])

    rows, positions = (t.cuda() for t in grid.rows_and_positions())
    lengths = torch.tensor(grid.row_lengths, device="cuda")
    starts = grid.row_starts.cuda()
    points = torch.cat(
        [
            torch.randint(0, grid.num_points, (500,), device="cuda"),
            torch.tensor([0, grid.num_points - 1], device="cuda"),
        ]
    )

    # Rows within kernel_size[0] // 2 of the query's row; rows 0-2 from a pole and the query's own row
    # 0-2 from it, together less than 3, are reached over the pole and taken whole.
    radius = kernel_size[0] // 2
    key_rows = rows[points, None] + torch.arange(-radius, radius + 1, device="cuda")  # (points, rows)
    in_grid = (key_rows >= 0) & (key_rows < grid.num_rows)
    key_rows = key_rows.clamp(0, grid.num_rows - 1)
    from_pole = torch.minimum(key_rows, grid.num_rows - 1 - key_rows)
    own_from_pole = torch.minimum(rows[points], grid.num_rows - 1 - rows[points])[:, None]
    same_pole = (key_rows < grid.num_rows // 2) == (rows[points, None] < grid.num_rows // 2)
    whole = same_pole & (from_pole + own_from_pole < radius)
    widest = max(kernel_size[1], max(grid.row_lengths[:radius]))
    offsets = torch.arange(widest, device="cuda")
    centre = matching_position(positions[points, None], lengths[rows[points], None], lengths[key_rows])
    first = torch.where(whole, 0, centre - kernel_size[1] // 2)
    key_pos = torch.remainder(first[..., None] + offsets, lengths[key_rows][..., None])
    used = in_grid[..., None] & (offsets < torch.where(whole, lengths[key_rows], kernel_size[1])[..., None])
    keys = (starts[key_rows][..., None] + key_pos).reshape(len(points), -1)  # (points, window)
    used = used.reshape(len(points), -1)

    qp = q[0][:, points].float()
    kp, vp = k[0][:, keys].float(), v[0][:, keys].float()
    scores = torch.einsum("hpd,hpwd->hpw", qp, kp) * 64**-0.5
    scores = scores.masked_fill(~used, float("-inf"))
    expected = torch.einsum("hpw,hpwd->hpd", scores.softmax(-1), vp)
    got = out[0][:, points].float()
    torch.testing.assert_close(got / expected.abs().max(), expected / expected.abs().max(), rtol=2e-2, atol=2e-2)
