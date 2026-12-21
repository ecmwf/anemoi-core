# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from pydantic import TypeAdapter
from scipy.spatial import ConvexHull
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import ICONWaveletAMSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses._icon_wavelet_directional import DIRECTIONAL_FRACTION
from anemoi.training.losses._icon_wavelet_grid import load_icon_hierarchy
from anemoi.training.losses._icon_wavelet_prepare import prepare_directional_cache
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.schemas.training import LossSchemas
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace

GRID_UUID = "b334d9d3-a738-4592-ac4c-aa328452b181"


def _refine(vertices: list, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    midpoints = {}
    central = []
    corners = []
    for a, b, c in triangles:
        edge_ids = []
        for i, j in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((i, j)))
            if edge not in midpoints:
                middle = vertices[i] + vertices[j]
                midpoints[edge] = len(vertices)
                vertices.append(middle / np.linalg.norm(middle))
            edge_ids.append(midpoints[edge])
        ab, bc, ca = edge_ids
        central.append((ab, bc, ca))
        corners.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc)))
    # Native IDs survive on the central children, so siblings are not consecutive.
    return np.asarray(central), np.asarray(corners)


def _coordinates(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.arctan2(xyz[:, 1], xyz[:, 0]), np.arcsin(xyz[:, 2])


@pytest.fixture(scope="module")
def small_icon_grid(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, torch.Tensor]:
    """Write a globally refined B02 fixture with native IDs and spherical areas."""
    nc = pytest.importorskip("netCDF4")
    phi = (1 + np.sqrt(5)) / 2
    poles = np.asarray([(0, a, b * phi) for a, b in product((-1, 1), repeat=2)])
    base = np.concatenate([np.roll(poles, i, axis=1) for i in range(3)])
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    vertices = list(base)
    triangles = ConvexHull(base).simplices
    vertex_birth = np.zeros(len(base), dtype=np.int32)
    cell_birth = np.zeros(len(triangles), dtype=np.int32)
    for level in (1, 2):
        central, corners = _refine(vertices, triangles)
        triangles = np.concatenate((central, corners))
        cell_birth = np.append(cell_birth, np.full(len(corners), level, dtype=np.int32))
        vertex_birth = np.append(vertex_birth, np.full(len(vertices) - len(vertex_birth), level, dtype=np.int32))

    vertices = np.asarray(vertices)
    a, b, c = np.moveaxis(vertices[triangles], 1, 0)
    centres = a + b + c
    centres /= np.linalg.norm(centres, axis=-1, keepdims=True)
    clon, clat = _coordinates(centres)
    vlon, vlat = _coordinates(vertices)
    # Spherical excess in steradians.
    det = np.einsum("ni,ni->n", a, np.cross(b, c))
    denom = 1 + (a * b + b * c + c * a).sum(axis=-1)
    area = 2 * np.arctan2(np.abs(det), denom)
    neighbours = np.empty_like(triangles)
    edges = {}
    for row, (a, b, c) in enumerate(triangles):
        for side, (i, j) in enumerate(((a, b), (b, c), (c, a))):
            edge = tuple(sorted((i, j)))
            if edge in edges:
                other, other_side = edges.pop(edge)
                neighbours[row, side], neighbours[other, other_side] = other, row
            else:
                edges[edge] = row, side
    assert not edges

    path = tmp_path_factory.mktemp("icon") / "icon_r01b02.nc"
    with nc.Dataset(path, mode="w") as grid:
        grid.setncatts(
            {
                "grid_level": 2,
                "grid_root": 1,
                "uuidOfHGrid": GRID_UUID,
                "semi_major_axis": 6_371_000.0,
                "number_of_grid_used": 1,
                "grid_ID": 1,
            },
        )
        for dim, count in (("cell", len(triangles)), ("vertex", len(vertices)), ("nv", 3)):
            grid.createDimension(dim, count)
        for name, dims, values in (
            ("clon", ("cell",), clon),
            ("clat", ("cell",), clat),
            ("vlon", ("vertex",), vlon),
            ("vlat", ("vertex",), vlat),
            ("cell_area", ("cell",), area),
            ("cell_index", ("cell",), np.arange(len(triangles), dtype=np.int32) + 1),
            ("vertex_index", ("vertex",), np.arange(len(vertices), dtype=np.int32) + 1),
            ("refinement_level_c", ("cell",), cell_birth),
            ("refinement_level_v", ("vertex",), vertex_birth),
            ("vertex_of_cell", ("nv", "cell"), triangles.T + 1),
            ("neighbor_cell_index", ("nv", "cell"), neighbours.T + 1),
        ):
            grid.createVariable(name, values.dtype, dims)[:] = values
    return path, torch.from_numpy(np.stack((clat, clon), axis=-1))


def _graph(coordinates: torch.Tensor) -> HeteroData:
    graph = HeteroData()
    graph["icon"].x = coordinates.float()
    return graph


def test_icon_wavelet_factory_scalers_and_cell_order(small_icon_grid: tuple[Path, torch.Tensor]) -> None:
    path, coordinates = small_icon_grid
    resolved = TypeAdapter(LossSchemas).validate_python(
        {
            "_target_": "anemoi.training.losses.ICONWaveletAMSELoss",
            "grid_path": str(path),
            "bottom_level": 0,
            "expected_grid_uuid": GRID_UUID,
            "precision": "float64",
            "predicted_variables": ["b", "a"],
            "scalers": ["variable", "time_steps"],
        },
    )
    variables = torch.tensor([2.0, 3.0], dtype=torch.float64)
    times = torch.tensor([0.75, 0.25], dtype=torch.float64)
    indices = IndexCollection(DictConfig({"forcing": [], "diagnostic": [], "target": []}), {"a": 0, "b": 1})
    generator = torch.Generator().manual_seed(23)
    order = torch.randperm(len(coordinates), generator=generator)
    graph_coords = coordinates[order].clone()
    graph_coords[::2, 1] += 2 * torch.pi
    loss = get_loss_function(
        DictConfig(resolved.model_dump(by_alias=True, exclude_none=True)),
        {"variable": (TensorDim.VARIABLE, variables), "time_steps": (TensorDim.TIME, times)},
        data_indices=indices,
        graph_data=_graph(graph_coords),
        data_node_name="icon",
    )
    assert isinstance(loss, LossVariableMapper)
    assert isinstance(loss.loss, ICONWaveletAMSELoss)

    native = ICONWaveletAMSELoss(path, 0, graph_data=_graph(coordinates), data_node_name="icon", precision="float64")
    shape = (2, 2, 1, len(coordinates), 2)
    pred = torch.randn(shape, generator=generator, requires_grad=True)
    target = torch.randn(shape, generator=generator)
    diagnostic = native.components(pred, target)
    expected = (diagnostic.blend(0.5) * times[None, :, None, None] * variables).sum(dim=1).mean(dim=(0, 1))
    actual = loss(
        pred[..., order, :],
        target[..., order, :],
        squash=False,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_OUTPUT,
    )
    torch.testing.assert_close(actual, expected)
    (actual_grad,) = torch.autograd.grad(actual.mean(), pred)
    (expected_grad,) = torch.autograd.grad(expected.mean(), pred)
    torch.testing.assert_close(actual_grad, expected_grad)
    torch.testing.assert_close(diagnostic.haar_detail_mse + diagnostic.residual_mse, diagnostic.nodal_mse)
    assert torch.all(diagnostic.blend(0.5) >= 0.5 * diagnostic.nodal_mse)
    assert not loss.loss.state_dict()
    assert loss.loss.grid_order_fingerprint != native.grid_order_fingerprint


def test_icon_wavelet_low_power_and_autocast(small_icon_grid: tuple[Path, torch.Tensor]) -> None:
    path, coordinates = small_icon_grid
    loss = ICONWaveletAMSELoss(path, 0, graph_data=_graph(coordinates), data_node_name="icon")
    pred = torch.sin(4 * coordinates[:, 1]).float().reshape(1, 1, 1, -1, 1).requires_grad_()
    zero_target = torch.zeros_like(pred)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        missing_power = loss.components(pred, zero_target)
        no_error = loss(pred, pred.detach())
    assert missing_power.nodal_mse.dtype == torch.float32
    assert missing_power.haar_adjustment.item() == 0
    assert missing_power.morlet_adjustment.item() == 0
    assert no_error.item() == 0
    (matching_grad,) = torch.autograd.grad(no_error, pred)
    (empty_target_grad,) = torch.autograd.grad(missing_power.blend(0.5).sum(), pred)
    assert torch.count_nonzero(matching_grad) == 0
    assert torch.isfinite(empty_target_grad).all()


def test_icon_wavelet_coarser_input_level(small_icon_grid: tuple[Path, torch.Tensor]) -> None:
    path, coordinates = small_icon_grid
    finest = load_icon_hierarchy(path, 0, GRID_UUID)
    retained = coordinates[finest.levels[1].ids - 1]
    loss_config = TypeAdapter(LossSchemas).validate_python(
        {
            "_target_": "anemoi.training.losses.ICONWaveletAMSELoss",
            "grid_path": str(path),
            "input_level": 1,
            "bottom_level": 0,
            "expected_grid_uuid": GRID_UUID,
            "precision": "float64",
            "scalers": [],
        },
    )
    loss = get_loss_function(
        DictConfig(loss_config.model_dump(by_alias=True, exclude_none=True)),
        graph_data=_graph(retained),
        data_node_name="icon",
    )
    assert isinstance(loss, ICONWaveletAMSELoss)
    assert len(loss.stages) == 1
    torch.testing.assert_close(loss.graph_rows, torch.arange(len(retained)))
    fine_areas = finest.levels[2].area
    expected_area_weights = fine_areas[finest.children[2]].sum(axis=1) / fine_areas.sum()
    torch.testing.assert_close(loss.sqrt_area.square(), torch.from_numpy(expected_area_weights))

    lat, lon = retained.T
    pred = (lat.cos() * torch.sin(4 * lon)).reshape(1, 1, 1, -1, 1).requires_grad_()
    target = (lat.cos() * torch.sin(4 * (lon + 0.1))).reshape_as(pred)
    terms = loss.components(pred, target)
    torch.testing.assert_close(terms.haar_detail_mse + terms.residual_mse, terms.nodal_mse)
    score = loss(pred, target)
    (grad,) = torch.autograd.grad(score, pred)
    assert torch.isfinite(score) and score > 0
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0


@pytest.mark.parametrize(
    ("input_level", "bottom_level", "message"),
    [(3, 0, "input_level must be in"), (1, 1, "bottom_level must be in")],
)
def test_icon_wavelet_rejects_invalid_input_level(
    small_icon_grid: tuple[Path, torch.Tensor],
    input_level: int,
    bottom_level: int,
    message: str,
) -> None:
    path, coordinates = small_icon_grid
    with pytest.raises(ValueError, match=message):
        ICONWaveletAMSELoss(path, bottom_level, input_level=input_level, graph_data=_graph(coordinates))


def test_icon_wavelet_rejects_unmatched_grid_and_spatial_scaling(small_icon_grid: tuple[Path, torch.Tensor]) -> None:
    path, coordinates = small_icon_grid
    duplicate = coordinates.clone()
    duplicate[0] = duplicate[1]
    with pytest.raises(ValueError, match="one-to-one coordinate match"):
        ICONWaveletAMSELoss(path, 0, graph_data=_graph(duplicate), data_node_name="icon")
    with pytest.raises(ValueError, match="does not match expected_grid_uuid"):
        ICONWaveletAMSELoss(path, 0, graph_data=_graph(coordinates), data_node_name="icon", expected_grid_uuid="wrong")

    loss = ICONWaveletAMSELoss(path, 0, graph_data=_graph(coordinates), data_node_name="icon")
    with pytest.raises(ValueError, match="Remove GRID scaler"):
        loss.add_scaler(-2, torch.ones(len(coordinates)), name="node_weights")
    field = torch.zeros(1, 1, 1, len(coordinates), 1)
    with pytest.raises(ValueError, match="one rank per model"):
        loss(field, field, grid_shard_slice=slice(0, len(coordinates)))
    with pytest.raises(ValueError, match="Expected complete ICON"):
        loss(field[..., ::2, :], field[..., ::2, :])


def test_icon_wavelet_directional_objectives_and_completion(
    small_icon_grid: tuple[Path, torch.Tensor],
    tmp_path: Path,
) -> None:
    path, coordinates = small_icon_grid
    grid = load_icon_hierarchy(path, 0, GRID_UUID)
    cache = tmp_path / "directional.npz"
    upper = prepare_directional_cache(grid, cache, support=16)
    kwargs = {
        "graph_data": _graph(coordinates),
        "data_node_name": "icon",
        "precision": "float64",
        "support": 16,
        "directional_cache_path": cache,
    }
    direct_config = TypeAdapter(LossSchemas).validate_python(
        {
            "_target_": "anemoi.training.losses.ICONWaveletAMSELoss",
            "grid_path": str(path),
            "bottom_level": 0,
            "method": "direct",
            "precision": "float64",
            "support": 16,
            "directional_cache_path": str(cache),
            "scalers": [],
        },
    )
    direct = get_loss_function(
        DictConfig(direct_config.model_dump(by_alias=True, exclude_none=True)),
        graph_data=kwargs["graph_data"],
        data_node_name="icon",
    )
    assert isinstance(direct, ICONWaveletAMSELoss)
    complete = ICONWaveletAMSELoss(path, 0, method="complete", completion_degree=4, **kwargs)
    generator = torch.Generator().manual_seed(42)
    pred = torch.randn((2, 1, 1, len(coordinates), 2), dtype=torch.float64, generator=generator, requires_grad=True)
    target = torch.randn(pred.shape, dtype=torch.float64, generator=generator)
    direct_terms, complete_terms = direct.components(pred, target), complete.components(pred, target)
    torch.testing.assert_close(direct_terms.quadratic, direct_terms.nodal_mse)
    torch.testing.assert_close(direct_terms.haar_adjustment, torch.zeros_like(direct_terms.nodal_mse))
    torch.testing.assert_close(direct_terms.short_adjustment, complete_terms.short_adjustment)
    torch.testing.assert_close(direct_terms.morlet_adjustment, complete_terms.morlet_adjustment)
    torch.testing.assert_close(
        complete_terms.total - direct_terms.total,
        complete_terms.quadratic - direct_terms.nodal_mse + complete_terms.haar_adjustment,
    )

    bank = complete.directional
    eye = torch.eye(len(coordinates), dtype=torch.float64)
    gram = bank.gram(eye, complete.stages)
    torch.testing.assert_close(gram, gram.T, atol=1e-14, rtol=0)
    spectrum, vectors = torch.linalg.eigh(gram)
    np.testing.assert_allclose(spectrum[-1].item(), upper, rtol=2e-6)
    x = spectrum / upper
    response = np.polynomial.chebyshev.chebval((2 * x - 1).numpy(), bank.coefficients)
    error = ((pred - target).transpose(-1, -2) * complete.sqrt_area) @ vectors
    expected_quadratic = (error.square() * (DIRECTIONAL_FRACTION * x + torch.from_numpy(response).square())).sum(-1)
    torch.testing.assert_close(complete_terms.quadratic, expected_quadratic)
    torch.testing.assert_close(bank.correct(complete.sqrt_area, complete.stages), complete.sqrt_area)

    direction = torch.randn(pred.shape, dtype=torch.float64, generator=generator)
    for loss in (direct, complete):
        score = loss(pred, target)
        (gradient,) = torch.autograd.grad(score, pred)
        with torch.no_grad():
            fd = (loss(pred + 1e-5 * direction, target) - loss(pred - 1e-5 * direction, target)) / 2e-5
        torch.testing.assert_close((gradient * direction).sum(), fd, atol=1e-8, rtol=1e-6)
        assert loss(pred, pred).item() == 0

    with pytest.raises(ValueError, match="cache does not match"):
        ICONWaveletAMSELoss(path, 1, method="direct", **kwargs)
