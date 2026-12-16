# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import einops
import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from pydantic import TypeAdapter, ValidationError
from scipy.spatial import cKDTree
from torch_geometric.data import HeteroData

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources.gridded import GriddedSource
from anemoi.models.layers.spectral_helpers import legendre_gauss_weights
from anemoi.models.schemas.schema_utils import DatasetDict
from anemoi.training.losses import CombinedLoss, GraphOrientationScoreLoss, MultiscaleLossWrapper, get_loss_function
from anemoi.training.losses.energy_score import pointwise_energy_score
from anemoi.training.losses.graph_orientation_score import ROOT_FLOOR
from anemoi.training.schemas.training import GraphOrientationScoreLossSchema, LossSchemas, MultiScaleLossSchema


def octahedral_lons_per_lat(nlat: int) -> list[int]:
    """Number of points on each latitude ring of an octahedral grid, from pole to pole."""
    lons_per_lat = [20 + 4 * i for i in range(nlat // 2)]
    return lons_per_lat + lons_per_lat[::-1]


NLAT = 32
LONS_PER_LAT = octahedral_lons_per_lat(NLAT)
LONS_PER_LAT_O64 = octahedral_lons_per_lat(64)
EARTH_RADIUS_KM = 6371.0


def _view(data: torch.Tensor) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"v{i}" for i in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[-2], 2, device=data.device),
        layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
    )


def knn(neighbours: int) -> dict:
    return {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": neighbours}


def cutoff(distance_km: float, most: int) -> dict:
    return {
        "_target_": "anemoi.graphs.edges.CutOffEdges",
        "cutoff_distance_km": distance_km,
        "max_num_neighbours": most,
    }


# On the O32 test grid and the O64 grid of the GPU tests, the numbers of neighbours within these distances differ
# between points.
CUTOFF = {"difference_edges": cutoff(920.0, 64), "pooling_edges": cutoff(1600.0, 128)}
CUTOFF_O64 = {"difference_edges": cutoff(510.0, 64), "pooling_edges": cutoff(900.0, 128)}


def grid(nlat: int = NLAT) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes in radians of the octahedral grid, ring by ring from north to south."""
    lons_per_lat = octahedral_lons_per_lat(nlat)
    nodes, _ = legendre_gauss_weights(nlat)
    lat = np.repeat(np.arcsin(np.flip(nodes)), lons_per_lat)
    lon = np.concatenate([2.0 * np.pi * np.arange(n) / n for n in lons_per_lat])
    return lat, lon


def unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def graph_data(nlat: int = NLAT) -> HeteroData:
    lat, lon = grid(nlat)
    graph = HeteroData()
    graph["data"].x = torch.from_numpy(np.stack([lat, lon], axis=-1)).float()
    graph["data"].num_nodes = len(lat)
    return graph


def make_loss(nlat: int = NLAT, **kwargs) -> GraphOrientationScoreLoss:
    kwargs.setdefault("difference_edges", knn(9))
    kwargs.setdefault("pooling_edges", knn(32))
    return GraphOrientationScoreLoss(graph_data=graph_data(nlat), **kwargs)


def directions(loss: GraphOrientationScoreLoss, field: np.ndarray) -> torch.Tensor:
    """Direction vectors [grid, 2] of one field."""
    return loss.direction(torch.from_numpy(field)[:, None], loss.tables(torch.float64))[..., 0]


@pytest.mark.parametrize(
    ("crests", "sign"),
    [("north-south", 1.0), ("east-west", -1.0)],
)
def test_direction_follows_the_crests(crests: str, sign: float) -> None:
    """Crests running north-south change fastest towards the east, which makes J_ee larger than J_nn."""
    lat, lon = grid()
    field = np.sin(6 * lon) if crests == "north-south" else np.sin(12 * lat)
    direction = directions(make_loss(), field)
    band = torch.from_numpy(np.abs(lat) < np.deg2rad(30))
    assert (sign * direction[band, 0] > 0).double().mean() > 0.95
    assert direction[band, 1].abs().mean() < 0.1 * direction[band, 0].abs().mean()


def test_direction_does_not_depend_on_where_the_crests_sit() -> None:
    """Averaged over more than a wavelength, the direction stays the same when the crests move."""
    lat, lon = grid(64)
    loss = make_loss(64, pooling_edges=knn(129))  # about 1.5 wavelengths of sin(24 lon) across
    band = torch.from_numpy(np.abs(lat) < np.deg2rad(30))
    first = directions(loss, np.sin(24 * lon))[band]
    moved = directions(loss, np.sin(24 * lon + 1.0))[band]
    assert (first - moved).norm(dim=-1).mean() < 0.05 * first.norm(dim=-1).mean()


def test_score_is_the_energy_score_of_the_directions_for_each_variable() -> None:
    generator = torch.Generator().manual_seed(0)
    n_points = sum(LONS_PER_LAT)
    pred = torch.randn(1, 2, 3, n_points, 2, dtype=torch.float64, generator=generator)
    target = torch.randn(1, 2, 1, n_points, 2, dtype=torch.float64, generator=generator)
    loss = make_loss(fair=True)
    tables = loss.tables(torch.float64)

    expected = torch.zeros(1, 2, n_points, 2, dtype=torch.float64)
    for variable in range(2):
        pred_direction = loss.direction(pred[..., variable : variable + 1], tables)[..., 0]  # [b, t, e, grid, 2]
        target_direction = loss.direction(target[:, :, 0, :, variable : variable + 1], tables)[..., 0]
        expected[..., variable] = pointwise_energy_score(
            pred_direction.movedim(-1, -2),  # [b, t, e, 2, grid]
            target_direction.movedim(-1, -2),
            alpha=1.0,
        )
    torch.testing.assert_close(loss(_view(pred), _view(target), squash=False), expected.sum(dim=(0, 1, 2)))


def reference_scores(loss: GraphOrientationScoreLoss, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The score from the loss's neighbour lists alone, with plain operations for autograd: ``[b, t, grid, v]``.

    The fit, the local directions and the averaging weights are built here from latitude and longitude, with a
    pseudo-inverse for the fit, independently of how the loss works them out.
    """
    n_points = loss.geometry.shape[0]
    nlat = {sum(octahedral_lons_per_lat(n)): n for n in (8, NLAT, 64)}[n_points]
    lat, lon = graph_data(nlat)["data"].x.double().numpy().T
    points = unit_vectors(lat, lon)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)

    near = loss.difference_index.cpu().numpy().astype(np.int64)
    active = near >= 0
    near = np.where(active, near, np.arange(n_points)[:, None])
    step = points[near] - points[:, None]
    step_east, step_north = np.einsum("pnc, pc -> pn", step, east), np.einsum("pnc, pc -> pn", step, north)
    length = np.where(active, np.hypot(step_east, step_north), 1.0)
    unit_east, unit_north = step_east / length, step_north / length
    design = np.stack([unit_east**2, unit_north**2, 2.0 * unit_east * unit_north], axis=-1) * active[..., None]
    scale = np.where(active, length[active].mean() / length, 0.0)
    fit = np.linalg.pinv(design) * scale[:, None, :]  # [point, 3, neighbour]

    sources = loss.pooling_index.cpu().numpy().astype(np.int64)
    in_pool = sources >= 0
    sources = np.where(in_pool, sources, np.arange(n_points)[:, None])
    distance_squared = np.where(in_pool, ((points[sources] - points[:, None]) ** 2).sum(-1), 0.0)
    reach_squared = 1.05**2 * distance_squared.max(1, keepdims=True)
    weights = np.where(in_pool, np.clip(1.0 - distance_squared / reach_squared, 0.0, None) ** 2, 0.0)
    weights /= weights.sum(1, keepdims=True)

    def entries(u: np.ndarray, w: np.ndarray) -> np.ndarray:
        pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        return np.stack([u[:, a] * w[:, b] for a, b in pairs], axis=-1)  # [point, 6]

    count = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    mixed = entries(east, north) + entries(north, east)
    basis = np.stack([entries(east, east), entries(north, north), mixed], axis=1)
    readers = np.stack([entries(east, east) * count, entries(north, north) * count, mixed * count / 2.0], axis=1)

    device, dtype = pred.device, pred.dtype

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(device, dtype)

    matrix = torch.sparse_coo_tensor(
        torch.from_numpy(np.stack([np.repeat(np.arange(n_points), sources.shape[1]), sources.ravel()])),
        torch.from_numpy(weights.ravel()),
        (n_points, n_points),
    ).to(device, dtype)
    near_index = torch.from_numpy(near).to(device)

    def direction(values: torch.Tensor) -> torch.Tensor:
        steepness = (values[..., near_index, :] - values[..., :, None, :]).abs()
        local = torch.einsum("pcn, ...pnv -> ...pcv", tensor(fit), steepness)
        full = torch.einsum("...pcv, pce -> ...pev", local, tensor(basis))
        columns = full.movedim(-3, 0)
        averaged = torch.sparse.mm(matrix, columns.reshape(columns.shape[0], -1)).reshape(columns.shape).movedim(0, -3)
        j_ee, j_nn, j_en = torch.einsum("...pev, pre -> ...prv", averaged, tensor(readers)).unbind(-2)
        return torch.stack([j_ee - j_nn, 2.0 * j_en, loss.steepness_weight * (j_ee + j_nn)], dim=-2)

    pred_vector = einops.rearrange(direction(pred), "b t e p c v -> b t v e c p")
    target_vector = einops.rearrange(direction(target[:, :, 0]), "b t p c v -> b t v c p")
    score = pointwise_energy_score(pred_vector, target_vector, alpha=1.0 if loss.fair else 0.0)
    return einops.rearrange(score, "b t v p -> b t p v")


@pytest.mark.parametrize("edges", [{}, CUTOFF], ids=["nearest", "cutoff"])
@pytest.mark.parametrize("chunk_variables", [None, 1, 2])
@pytest.mark.parametrize("fair", [True, False])
def test_torch_backend_matches_the_reference(chunk_variables: int | None, fair: bool, edges: dict) -> None:
    """The PyTorch backend, in any chunks of variables, gives the reference scores and their autograd slopes."""
    generator = torch.Generator().manual_seed(3)
    n_points = sum(LONS_PER_LAT)
    pred = torch.randn(2, 1, 3, n_points, 3, dtype=torch.float64, generator=generator)
    target = torch.randn(2, 1, 1, n_points, 3, dtype=torch.float64, generator=generator)
    weights = torch.randn(2, 1, n_points, 3, dtype=torch.float64, generator=generator)
    loss = make_loss(fair=fair, chunk_variables=chunk_variables, **edges)

    x = pred.clone().requires_grad_()
    expected = reference_scores(loss, x, target)
    (expected_grad,) = torch.autograd.grad((expected * weights).sum(), x)

    x = pred.clone().requires_grad_()
    scores = loss._compute_local_score_tensor(x, target[:, :, 0], None, None, None, None)
    (grad,) = torch.autograd.grad((scores * weights).sum(), x)

    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize("steepness_weight", [0.0, 0.3])
def test_torch_backend_matches_the_reference_for_other_steepness_weights(steepness_weight: float) -> None:
    generator = torch.Generator().manual_seed(6)
    n_points = sum(LONS_PER_LAT)
    pred = torch.randn(1, 1, 3, n_points, 2, dtype=torch.float64, generator=generator)
    target = torch.randn(1, 1, 1, n_points, 2, dtype=torch.float64, generator=generator)
    loss = make_loss(steepness_weight=steepness_weight)

    x = pred.clone().requires_grad_()
    expected = reference_scores(loss, x, target)
    (expected_grad,) = torch.autograd.grad(expected.sum(), x)
    x = pred.clone().requires_grad_()
    scores = loss._compute_local_score_tensor(x, target[:, :, 0], None, None, None, None)
    (grad,) = torch.autograd.grad(scores.sum(), x)

    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(grad, expected_grad)


def test_total_steepness_scores_edges_whose_directions_cancel() -> None:
    """Square blocks have edges both ways, so no direction; only the total steepness tells them from a flat field.

    Near the equator the cells of this checkerboard are close to square.
    """
    lat, lon = grid()
    n_points = len(lat)
    board = torch.from_numpy(np.sign(np.sin(8 * lon) * np.sin(8 * lat)))[None, None, None, :, None]
    flat = torch.zeros(1, 1, n_points, 1, dtype=torch.float64)
    ensemble = board.expand(-1, -1, 3, -1, -1)
    equator = torch.from_numpy(np.abs(lat) < np.deg2rad(15))

    def score(steepness_weight: float) -> torch.Tensor:
        loss = make_loss(steepness_weight=steepness_weight)
        return loss._compute_local_score_tensor(ensemble, flat, None, None, None, None)[0, 0, equator, 0].mean()

    assert score(1.0) > 5 * score(0.0)


def tangent_gradient(loss: GraphOrientationScoreLoss, point: int, angle: float) -> np.ndarray:
    """Vector in the tangent plane of ``point``, at ``angle`` from its east direction, in the loss's own geometry."""
    _, east, north = (frame[point].numpy() for frame in loss._frames())
    return np.cos(angle) * east + np.sin(angle) * north


def test_squared_fit_of_a_linear_field_is_its_gradient_squared() -> None:
    """For a field that changes linearly in a point's tangent plane, the local squared fit is exactly g g^T."""
    loss = make_loss(48, difference_edges=knn(33), pooling_edges=knn(128), steepness_fit="squared")
    points = loss.geometry[:, :3].numpy()
    tables = loss.tables(torch.float64)
    typical = float(loss.typical_length)
    for point in (len(points) // 2 + 7, len(points) // 5, 3):
        for angle in np.deg2rad([0.0, 20.0, 45.0, 100.0, 160.0]):
            gradient = tangent_gradient(loss, point, angle)
            values = torch.from_numpy(points @ gradient)
            differences = values[tables["near"][point]] - values[point]
            q_ee, q_nn, q_en = (tables["fit"][point] @ differences**2).numpy()
            expected = typical**2 * np.array([np.cos(angle) ** 2, np.sin(angle) ** 2, np.cos(angle) * np.sin(angle)])
            np.testing.assert_allclose([q_ee, q_nn, q_en], expected, atol=1e-12 * typical**2)


def test_square_root_gives_the_vector_of_the_matrix_square_root() -> None:
    """Away from straight edges, the closed form equals the square root from the eigenvalues of Q."""
    generator = torch.Generator().manual_seed(3)
    root = torch.randn(200, 2, 2, dtype=torch.float64, generator=generator)
    q = root @ root.mT + 0.3 * torch.eye(2, dtype=torch.float64)
    vector = torch.stack([q[:, 0, 0] - q[:, 1, 1], 2 * q[:, 0, 1], q[:, 0, 0] + q[:, 1, 1]], dim=-1)
    values, vectors = torch.linalg.eigh(q)
    square_root = vectors @ torch.diag_embed(values.sqrt()) @ vectors.mT
    expected = torch.stack(
        [
            square_root[:, 0, 0] - square_root[:, 1, 1],
            2 * square_root[:, 0, 1],
            0.3 * (square_root[:, 0, 0] + square_root[:, 1, 1]),
        ],
        dim=-1,
    )
    result = GraphOrientationScoreLoss.square_root(vector[..., None], 0.3)[..., 0]
    torch.testing.assert_close(result, expected, rtol=1e-3, atol=0.0)


def test_square_root_sets_eigenvalues_below_0_to_0() -> None:
    """A fitted Q with eigenvalues (3, -1), or both below 0, scores as diag(3, 0), or as no steepness at all."""
    q_ee, q_nn = 3.0, -1.0
    vector = torch.tensor([[[q_ee - q_nn], [0.0], [q_ee + q_nn]], [[1.0], [0.0], [-3.0]]], dtype=torch.float64)
    result = GraphOrientationScoreLoss.square_root(vector, 1.0)[..., 0]
    expected = GraphOrientationScoreLoss.square_root(torch.tensor([[3.0], [0.0], [3.0]], dtype=torch.float64), 1.0)
    torch.testing.assert_close(result[0], expected[:, 0])
    torch.testing.assert_close(result[1], torch.zeros(3, dtype=torch.float64), atol=1e-4, rtol=0.0)


def test_square_root_of_a_straight_edge_keeps_its_direction_and_steepness() -> None:
    """Q = g g^T has determinant 0; the small term under its root costs only a little of the direction strength."""
    angle = np.deg2rad(35.0)
    size = 2.5
    vector = torch.tensor([[np.cos(2 * angle)], [np.sin(2 * angle)], [1.0]], dtype=torch.float64) * size**2
    a, b, steepness = GraphOrientationScoreLoss.square_root(vector, 0.5)[:, 0].tolist()
    assert np.isclose(0.5 * np.arctan2(b, a), angle)
    assert np.isclose(steepness, 0.5 * size * np.sqrt(1 + 2 * ROOT_FLOOR))
    assert np.isclose(np.hypot(a, b) / (steepness / 0.5), 1 / (1 + 2 * ROOT_FLOOR))


def test_squared_fit_treats_every_direction_of_a_linear_field_alike() -> None:
    """Direction, direction strength and steepness of a linear field barely depend on how it lies on the grid."""
    lat, lon = grid(48)
    loss = make_loss(48, difference_edges=knn(33), pooling_edges=knn(128), steepness_fit="squared")
    points = loss.geometry[:, :3].numpy()
    tables = loss.tables(torch.float64)
    typical = float(loss.typical_length)
    equator = int(np.argmin(np.abs(lat) + np.abs(lon - 0.3)))
    middle = int(np.argmin(np.abs(lat - 0.8) + np.abs(lon - 0.3)))
    for point in (equator, middle):
        strengths, steepnesses = [], []
        for angle in np.deg2rad(np.arange(0.0, 180.0, 7.5)):
            field = torch.from_numpy(points @ tangent_gradient(loss, point, angle))[:, None]
            v_0, v_1, v_2 = loss.direction(field, tables)[point, :, 0].tolist()
            error = (0.5 * np.arctan2(v_1, v_0) - angle + np.pi / 2) % np.pi - np.pi / 2
            assert abs(np.rad2deg(error)) < 0.1
            strengths.append(np.hypot(v_0, v_1) / v_2)
            steepnesses.append(v_2 / typical)
        assert max(strengths) / min(strengths) < 1.04
        assert min(strengths) > 0.92
        np.testing.assert_allclose(steepnesses, 1.0, atol=0.015)


def noisy_ensemble(base: np.ndarray, members: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(6)
    field = torch.from_numpy(base)
    noise = torch.randn(1, 1, members + 1, len(base), 1, dtype=torch.float64, generator=generator)
    values = field[None, None, None, :, None] + 0.01 * noise
    return values[:, :, :members], values[:, :, members:]


def squared_score_gradient(base: np.ndarray, nlat: int = 32) -> torch.Tensor:
    loss = make_loss(nlat, difference_edges=knn(17), pooling_edges=knn(64), steepness_fit="squared")
    pred, target = noisy_ensemble(base)
    pred.requires_grad_()
    loss(_view(pred), _view(target)).backward()
    return pred.grad


def test_squared_fit_has_gradients_of_normal_size_at_straight_edges_and_flat_fields() -> None:
    lat, lon = grid()
    points = unit_vectors(lat, lon)
    edge = squared_score_gradient(np.tanh(points @ np.array([0.3, 0.5, 0.81]) / 0.05))
    flat = squared_score_gradient(np.zeros(len(lat)))
    rough = squared_score_gradient(np.random.default_rng(1).standard_normal(len(lat)))
    assert torch.isfinite(edge).all()
    assert torch.isfinite(flat).all()
    assert edge.abs().max() < 3 * rough.abs().max()
    assert flat.abs().max() < 3 * rough.abs().max()


def test_squared_fit_has_finite_gradients_for_constant_fields() -> None:
    n_points = sum(LONS_PER_LAT)
    pred = torch.zeros(1, 1, 3, n_points, 1, requires_grad=True)
    make_loss(steepness_fit="squared")(_view(pred), _view(torch.zeros(1, 1, 1, n_points, 1))).backward()
    assert torch.isfinite(pred.grad).all()


def test_squared_fit_passes_gradcheck() -> None:
    loss = make_loss(8, difference_edges=knn(7), pooling_edges=knn(10), steepness_fit="squared", steepness_weight=0.7)
    n_points = loss.geometry.shape[0]
    generator = torch.Generator().manual_seed(8)
    pred = torch.randn(1, 1, 3, n_points, 2, dtype=torch.float64, generator=generator).requires_grad_()
    target = torch.randn(1, 1, n_points, 2, dtype=torch.float64, generator=generator)
    assert torch.autograd.gradcheck(
        lambda x: loss._compute_local_score_tensor(x, target, None, None, None, None),
        (pred,),
    )


def test_rejects_an_unknown_steepness_fit() -> None:
    with pytest.raises(ValueError, match="steepness_fit"):
        make_loss(steepness_fit="cubed")


def folded(nlat: int = 64, neighbours: int = 25, **fold_weights: float) -> GraphOrientationScoreLoss:
    """Loss with the n-fold parts, on a grid fine enough for the patterns below."""
    weights = {int(order.removeprefix("order_")): weight for order, weight in fold_weights.items()}
    return make_loss(nlat, difference_edges=knn(neighbours), pooling_edges=knn(129), fold_weights=weights)


def pattern(kind: str, turn_degrees: float = 0.0, nlat: int = 64) -> np.ndarray:
    """Crests, square blocks or hexagons with wavenumber 12 in longitude and latitude, turned by ``turn_degrees``."""
    lat, lon = grid(nlat)
    turns = {"crests": [0.0], "blocks": [0.0, 90.0], "hexagons": [0.0, 60.0, 120.0]}[kind]
    waves = [np.cos(12 * (np.cos(a) * lon + np.sin(a) * lat)) for a in np.deg2rad(np.array(turns) + turn_degrees)]
    if kind == "blocks":
        return np.sign(waves[0] * waves[1])
    return sum(waves)


def part_lengths(loss: GraphOrientationScoreLoss, field: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Mean length over ``where`` of the direction part and of each n-fold part."""
    vector = directions(loss, field).numpy()[where]
    pairs = [(0, 1)] + [(3 + 2 * k, 4 + 2 * k) for k in range(len(loss.fold_orders))]
    return np.array([np.hypot(vector[:, i], vector[:, j]).mean() for i, j in pairs])


def test_without_fold_weights_the_vector_has_the_three_components() -> None:
    lat, lon = grid()
    field = np.sin(6 * lon) * np.cos(lat)
    plain = directions(make_loss(), field)
    torch.testing.assert_close(directions(make_loss(fold_weights={4: 0.0, 6: 0.0}), field), plain, rtol=0, atol=0)
    assert plain.shape[-1] == 3


def test_a_straight_edge_has_parts_of_every_order_as_long_as_its_direction() -> None:
    lat, _ = grid(64)
    equator = np.abs(lat) < np.deg2rad(20)
    direction, four, six = part_lengths(folded(order_4=1.0, order_6=1.0), pattern("crests"), equator)
    assert 0.7 < four / direction < 1.3
    assert 0.7 < six / direction < 1.3


@pytest.mark.parametrize(("kind", "order", "turn"), [("blocks", 4, 45.0), ("hexagons", 6, 30.0)])
def test_the_matching_order_turns_with_the_pattern(kind: str, order: int, turn: float) -> None:
    """Turning blocks by 45 degrees or hexagons by 30 turns their n-fold part half a turn, to the opposite side."""
    lat, _ = grid(64)
    equator = torch.from_numpy(np.abs(lat) < np.deg2rad(20))
    loss = folded(**{f"order_{order}": 1.0})
    first = directions(loss, pattern(kind))[equator][:, 3:5]
    turned = directions(loss, pattern(kind, turn))[equator][:, 3:5]
    cosine = (first * turned).sum(-1) / (first.norm(dim=-1) * turned.norm(dim=-1))
    assert cosine.mean() < -0.9


@pytest.mark.parametrize(("kind", "order", "turn"), [("blocks", 4, 45.0), ("hexagons", 6, 30.0)])
def test_the_matching_order_scores_patterns_the_direction_cannot_tell_apart(kind: str, order: int, turn: float) -> None:
    """Blocks and hexagons have no direction, so only their n-fold part tells them from a turned copy."""
    lat, _ = grid(64)
    equator = torch.from_numpy(np.abs(lat) < np.deg2rad(20))
    ensemble = torch.from_numpy(pattern(kind))[None, None, None, :, None].expand(-1, -1, 3, -1, -1)
    truth = torch.from_numpy(pattern(kind, turn))[None, None, :, None]

    def score(**fold_weights: float) -> torch.Tensor:
        loss = folded(**fold_weights)
        return loss._compute_local_score_tensor(ensemble, truth, None, None, None, None)[0, 0, equator, 0].mean()

    assert score(**{f"order_{order}": 3.0}) > 2 * score()


def test_each_part_is_turned_into_the_averaging_points_directions() -> None:
    """Square blocks drawn in three dimensions around a point on the equator and around one at 87 degrees north.

    Near the pole the east directions of the points averaged over differ a lot, so their 4-fold parts, each in its
    own point's directions, would partly cancel in a plain average; turned into the averaging point's directions
    they add up. On the equator the directions hardly differ, so turning changes little.
    """
    lat, lon = grid(64)
    points = unit_vectors(lat, lon)
    loss = folded(order_4=1.0)
    tables = loss.tables(torch.float64)
    average = tables["average"]
    unturned = dict(tables)
    zeros = torch.sparse_csr_tensor(average.crow_indices(), average.col_indices(), torch.zeros_like(average.values()))
    unturned["fold_turned"] = [(average, zeros)]

    def four_fold_length(field: np.ndarray, tables: dict, close: np.ndarray) -> float:
        vector = loss.direction(torch.from_numpy(field)[:, None], tables)[..., 0].numpy()[close]
        return float(np.hypot(vector[:, 3], vector[:, 4]).mean())

    ratios = []
    for centre_lat in (0.0, 87.0):
        centre = unit_vectors(np.deg2rad(np.array([centre_lat])), np.array([0.3]))[0]
        across = np.cross([0.0, 0.0, 1.0], centre)
        across /= np.linalg.norm(across)
        along = np.cross(centre, across)
        field = np.sign(np.sin(15 * points @ across) * np.sin(15 * points @ along))
        close = points @ centre > np.cos(np.deg2rad(3.0))
        ratios.append(four_fold_length(field, tables, close) / four_fold_length(field, unturned, close))
    assert ratios[0] == pytest.approx(1.0, abs=0.05)
    assert ratios[1] > 2.0


def test_fold_parts_pass_gradcheck() -> None:
    nlat = 16
    n_points = sum(octahedral_lons_per_lat(nlat))
    loss = make_loss(nlat, difference_edges=knn(13), pooling_edges=knn(24), fold_weights={4: 1.0, 6: 0.5})
    generator = torch.Generator().manual_seed(8)
    pred = torch.randn(1, 1, 2, n_points, 1, dtype=torch.float64, generator=generator, requires_grad=True)
    target = torch.randn(1, 1, n_points, 1, dtype=torch.float64, generator=generator)
    assert torch.autograd.gradcheck(
        lambda x: loss._compute_local_score_tensor(x, target, None, None, None, None),
        (pred,),
        fast_mode=True,
    )


def test_fold_parts_have_finite_gradients_for_flat_fields() -> None:
    n_points = sum(LONS_PER_LAT)
    pred = torch.zeros(1, 1, 3, n_points, 1, requires_grad=True)
    make_loss(fold_weights={4: 1.0, 6: 1.0})(_view(pred), _view(torch.zeros(1, 1, 1, n_points, 1))).backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("fold_weights", [{2: 1.0}, {5: 1.0}, {4: -1.0}])
def test_rejects_orders_that_are_not_even_and_at_least_4(fold_weights: dict) -> None:
    with pytest.raises(ValueError, match="even orders"):
        make_loss(fold_weights=fold_weights)


def test_triton_takes_at_most_two_orders() -> None:
    with pytest.raises(ValueError, match="at most two orders"):
        make_loss(fold_weights={4: 1.0, 6: 1.0, 8: 1.0}, backend="triton")


def test_neighbours_come_from_the_edge_builders() -> None:
    """Nearest-neighbour builders give the nearest points, the cut-off builder the points within its distance."""
    lat, lon = grid()
    points = unit_vectors(lat, lon)
    n_points = len(lat)

    def sorted_distances(index: np.ndarray) -> np.ndarray:
        return np.sort(np.linalg.norm(points[index] - points[:, None], axis=-1), axis=1)

    # Points at equal distance may be picked either way, so the distances are compared rather than the points.
    loss = make_loss()
    nearest, _ = cKDTree(points).query(points, k=32)
    np.testing.assert_allclose(sorted_distances(loss.pooling_index.numpy()), nearest, atol=1e-12)
    # The point itself is left out of its differences.
    nearest, _ = cKDTree(points).query(points, k=9)
    np.testing.assert_allclose(sorted_distances(loss.difference_index.numpy()), nearest[:, 1:], atol=1e-12)

    loss = make_loss(**CUTOFF)
    for index, distance_km, keeps_self in (
        (loss.difference_index.numpy(), 920.0, False),
        (loss.pooling_index.numpy(), 1600.0, True),
    ):
        valid = index >= 0
        counts = valid.sum(1)
        assert counts.min() < counts.max()
        sources = np.where(valid, index, np.arange(n_points)[:, None])
        chord = np.linalg.norm(points[sources] - points[:, None], axis=-1)
        within = chord * EARTH_RADIUS_KM <= distance_km * (1 + 1e-6)
        assert np.all(within[valid])
        expected = cKDTree(points).query_ball_point(points, distance_km / EARTH_RADIUS_KM, return_length=True)
        assert np.array_equal(counts, expected - (0 if keeps_self else 1))


def scores_and_gradient(
    backend: str,
    dtype: torch.dtype,
    members: int,
    chunk_variables: int | None = None,
    fair: bool = True,
    steepness_weight: float = 1.0,
    fold_weights: dict | None = None,
    steepness_fit: str = "absolute",
    **edges: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores and the slope of a weighted sum of them, for fixed random inputs on the GPU.

    ``backend`` "reference" gives the reference scores of this module and the slopes of PyTorch's autograd.
    """
    loss_backend = "torch" if backend == "reference" else backend
    loss = make_loss(
        64,
        backend=loss_backend,
        chunk_variables=chunk_variables,
        fair=fair,
        steepness_weight=steepness_weight,
        fold_weights=fold_weights,
        steepness_fit=steepness_fit,
        **edges,
    ).cuda()
    generator = torch.Generator().manual_seed(5)
    n_points = loss.geometry.shape[0]
    pred = torch.randn(2, 2, members, n_points, 3, dtype=torch.float64, generator=generator)
    target = torch.randn(2, 2, n_points, 3, dtype=torch.float64, generator=generator)
    weights = torch.randn(2, 2, n_points, 3, dtype=torch.float64, generator=generator)
    x = pred.to("cuda", dtype).requires_grad_()
    target = target.to("cuda", dtype)
    if backend == "reference":
        scores = reference_scores(loss, x, target[:, :, None])
    else:
        scores = loss._compute_local_score_tensor(x, target, None, None, None, None)
    (grad,) = torch.autograd.grad((scores * weights.to("cuda", dtype)).sum(), x)
    return scores.double(), grad.double()


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels need a GPU")


@needs_gpu
@pytest.mark.parametrize("edges", [{}, CUTOFF_O64], ids=["nearest", "cutoff"])
@pytest.mark.parametrize("members", [2, 3, 5])
@pytest.mark.parametrize("chunk_variables", [None, 1])
@pytest.mark.parametrize("fair", [True, False])
def test_triton_matches_autograd_in_float64(members: int, chunk_variables: int | None, fair: bool, edges: dict) -> None:
    """The kernels' scores, and their hand-written slopes, equal the reference and PyTorch's autograd slopes."""
    expected_scores, expected_grad = scores_and_gradient("reference", torch.float64, members, None, fair, **edges)
    scores, grad = scores_and_gradient("triton", torch.float64, members, chunk_variables, fair, **edges)
    torch.testing.assert_close(scores, expected_scores, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-10, atol=1e-12)


@needs_gpu
@pytest.mark.parametrize("steepness_weight", [0.0, 0.3])
def test_triton_matches_autograd_for_other_steepness_weights(steepness_weight: float) -> None:
    expected_scores, expected_grad = scores_and_gradient(
        "reference",
        torch.float64,
        3,
        steepness_weight=steepness_weight,
    )
    scores, grad = scores_and_gradient("triton", torch.float64, 3, 1, steepness_weight=steepness_weight)
    torch.testing.assert_close(scores, expected_scores, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-10, atol=1e-12)


@needs_gpu
@pytest.mark.parametrize("fold_weights", [{4: 1.0, 6: 0.5}, {6: 2.0}])
@pytest.mark.parametrize("members", [2, 3])
def test_triton_matches_autograd_with_fold_parts_in_float64(members: int, fold_weights: dict) -> None:
    """The n-fold parts, whose reference is the torch backend."""
    edges = {"difference_edges": knn(25)}
    expected, expected_grad = scores_and_gradient("torch", torch.float64, members, fold_weights=fold_weights, **edges)
    scores, grad = scores_and_gradient("triton", torch.float64, members, fold_weights=fold_weights, **edges)
    torch.testing.assert_close(scores, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-11)


@needs_gpu
def test_triton_with_fold_parts_in_float32_is_as_accurate_as_autograd_float32() -> None:
    edges = {"difference_edges": knn(25)}
    fold_weights = {4: 1.0, 6: 0.5}
    expected, expected_grad = scores_and_gradient("torch", torch.float64, 3, fold_weights=fold_weights, **edges)
    errors = {}
    for backend in ("torch", "triton"):
        scores, grad = scores_and_gradient(backend, torch.float32, 3, fold_weights=fold_weights, **edges)
        errors[backend] = ((scores - expected).abs().max(), (grad - expected_grad).norm() / expected_grad.norm())
    assert errors["triton"][0] <= 4 * errors["torch"][0] + 1e-6
    assert errors["triton"][1] <= 4 * errors["torch"][1] + 1e-6


@needs_gpu
def test_triton_with_fold_parts_passes_gradcheck() -> None:
    nlat = 16
    n_points = sum(octahedral_lons_per_lat(nlat))
    loss = make_loss(
        nlat,
        difference_edges=knn(13),
        pooling_edges=knn(24),
        fold_weights={4: 1.0, 6: 0.5},
        backend="triton",
    ).cuda()
    generator = torch.Generator().manual_seed(9)
    pred = torch.randn(1, 1, 2, n_points, 1, dtype=torch.float64, generator=generator).cuda().requires_grad_()
    target = torch.randn(1, 1, n_points, 1, dtype=torch.float64, generator=generator).cuda()
    # The backward kernels add in whatever order the GPU runs them, which changes the last bits between runs.
    assert torch.autograd.gradcheck(
        lambda x: loss._compute_local_score_tensor(x, target, None, None, None, None),
        (pred,),
        fast_mode=True,
        nondet_tol=1e-12,
    )


@needs_gpu
@pytest.mark.parametrize("edges", [{}, CUTOFF_O64], ids=["nearest", "cutoff"])
@pytest.mark.parametrize("members", [2, 3, 5])
@pytest.mark.parametrize("chunk_variables", [None, 1])
@pytest.mark.parametrize("fair", [True, False])
def test_triton_matches_autograd_with_the_squared_fit_in_float64(
    members: int,
    chunk_variables: int | None,
    fair: bool,
    edges: dict,
) -> None:
    """The squared fit, whose reference is the torch backend."""
    kwargs = {"fair": fair, "steepness_fit": "squared", **edges}
    expected, expected_grad = scores_and_gradient("torch", torch.float64, members, **kwargs)
    scores, grad = scores_and_gradient("triton", torch.float64, members, chunk_variables, **kwargs)
    torch.testing.assert_close(scores, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-11)


@needs_gpu
@pytest.mark.parametrize("steepness_weight", [0.0, 0.3])
def test_triton_matches_autograd_with_the_squared_fit_for_other_steepness_weights(steepness_weight: float) -> None:
    kwargs = {"steepness_weight": steepness_weight, "steepness_fit": "squared"}
    expected, expected_grad = scores_and_gradient("torch", torch.float64, 3, **kwargs)
    scores, grad = scores_and_gradient("triton", torch.float64, 3, 1, **kwargs)
    torch.testing.assert_close(scores, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-11)


@needs_gpu
def test_triton_matches_autograd_with_the_squared_fit_and_fold_parts() -> None:
    kwargs = {"steepness_fit": "squared", "fold_weights": {4: 1.0, 6: 0.5}, "difference_edges": knn(25)}
    expected, expected_grad = scores_and_gradient("torch", torch.float64, 3, **kwargs)
    scores, grad = scores_and_gradient("triton", torch.float64, 3, **kwargs)
    torch.testing.assert_close(scores, expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-11)


@needs_gpu
@pytest.mark.parametrize("members", [2, 4])
def test_triton_with_the_squared_fit_in_float32_is_as_accurate_as_autograd_float32(members: int) -> None:
    """Away from the rings next to the poles, whose few points make the squared fit badly conditioned in float32.

    There, the float32 slopes of both backends are off by up to about 1e-4, sometimes more for one backend and
    sometimes for the other; they are only checked to be finite.
    """
    expected, expected_grad = scores_and_gradient("torch", torch.float64, members, steepness_fit="squared")
    ring = LONS_PER_LAT_O64[0]
    away = torch.zeros(expected_grad.shape[-2], dtype=torch.bool, device=expected_grad.device)
    away[ring:-ring] = True
    errors = {}
    for backend in ("torch", "triton"):
        scores, grad = scores_and_gradient(backend, torch.float32, members, steepness_fit="squared")
        assert torch.isfinite(grad).all()
        errors[backend] = (
            (scores - expected).norm() / expected.norm(),
            (grad - expected_grad)[..., away, :].norm() / expected_grad[..., away, :].norm(),
        )
    # As with the n-fold parts, the kernels take more steps than the plain operations, each rounded in float32.
    assert errors["triton"][0] <= 4 * errors["torch"][0] + 1e-7
    assert errors["triton"][1] <= 4 * errors["torch"][1] + 1e-7


@needs_gpu
def test_triton_with_the_squared_fit_passes_gradcheck() -> None:
    loss = GraphOrientationScoreLoss(
        graph_data=graph_data(8),
        difference_edges=knn(7),
        pooling_edges=knn(10),
        chunk_variables=1,
        steepness_fit="squared",
        steepness_weight=0.7,
        backend="triton",
    ).cuda()
    n_points = loss.geometry.shape[0]
    generator = torch.Generator().manual_seed(4)
    pred = torch.randn(1, 1, 3, n_points, 2, dtype=torch.float64, generator=generator).cuda().requires_grad_()
    target = torch.randn(1, 1, n_points, 2, dtype=torch.float64, generator=generator).cuda()
    # The backward kernels add in whatever order the GPU runs them, which changes the last bits between runs.
    assert torch.autograd.gradcheck(
        lambda x: loss._compute_local_score_tensor(x, target, None, None, None, None),
        (pred,),
        nondet_tol=1e-12,
    )


@needs_gpu
def test_triton_with_the_squared_fit_has_finite_gradients_for_constant_fields() -> None:
    loss = make_loss(64, steepness_fit="squared", backend="triton").cuda()
    n_points = loss.geometry.shape[0]
    pred = torch.zeros(1, 1, 3, n_points, 2, device="cuda", requires_grad=True)
    loss(_view(pred), _view(torch.zeros(1, 1, 1, n_points, 2, device="cuda"))).backward()
    assert torch.isfinite(pred.grad).all()


@needs_gpu
@pytest.mark.parametrize("members", [2, 4])
def test_triton_float32_is_as_accurate_as_autograd_float32(members: int) -> None:
    reference_scores_64, reference_grad_64 = scores_and_gradient("reference", torch.float64, members)
    reference_scores_32, reference_grad_32 = scores_and_gradient("reference", torch.float32, members)
    scores, grad = scores_and_gradient("triton", torch.float32, members)

    def error(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / b.norm())

    assert error(scores, reference_scores_64) <= 2 * error(reference_scores_32, reference_scores_64) + 1e-7
    assert error(grad, reference_grad_64) <= 2 * error(reference_grad_32, reference_grad_64) + 1e-7


@needs_gpu
def test_triton_passes_gradcheck() -> None:
    loss = GraphOrientationScoreLoss(
        graph_data=graph_data(8),
        difference_edges=knn(5),
        pooling_edges=knn(8),
        chunk_variables=1,
        backend="triton",
    ).cuda()
    n_points = loss.geometry.shape[0]
    generator = torch.Generator().manual_seed(4)
    pred = torch.randn(1, 1, 3, n_points, 2, dtype=torch.float64, generator=generator).cuda().requires_grad_()
    target = torch.randn(1, 1, n_points, 2, dtype=torch.float64, generator=generator).cuda()
    # The backward kernels add in whatever order the GPU runs them, which changes the last bits between runs.
    assert torch.autograd.gradcheck(
        lambda x: loss._compute_local_score_tensor(x, target, None, None, None, None),
        (pred,),
        nondet_tol=1e-12,
    )


@pytest.mark.parametrize("backend", ["torch", pytest.param("triton", marks=needs_gpu)])
def test_a_rank_without_variables_gets_empty_scores_that_depend_on_the_prediction(backend: str) -> None:
    """With more ranks than variables, some ranks score no variable, but must still take part in the backward pass."""
    device = "cuda" if backend == "triton" else "cpu"
    loss = make_loss(backend=backend, chunk_variables=1).to(device)
    n_points = loss.geometry.shape[0]
    pred = torch.randn(1, 2, 3, n_points, 0, device=device, requires_grad=True)
    scores = loss._compute_local_score_tensor(
        pred,
        torch.randn(1, 2, n_points, 0, device=device),
        None,
        None,
        None,
        None,
    )
    assert scores.shape == (1, 2, n_points, 0)
    assert scores.requires_grad


def test_rejects_edges_that_leave_too_few_difference_neighbours() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        make_loss(difference_edges=knn(3))
    with pytest.raises(ValueError, match="at least 3"):
        make_loss(difference_edges=cutoff(100.0, 64))


def test_rejects_an_unknown_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        make_loss(backend="cuda")


def test_a_perfect_ensemble_scores_zero() -> None:
    lat, lon = grid()
    field = torch.from_numpy(np.sin(6 * lon) * np.cos(lat))[None, None, None, :, None]
    loss = make_loss()
    torch.testing.assert_close(
        loss(_view(field.expand(-1, -1, 3, -1, -1)), _view(field)),
        torch.zeros((), dtype=torch.float64),
    )


def test_gradients_are_finite_for_flat_fields() -> None:
    """Equal neighbours have no direction; the slope of the score must still be finite."""
    n_points = sum(LONS_PER_LAT)
    pred = torch.zeros(1, 1, 3, n_points, 1, requires_grad=True)
    make_loss()(_view(pred), _view(torch.zeros(1, 1, 1, n_points, 1))).backward()
    assert torch.isfinite(pred.grad).all()


def test_rejects_missing_values() -> None:
    with pytest.raises(ValueError, match="missing values"):
        make_loss(ignore_nans=True)


def test_builds_inside_the_multiscale_wrapper() -> None:
    config = {
        "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
        "weights": [0.0, 1.0],
        "multiscale_config": {"smoothers": {"smooth": {"num_nearest_neighbours": 16, "sigma": 0.05}}},
        "per_scale_loss": {
            "_target_": "anemoi.training.losses.GraphOrientationScoreLoss",
            "difference_edges": knn(9),
            "pooling_edges": cutoff(1600.0, 64),
            "scalers": [],
        },
    }
    MultiScaleLossSchema(**config)
    loss = get_loss_function(DictConfig(config), scalers={}, graph_data=graph_data(), data_node_name="data")
    assert isinstance(loss, MultiscaleLossWrapper)
    assert isinstance(loss.loss, GraphOrientationScoreLoss)
    generator = torch.Generator().manual_seed(1)
    n_points = sum(LONS_PER_LAT)
    pred = torch.randn(1, 1, 2, n_points, 1, generator=generator, requires_grad=True)
    value = loss(_view(pred), _view(torch.randn(1, 1, 1, n_points, 1, generator=generator)))
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(pred.grad).all()


def test_builds_next_to_the_crps_in_a_combined_loss() -> None:
    """The training loss of a dataset named ``target``, checked by the schema and built on that dataset's nodes."""
    config = {
        "_target_": "anemoi.training.losses.combined.CombinedLoss",
        "loss_weights": [1.0, 0.1],
        "losses": [
            {"_target_": "anemoi.training.losses.CRPS", "alpha": 0.95, "scalers": []},
            {
                "_target_": "anemoi.training.losses.GraphOrientationScoreLoss",
                "difference_edges": knn(9),
                "pooling_edges": cutoff(1600.0, 64),
                "fold_weights": {4: 1.0, 6: 1.0},
                "scalers": [],
            },
        ],
    }
    TypeAdapter(DatasetDict[LossSchemas]).validate_python({"datasets": {"target": config}})
    graph = HeteroData()
    graph["target"].x = graph_data()["data"].x
    graph["target"].num_nodes = graph["target"].x.shape[0]
    loss = get_loss_function(DictConfig(config), scalers={}, graph_data=graph, data_node_name="target")
    assert isinstance(loss, CombinedLoss)
    assert isinstance(loss.losses[1], GraphOrientationScoreLoss)
    generator = torch.Generator().manual_seed(2)
    n_points = sum(LONS_PER_LAT)
    pred = torch.randn(1, 1, 2, n_points, 1, generator=generator, requires_grad=True)
    value = loss(_view(pred), _view(torch.randn(1, 1, 1, n_points, 1, generator=generator)))
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(pred.grad).all()


def test_schema_takes_fold_weights() -> None:
    schema = GraphOrientationScoreLossSchema(
        _target_="anemoi.training.losses.GraphOrientationScoreLoss",
        fold_weights={4: 1.0, 6: 0.5},
    )
    assert schema.fold_weights == {4: 1.0, 6: 0.5}


def test_schema_takes_the_steepness_fit() -> None:
    schema = GraphOrientationScoreLossSchema(
        _target_="anemoi.training.losses.GraphOrientationScoreLoss",
        steepness_fit="squared",
    )
    assert schema.steepness_fit == "squared"
    with pytest.raises(ValidationError):
        GraphOrientationScoreLossSchema(
            _target_="anemoi.training.losses.GraphOrientationScoreLoss",
            steepness_fit="cubed",
        )


def test_schema_checks_the_edge_builders() -> None:
    with pytest.raises(ValidationError):
        GraphOrientationScoreLossSchema(
            _target_="anemoi.training.losses.GraphOrientationScoreLoss",
            pooling_edges={"_target_": "anemoi.graphs.edges.CutOffEdges", "max_num_neighbours": 64},
        )


def test_rejects_points_that_pool_over_themselves_alone() -> None:
    with pytest.raises(ValueError, match="no pooling neighbour besides themselves"):
        make_loss(pooling_edges=knn(1))


def test_rejects_difference_neighbours_in_too_few_directions() -> None:
    """On a regular latitude-longitude grid, the four nearest points at the equator lie along two lines."""
    lat, lon = np.meshgrid(np.radians(np.arange(-60.0, 61.0, 10.0)), np.radians(np.arange(0.0, 360.0, 10.0)))
    graph = HeteroData()
    graph["data"].x = torch.from_numpy(np.stack([lat.ravel(), lon.ravel()], axis=-1)).float()
    graph["data"].num_nodes = lat.size
    with pytest.raises(ValueError, match="too few directions to determine J"):
        GraphOrientationScoreLoss(graph_data=graph, difference_edges=knn(5), pooling_edges=knn(32))


def test_pooling_matrices_hold_only_real_neighbours() -> None:
    """With cut-off edges the neighbour counts differ; PyTorch's checks of sparse matrices must still pass."""
    loss = make_loss(fold_weights={4: 1.0, 6: 1.0}, **CUTOFF)
    with torch.sparse.check_sparse_tensor_invariants():
        tables = loss.tables(torch.float64)
        matrices = [tables["average"], *(matrix for pair in tables["fold_turned"] for matrix in pair)]
        for matrix in matrices:
            torch.sparse_csr_tensor(matrix.crow_indices(), matrix.col_indices(), matrix.values(), matrix.shape)
    assert tables["average"].values().numel() == int((loss.pooling_index >= 0).sum())


@pytest.mark.parametrize("a", [0.0, 1e-4])
def test_square_root_keeps_the_direction_slope_of_nearly_isotropic_tensors_in_float32(a: float) -> None:
    """The two eigenvalues agree to float32 precision there, so their difference must not come from subtracting them."""
    slopes = {}
    for dtype in (torch.float32, torch.float64):
        vector = torch.tensor([[a], [0.0], [1.0]], dtype=dtype, requires_grad=True)  # (a, b, trace) of one field
        GraphOrientationScoreLoss.square_root(vector, 1.0)[0, 0].backward()
        slopes[dtype] = vector.grad[0, 0].item()
    assert slopes[torch.float64] == pytest.approx(2**-0.5, rel=1e-3)
    assert slopes[torch.float32] == pytest.approx(slopes[torch.float64], rel=1e-5)


def test_edge_builders_can_use_node_masks() -> None:
    """A mask attribute of the data nodes reaches the edge builders."""
    graph = graph_data()
    graph["data"].land = graph["data"].x[:, 0] > -0.3
    pooling_edges = {**knn(32), "source_mask_attr_name": "land"}
    GraphOrientationScoreLossSchema(
        _target_="anemoi.training.losses.GraphOrientationScoreLoss",
        pooling_edges=pooling_edges,
    )
    loss = GraphOrientationScoreLoss(graph_data=graph, difference_edges=knn(9), pooling_edges=pooling_edges)
    pooled = loss.pooling_index[loss.pooling_index >= 0].long()
    assert graph["data"].land[pooled].all()
    n_points = loss.geometry.shape[0]
    pred = torch.randn(1, 1, 3, n_points, 1, generator=torch.Generator().manual_seed(5), requires_grad=True)
    value = loss(_view(pred), _view(torch.zeros(1, 1, 1, n_points, 1)))
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(pred.grad).all()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_triton_runs_on_a_gpu_that_is_not_the_current_one() -> None:
    n_points = sum(LONS_PER_LAT)
    generator = torch.Generator().manual_seed(6)
    pred = torch.randn(1, 1, 3, n_points, 2, generator=generator)
    target = torch.randn(1, 1, 1, n_points, 2, generator=generator)
    results = []
    for device in ("cuda:0", "cuda:1"):
        with torch.cuda.device(0):
            loss = make_loss(steepness_fit="squared", fold_weights={4: 1.0}, backend="triton").to(device)
            x = pred.to(device).requires_grad_()
            value = loss(_view(x), _view(target.to(device)))
            value.backward()
        results.append((value.cpu(), x.grad.cpu()))
    torch.testing.assert_close(results[1][0], results[0][0])
    torch.testing.assert_close(results[1][1], results[0][1], rtol=1e-5, atol=1e-7)
