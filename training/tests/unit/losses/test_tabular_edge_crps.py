# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import gc
import math

import pytest
import torch
from omegaconf import DictConfig

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.training.losses import CRPS
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import TabularEdgeCRPSLoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses import tabular_edge_crps
from anemoi.training.losses.tabular_edge_crps import cached_tabular_neighbour_edges
from anemoi.training.losses.tabular_edge_crps import tabular_neighbour_edges
from anemoi.training.schemas.training import CombinedLossSchema

EARTH_RADIUS_KM = 6371.0
LAYOUT = TensorLayout(ensemble=0, grid=1, variables=2)


def _coords_deg(points: list[tuple[float, float]]) -> torch.Tensor:
    return torch.deg2rad(torch.tensor(points, dtype=torch.float64)).to(torch.float32)


def _tabular(
    samples: list[torch.Tensor],
    coordinates: list[torch.Tensor],
    boundaries: list[tuple[slice, ...]] | None = None,
) -> TabularSource:
    """One (ensemble, grid, variables) tensor per sample."""
    return TabularSource(
        name="obs",
        values=samples,
        variables=[f"v{i}" for i in range(samples[0].shape[-1])],
        statistics={},
        coordinates=coordinates,
        layout=LAYOUT,
        timedeltas=[torch.zeros(sample.shape[1]) for sample in samples],
        boundaries=boundaries or [(slice(0, sample.shape[1]),) for sample in samples],
    )


def _haversine_km(a: torch.Tensor, b: torch.Tensor) -> float:
    lat1, lon1 = a.double().tolist()
    lat2, lon2 = b.double().tolist()
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def _reference_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    coordinates: torch.Tensor,
    windows: tuple[slice, ...],
    *,
    alpha: float,
    num_neighbours: int,
    min_km: float,
    max_km: float,
) -> torch.Tensor:
    """Independent reference for one sample: (E, N, V) prediction, (1, N, V) target."""
    pred, target = pred.double(), target[0].double()
    members, num_reports, num_variables = pred.shape
    coefficient = (members - 1 + alpha) / (members**2 * (members - 1))
    per_variable = []
    for v in range(num_variables):
        node_scores = []
        for window in windows:
            ids = list(range(num_reports))[window]
            for i in ids:
                if not torch.isfinite(target[i, v]):
                    continue
                candidates = sorted(
                    (_haversine_km(coordinates[i], coordinates[j]), j)
                    for j in ids
                    if j != i and min_km < _haversine_km(coordinates[i], coordinates[j]) <= max_km
                )[:num_neighbours]
                edge_scores = []
                for _, j in candidates:
                    if not torch.isfinite(target[j, v]):
                        continue
                    member_diff = pred[:, j, v] - pred[:, i, v]
                    observed = target[j, v] - target[i, v]
                    pair_sum = sum(
                        abs(member_diff[a] - member_diff[b]) for a in range(members) for b in range(a + 1, members)
                    )
                    edge_scores.append((member_diff - observed).abs().mean() - coefficient * pair_sum)
                if edge_scores:
                    node_scores.append(torch.stack(edge_scores).mean())
        per_variable.append(torch.stack(node_scores).mean() if node_scores else torch.tensor(0.0, dtype=torch.float64))
    return torch.stack(per_variable).mean()


# Reports on the equator (degrees): A and B co-located, C ~11 km, D ~111 km and E ~334 km east of A;
# F ~5.6 km east of A but in the second time window.
POINTS = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.1), (0.0, 1.0), (0.0, 3.0), (0.0, 0.05)]
WINDOWS = (slice(0, 5), slice(5, 6))


def test_neighbour_edges_exclude_self_colocated_far_and_other_windows() -> None:
    src, dst = tabular_neighbour_edges(
        _coords_deg(POINTS),
        num_neighbours=8,
        min_distance_km=2.0,
        max_distance_km=150.0,
        windows=WINDOWS,
    )
    neighbours_of = {i: sorted(src[dst == i].tolist()) for i in range(len(POINTS))}
    assert neighbours_of[0] == [2, 3]  # not itself, not B (co-located), not E (too far), not F (other window)
    assert neighbours_of[1] == [2, 3]
    assert neighbours_of[2] == [0, 1, 3]
    assert neighbours_of[4] == []  # E is > 150 km from everything
    assert neighbours_of[5] == []  # F is alone in its window
    assert src.dtype == dst.dtype == torch.long


def test_neighbour_edges_keep_the_nearest() -> None:
    src, dst = tabular_neighbour_edges(
        _coords_deg(POINTS),
        num_neighbours=1,
        min_distance_km=2.0,
        max_distance_km=150.0,
        windows=WINDOWS,
    )
    assert src[dst == 0].tolist() == [2]
    assert src[dst == 3].tolist() == [2]


def test_neighbour_edges_small_distances_are_exact() -> None:
    """A float32 brute-force search on the unit sphere cannot resolve ~2 km; the float64 one does."""
    points = [(45.0, 7.0), (45.0, 7.0 + 1.9 / (111.32 * math.cos(math.radians(45.0)))), (45.0, 7.03)]
    src, dst = tabular_neighbour_edges(_coords_deg(points), num_neighbours=4, min_distance_km=2.0, max_distance_km=50.0)
    assert sorted(src[dst == 0].tolist()) == [2]  # 1.9 km is co-located, ~2.4 km is not


def test_neighbour_edges_cached_for_the_lifetime_of_the_coordinates() -> None:
    options = {"device": torch.device("cpu"), "num_neighbours": 8, "min_distance_km": 2.0, "max_distance_km": 150.0}
    coordinates = _coords_deg(POINTS)
    first = cached_tabular_neighbour_edges(coordinates, **options)
    assert cached_tabular_neighbour_edges(coordinates, **options) is first  # same tensor: reused

    other = _coords_deg(POINTS)
    assert cached_tabular_neighbour_edges(other, **options) is not first  # other tensor: own entry

    coordinates[2, 1] = coordinates[3, 1]  # in place: C moves onto D
    moved = cached_tabular_neighbour_edges(coordinates, **options)
    assert moved is not first
    assert 2 not in moved[0][moved[1] == 3].tolist()  # C and D are now co-located

    entries = len(tabular_edge_crps._NEIGHBOUR_EDGES)
    del coordinates, other, first, moved
    gc.collect()
    assert len(tabular_edge_crps._NEIGHBOUR_EDGES) <= entries - 3  # entries die with their tensors


def test_loss_works_on_inference_tensors() -> None:
    """``anemoi-training evaluate`` validates under torch.inference_mode: no version counter there."""
    with torch.inference_mode():
        coordinates = _coords_deg(POINTS)
        pred = _tabular([torch.randn(3, len(POINTS), 2)], [coordinates])
        target = _tabular([torch.randn(1, len(POINTS), 2)], [coordinates])
        first = TabularEdgeCRPSLoss()(pred, target)
        second = TabularEdgeCRPSLoss()(pred, target)  # cached graph
    torch.testing.assert_close(first, second)
    assert torch.isfinite(first)


@pytest.mark.parametrize("alpha", [0.0, 0.95, 1.0])
def test_matches_reference(alpha: float) -> None:
    torch.manual_seed(0)
    coordinates = _coords_deg(POINTS)
    pred = torch.randn(3, len(POINTS), 2)
    target = torch.randn(1, len(POINTS), 2)
    target[0, 3, 0] = float("nan")  # D has no observation of v0
    target[0, 2, 1] = float("nan")  # C has no observation of v1
    loss = TabularEdgeCRPSLoss(alpha=alpha, num_neighbours=8, min_distance_km=2.0, max_distance_km=150.0)
    actual = loss(_tabular([pred], [coordinates], [WINDOWS]), _tabular([target], [coordinates], [WINDOWS]))
    expected = _reference_loss(
        pred,
        target,
        coordinates,
        WINDOWS,
        alpha=alpha,
        num_neighbours=8,
        min_km=2.0,
        max_km=150.0,
    )
    torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-6)


def test_blind_to_a_common_offset_unlike_crps() -> None:
    torch.manual_seed(1)
    coordinates = _coords_deg(POINTS)
    pred = torch.randn(4, len(POINTS), 3)
    target = _tabular([torch.randn(1, len(POINTS), 3)], [coordinates])
    shifted = pred + torch.tensor([2.0, -1.0, 0.5])
    edge = TabularEdgeCRPSLoss()
    torch.testing.assert_close(
        edge(_tabular([shifted], [coordinates]), target),
        edge(_tabular([pred], [coordinates]), target),
    )
    crps = CRPS(ignore_nans=True)
    assert not torch.allclose(
        crps(_tabular([shifted], [coordinates]), target),
        crps(_tabular([pred], [coordinates]), target),
    )


def test_perfect_ensemble_scores_zero() -> None:
    coordinates = _coords_deg(POINTS)
    truth = torch.randn(1, len(POINTS), 2)
    loss = TabularEdgeCRPSLoss(alpha=1.0)
    result = loss(_tabular([truth.expand(4, -1, -1).clone()], [coordinates]), _tabular([truth], [coordinates]))
    torch.testing.assert_close(result, torch.tensor(0.0))


def test_gradients_finite_with_missing_observations() -> None:
    coordinates = _coords_deg(POINTS)
    pred_values = torch.randn(3, len(POINTS), 2, requires_grad=True)
    target_values = torch.randn(1, len(POINTS), 2)
    target_values[0, :, 1] = float("nan")  # v1 never observed: no edge, zero contribution
    result = TabularEdgeCRPSLoss()(_tabular([pred_values], [coordinates]), _tabular([target_values], [coordinates]))
    assert torch.isfinite(result)
    result.backward()
    assert torch.isfinite(pred_values.grad).all()
    assert torch.count_nonzero(pred_values.grad[..., 1]) == 0
    assert pred_values.grad[..., 0].abs().sum() > 0


def test_several_samples_average() -> None:
    torch.manual_seed(2)
    coordinates = _coords_deg(POINTS)
    preds = [torch.randn(3, len(POINTS), 1) for _ in range(2)]
    targets = [torch.randn(1, len(POINTS), 1) for _ in range(2)]
    loss = TabularEdgeCRPSLoss()
    both = loss(_tabular(preds, [coordinates] * 2), _tabular(targets, [coordinates] * 2))
    each = [
        loss(_tabular([p], [coordinates]), _tabular([t], [coordinates])) for p, t in zip(preds, targets, strict=True)
    ]
    torch.testing.assert_close(both, torch.stack(each).mean())


def test_rejects_gridded_sources() -> None:
    values = torch.randn(1, 1, 3, 4, 2)
    gridded = GriddedSource(
        name="data",
        values=values,
        variables=["a", "b"],
        statistics={},
        coordinates=torch.zeros(4, 2),
        layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
    )
    with pytest.raises(TypeError, match="tabular datasets only"):
        TabularEdgeCRPSLoss()(gridded, gridded)


def test_requires_ignore_nans_and_an_ensemble() -> None:
    with pytest.raises(ValueError, match="ignore_nans=True"):
        TabularEdgeCRPSLoss(ignore_nans=False)
    coordinates = _coords_deg(POINTS)
    single = _tabular([torch.randn(1, len(POINTS), 1)], [coordinates])
    with pytest.raises(ValueError, match="at least 2 ensemble members"):
        TabularEdgeCRPSLoss()(single, single)


def test_schema_and_combined_loss() -> None:
    config = {
        "_target_": "anemoi.training.losses.combined.CombinedLoss",
        "losses": [
            {"_target_": "anemoi.training.losses.CRPS", "scalers": [], "ignore_nans": True},
            {
                "_target_": "anemoi.training.losses.TabularEdgeCRPSLoss",
                "scalers": [],
                "num_neighbours": 8,
                "min_distance_km": 2.0,
                "max_distance_km": 150.0,
            },
        ],
        "loss_weights": [1.0, 0.5],
    }
    schema = CombinedLossSchema(**config)
    assert schema.losses[1].num_neighbours == 8
    assert schema.losses[1].ignore_nans is True

    loss = get_loss_function(DictConfig(config), scalers={})
    assert isinstance(loss, CombinedLoss)
    assert isinstance(loss.losses[1], TabularEdgeCRPSLoss)
    coordinates = _coords_deg(POINTS)
    pred = _tabular([torch.randn(3, len(POINTS), 2)], [coordinates])
    target = _tabular([torch.randn(1, len(POINTS), 2)], [coordinates])
    expected = loss.losses[0](pred, target) + 0.5 * loss.losses[1](pred, target)
    torch.testing.assert_close(loss(pred, target), expected)
