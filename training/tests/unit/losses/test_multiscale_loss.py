# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch
from omegaconf import DictConfig
from pytest_mock import MockerFixture
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.graph_provider import ProjectionGraphProvider
from anemoi.training.losses import CRPS
from anemoi.training.losses import MSELoss
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.loss import get_loss_function
from anemoi.training.losses.multiscale import MultiscaleLossWrapper
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace


class TrackingLoss(BaseLoss):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, object]] = []

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: object | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del pred, target, squash
        self.calls.append(
            {
                "scaler_indices": scaler_indices,
                "without_scalers": without_scalers,
                "grid_shard_slice": grid_shard_slice,
                "group": group,
                "kwargs": kwargs,
            },
        )
        return torch.tensor(1.0)


class FixedLoss(BaseLoss):
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        squash: bool = True,
        **kwargs: object,
    ) -> torch.Tensor:
        del target, kwargs
        return pred.new_tensor(2.0) if squash else pred.new_tensor([2.0, 3.0])


class FakeGroup:
    def __init__(self, size: int) -> None:
        self._size = size

    def size(self) -> int:
        return self._size


@pytest.fixture
def loss_inputs_multiscale() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixture for loss inputs."""
    tensor_shape = [1, 1, 2, 4, 2]  # (batch, output_steps, ens, latlon, vars)

    pred = torch.zeros(tensor_shape)
    pred[0, 0, :, 0] = torch.tensor([1.0, 0.0])
    target = torch.zeros([tensor_shape[0], tensor_shape[1], 1, tensor_shape[3], tensor_shape[4]])

    # Only one of the two variables differs by 1 at one grid point.
    # The mean CRPS is 0.5.

    loss_result = torch.tensor(0.5)
    return pred, target, loss_result


def test_multi_scale_instantiation(
    loss_inputs_multiscale: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Test multiscale loss instantiation with single scale."""
    per_scale_loss = CRPS()
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=[1.0],
    )

    pred, target, loss_result = loss_inputs_multiscale
    loss = multiscale_loss(pred, target)

    assert isinstance(loss, torch.Tensor)
    assert torch.allclose(loss, loss_result), "Loss should be equal to the expected result"


def test_multiscale_weights_length_mismatch_raises() -> None:
    per_scale_loss = MSELoss()
    with pytest.raises(AssertionError):
        MultiscaleLossWrapper(
            per_scale_loss=per_scale_loss,
            weights=[1.0],  # 1 weight but multiscale_config gives 2 scales
            multiscale_config={"loss_matrices": [None, None]},
        )


def test_multiscale_sums_weighted_scale_losses() -> None:
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=FixedLoss(),
        weights=[0.5, 2.0],
        multiscale_config={"loss_matrices": [None, None]},
    )
    pred = torch.zeros((1, 1, 1, 2, 2))
    target = torch.zeros_like(pred)

    scalar_loss = multiscale_loss(pred, target)
    per_variable_loss = multiscale_loss(pred, target, squash=False)

    torch.testing.assert_close(scalar_loss, torch.tensor(5.0))
    torch.testing.assert_close(per_variable_loss, torch.tensor([5.0, 7.5]))


@pytest.mark.parametrize("per_scale_loss", [CRPS(), MSELoss()])
@pytest.mark.parametrize("weights", [torch.tensor([0.3, 0.7]), torch.tensor([1.0, 2.0])])
def test_multi_scale(
    loss_inputs_multiscale: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    per_scale_loss: BaseLoss,
    weights: torch.Tensor,
    mocker: MockerFixture,
) -> None:
    """Test multiscale loss with different per-scale losses and weights."""
    graph = HeteroData()
    graph["src"].num_nodes = 4
    graph["dst"].num_nodes = 4
    graph[("src", "to", "dst")].edge_index = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 2, 2, 3, 3, 0]])
    graph[("src", "to", "dst")].edge_weight = torch.ones(8) / 2

    smoothing_provider = ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="edge_weight",
        row_normalize=False,
    )

    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[None, smoothing_provider],
    )

    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=weights,
    )

    assert smoothing_provider.projection_matrix.layout == torch.sparse_csr

    pred, target, _ = loss_inputs_multiscale
    loss = multiscale_loss(pred, target, squash=True)

    assert isinstance(loss, torch.Tensor)
    assert loss.shape == (), "squash=True should return one aggregated loss"
    loss = multiscale_loss(pred, target, squash=False)

    assert isinstance(loss, torch.Tensor)
    assert loss.shape == (pred.shape[-1],), "squash=False should return one loss per variable"


def test_multiscale_loss_equivalent_to_per_scale_loss() -> None:
    """Test equivalence when only one scale is used."""
    tensor_shape = [1, 1, 2, 4, 1]  # (batch, output_steps, ens, latlon, vars)

    pred = torch.zeros(tensor_shape)
    pred[0, 0, :, 0] = torch.tensor([1.0])
    target = torch.zeros([tensor_shape[0], tensor_shape[1], 1, tensor_shape[3], tensor_shape[4]])

    per_scale_loss = CRPS()
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=[1.0],
    )

    loss = multiscale_loss(pred, target)
    loss_crps = per_scale_loss(pred, target)

    assert isinstance(loss, torch.Tensor)
    assert torch.allclose(loss, loss_crps), "Loss for single/original scale should be equal to the CRPS"


def test_multiscale_forwards_layout_kwargs_to_filtered_per_scale_loss() -> None:
    """Nested per-scale filtered losses must receive layout kwargs."""
    data_indices = IndexCollection(DictConfig({"forcing": [], "diagnostic": []}), {"a": 0, "b": 1})
    multiscale_loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
                "weights": [1.0],
                "loss_matrices": [None],
                "per_scale_loss": {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "scalers": [],
                },
            },
        ),
        scalers={},
        data_indices=data_indices,
    )

    pred = torch.ones((1, 1, 1, 4, 2))
    target = torch.zeros((1, 1, 1, 4, 2))
    loss = multiscale_loss(
        pred,
        target,
        group=None,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_FULL,
    )

    assert isinstance(loss, torch.Tensor)
    assert loss.shape == ()


def test_multiscale_loss_preserves_single_variable_dimension() -> None:
    pred = torch.ones((1, 1, 1, 4, 1))
    target = torch.zeros_like(pred)
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=MSELoss(),
        weights=[0.25, 0.75],
        multiscale_config={"loss_matrices": [None, None]},
    )

    loss = multiscale_loss(pred, target, squash=False)

    assert loss.shape == (1,)


def test_multiscale_loss_forwards_scaler_indices() -> None:
    pred = torch.zeros((1, 1, 1, 2, 2))
    pred[0, 0, 0, 0, 0] = 10.0
    pred[0, 0, 0, 0, 1] = 1.0
    target = torch.zeros((1, 1, 1, 2, 2))

    per_scale_loss = MSELoss()
    per_scale_loss.add_scaler(TensorDim.GRID, torch.ones(2), name="grid_weights")
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=[1.0],
    )

    scaler_indices = (..., [1])
    loss = multiscale_loss(pred, target, scaler_indices=scaler_indices)
    expected = per_scale_loss(pred, target, scaler_indices=scaler_indices)

    assert torch.allclose(loss, expected)


def test_multiscale_loss_forwards_group_and_without_scalers() -> None:
    per_scale_loss = TrackingLoss()
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=[1.0],
    )

    pred = torch.zeros((1, 1, 1, 2, 1))
    target = torch.zeros((1, 1, 1, 2, 1))
    sentinel_group = FakeGroup(size=1)

    multiscale_loss(
        pred,
        target,
        scaler_indices=(..., [0]),
        without_scalers=["node_weights"],
        group=sentinel_group,
    )

    assert per_scale_loss.calls == [
        {
            "scaler_indices": (..., [0]),
            "without_scalers": ["node_weights"],
            "grid_shard_slice": None,
            "group": sentinel_group,
            "kwargs": {},
        },
    ]


def test_multiscale_loss_uses_grid_shard_sizes_for_sharding(
    mocker: MockerFixture,
) -> None:
    per_scale_loss = TrackingLoss()
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=[1.0],
    )
    group = FakeGroup(size=2)
    grid_shard_sizes = [1, 1]
    channel_shard_sizes_pred = [1, 1]
    channel_shard_sizes_y = [1, 1]
    pred = torch.zeros((1, 1, 1, 2, 1))
    target = torch.zeros((1, 1, 1, 2, 1))

    prepare = mocker.patch.object(
        multiscale_loss,
        "_prepare_for_smoothing",
        return_value=(pred, target, channel_shard_sizes_pred, channel_shard_sizes_y),
    )
    a2a = mocker.patch(
        "anemoi.training.losses.multiscale.all_to_all_transpose",
        side_effect=lambda x, *_args: x,
    )

    multiscale_loss(
        pred,
        target,
        group=group,
        grid_shard_sizes=grid_shard_sizes,
    )

    prepare.assert_called_once()
    called_pred, called_target, called_group, called_sizes = prepare.call_args.args
    torch.testing.assert_close(called_pred, pred)
    torch.testing.assert_close(called_target, target)
    assert called_group is group
    assert called_sizes == grid_shard_sizes
    # Two all_to_all_transpose calls: one for y_pred_ens_tmp, one for y_tmp
    assert a2a.call_count == 2


def test_multiscale_loss_forwards_extra_kwargs() -> None:
    per_scale_loss = TrackingLoss()
    multiscale_loss = MultiscaleLossWrapper(
        per_scale_loss=per_scale_loss,
        weights=[1.0],
    )

    pred = torch.zeros((1, 1, 1, 2, 1))
    target = torch.zeros((1, 1, 1, 2, 1))
    sentinel = object()

    multiscale_loss(
        pred,
        target,
        custom_kwarg=sentinel,
    )

    assert per_scale_loss.calls == [
        {
            "scaler_indices": None,
            "without_scalers": None,
            "grid_shard_slice": None,
            "group": None,
            "kwargs": {"custom_kwarg": sentinel},
        },
    ]


def test_deepcopy_multiscale_loss_does_not_raise(mocker: MockerFixture) -> None:
    """deepcopy(MultiscaleLossWrapper) must not raise with CSR smoothing matrices."""
    import copy

    graph = HeteroData()
    graph["src"].num_nodes = 4
    graph["dst"].num_nodes = 4
    graph[("src", "to", "dst")].edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    graph[("src", "to", "dst")].edge_weight = torch.ones(4)

    provider = ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="edge_weight",
        row_normalize=False,
    )
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[provider],
    )
    loss = MultiscaleLossWrapper(per_scale_loss=MSELoss(), weights=[1.0])
    copy.deepcopy(loss)  # must not raise NotImplementedError on CSR tensors


def _mixing_smoother(num_nodes: int, self_weight: float) -> ProjectionGraphProvider:
    """Smoother in which each node keeps ``self_weight`` of its own value and shares the rest evenly."""
    graph = HeteroData()
    graph["src"].num_nodes = num_nodes
    graph["dst"].num_nodes = num_nodes
    nodes = torch.arange(num_nodes)
    src, dst = torch.meshgrid(nodes, nodes, indexing="ij")
    graph[("src", "to", "dst")].edge_index = torch.stack([src.reshape(-1), dst.reshape(-1)])
    weights = torch.where(src == dst, self_weight, (1.0 - self_weight) / (num_nodes - 1))
    graph[("src", "to", "dst")].edge_weight = weights.reshape(-1)
    return ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="edge_weight",
        row_normalize=False,
    )


@pytest.fixture
def two_smoother_multiscale_crps(mocker: MockerFixture) -> MultiscaleLossWrapper:
    """CRPS at a wide scale, a narrower scale and full resolution, on 4 nodes."""
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[_mixing_smoother(4, 0.25), _mixing_smoother(4, 0.5), None],
    )
    return MultiscaleLossWrapper(per_scale_loss=CRPS(ignore_nans=True), weights=[1.0, 1.0, 1.0])


def test_multiscale_isolated_observation_matches_per_scale_loss(
    two_smoother_multiscale_crps: MultiscaleLossWrapper,
) -> None:
    """A single observed node is scored once in total, as by the per-scale loss on its own."""
    torch.manual_seed(0)
    pred = torch.randn((1, 1, 4, 4, 1))
    target = torch.full((1, 1, 1, 4, 1), torch.nan)
    target[0, 0, 0, 0, 0] = 0.3

    loss = two_smoother_multiscale_crps(pred, target)

    torch.testing.assert_close(loss, CRPS(ignore_nans=True)(pred, target))


def test_multiscale_ignores_prediction_where_target_is_missing(
    two_smoother_multiscale_crps: MultiscaleLossWrapper,
) -> None:
    torch.manual_seed(0)
    pred = torch.randn((1, 1, 3, 4, 2), requires_grad=True)
    target = torch.randn((1, 1, 1, 4, 2))
    target[0, 0, 0, 1:3, 0] = torch.nan

    loss = two_smoother_multiscale_crps(pred, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.all(pred.grad[..., 1:3, 0] == 0)
    assert torch.any(pred.grad[..., 0] != 0)
    changed = pred.detach().clone()
    changed[..., 1:3, 0] += 5.0
    torch.testing.assert_close(two_smoother_multiscale_crps(changed, target), loss.detach())


class RecordingNaNLoss(BaseLoss):
    """Per-scale loss that ignores NaNs and records the targets it receives."""

    def __init__(self) -> None:
        super().__init__(ignore_nans=True)
        self.targets: list[torch.Tensor] = []

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        squash: bool = True,
        **kwargs: object,
    ) -> torch.Tensor:
        del pred, squash, kwargs
        self.targets.append(target.clone())
        return torch.tensor(0.0)


def _ring_smoother() -> ProjectionGraphProvider:
    """Smoother over a 4-node ring: each node averages itself and one neighbour."""
    graph = HeteroData()
    graph["src"].num_nodes = 4
    graph["dst"].num_nodes = 4
    graph[("src", "to", "dst")].edge_index = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 2, 2, 3, 3, 0]])
    graph[("src", "to", "dst")].edge_weight = torch.ones(8) / 2
    return ProjectionGraphProvider(
        graph=graph,
        edges_name=("src", "to", "dst"),
        edge_weight_attribute="edge_weight",
        row_normalize=False,
    )


def _nan_target_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random ensemble prediction and a target with one missing value at grid point 1."""
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn((1, 1, 2, 4, 2), generator=generator)
    target = torch.randn((1, 1, 1, 4, 2), generator=generator)
    nan_mask = torch.zeros_like(target, dtype=torch.bool)
    nan_mask[0, 0, 0, 1, 0] = True
    return pred, target.masked_fill(nan_mask, float("nan")), nan_mask


def test_multiscale_masks_only_original_nan_targets(mocker: MockerFixture) -> None:
    """NaN targets and the matching predictions are filled before smoothing and masked per scale, without a halo."""
    provider = _ring_smoother()
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[provider, None],
    )
    weights = [1.0, 2.0]
    multiscale_loss = MultiscaleLossWrapper(per_scale_loss=CRPS(ignore_nans=True), weights=weights)
    pred, target, nan_mask = _nan_target_inputs()

    loss = multiscale_loss(pred, target)

    # Expected: smooth the 0-filled prediction and target densely, then mask only the original NaN point.
    smoothing = provider.projection_matrix.to_dense()
    filled_pred = pred.masked_fill(nan_mask, 0.0)
    filled = target.masked_fill(nan_mask, 0.0)
    smooth_pred = torch.einsum("gh,btehc->btegc", smoothing, filled_pred)
    smooth_target = torch.einsum("gh,btehc->btegc", smoothing, filled)
    bands = [(smooth_pred, smooth_target), (filled_pred - smooth_pred, filled - smooth_target)]
    crps = CRPS(ignore_nans=True)
    expected = sum(
        weight * crps(band_pred, band_target.masked_fill(nan_mask, float("nan")))
        for weight, (band_pred, band_target) in zip(weights, bands, strict=True)
    )

    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)


def test_multiscale_nan_fill_leaves_finite_targets_unchanged(mocker: MockerFixture) -> None:
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[_ring_smoother(), None],
    )
    pred, target, nan_mask = _nan_target_inputs()
    target = target.masked_fill(nan_mask, 0.5)

    loss_ignoring_nans = MultiscaleLossWrapper(per_scale_loss=CRPS(ignore_nans=True), weights=[1.0, 2.0])
    loss_plain = MultiscaleLossWrapper(per_scale_loss=CRPS(), weights=[1.0, 2.0])

    assert torch.equal(
        loss_ignoring_nans(pred, target),
        loss_plain(pred, target),
    )


def test_multiscale_nan_target_without_ignore_nans_gives_nan(mocker: MockerFixture) -> None:
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[_ring_smoother(), None],
    )
    multiscale_loss = MultiscaleLossWrapper(per_scale_loss=CRPS(), weights=[1.0, 2.0])
    pred, target, _ = _nan_target_inputs()

    assert torch.isnan(multiscale_loss(pred, target))


def test_multiscale_sharded_smooths_filled_target_and_restores_nans(mocker: MockerFixture) -> None:
    """With sharding, the filled prediction and target are smoothed and NaNs are restored in the grid-sharded layout."""
    per_scale_loss = RecordingNaNLoss()
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[None, None],
    )
    multiscale_loss = MultiscaleLossWrapper(per_scale_loss=per_scale_loss, weights=[1.0, 1.0])
    pred, target, nan_mask = _nan_target_inputs()
    prepare = mocker.patch.object(
        multiscale_loss,
        "_prepare_for_smoothing",
        side_effect=lambda p, y, *_args: (p, y, [1, 1], [1, 1]),
    )
    mocker.patch(
        "anemoi.training.losses.multiscale.all_to_all_transpose",
        side_effect=lambda x, *_args: x,
    )

    multiscale_loss(pred, target, group=FakeGroup(size=2), grid_shard_sizes=[2, 2])

    smoothed_pred, smoothed_target = prepare.call_args.args[:2]
    torch.testing.assert_close(smoothed_pred, pred.masked_fill(nan_mask, 0.0))
    torch.testing.assert_close(smoothed_target, target.masked_fill(nan_mask, 0.0))
    assert len(per_scale_loss.targets) == 2
    for received in per_scale_loss.targets:
        assert torch.equal(torch.isnan(received), nan_mask)


@pytest.mark.parametrize("nan_variable", ["a", "f"], ids=["paired_target", "unpaired_forcing"])
def test_multiscale_masks_predictions_through_the_variable_mapping(mocker: MockerFixture, nan_variable: str) -> None:
    """NaN targets mask the prediction variables they are compared with, also when the layouts differ.

    Built from a config, the LossVariableMapper sits outside the wrapper. The prediction arrives in the
    model-output layout and the target in the full data layout, which also holds the forcings (as in the
    plot callbacks); the mapper selects the compared pairs before the wrapper masks position by position.
    A NaN in a target variable that is not compared (the forcing) must not mask any prediction.
    """
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[_ring_smoother(), None],
    )
    # data layout: [f, a, b] with forcing "f"; model output layout: [a, b]
    data_indices = IndexCollection(DictConfig({"forcing": ["f"], "diagnostic": []}), {"f": 0, "a": 1, "b": 2})
    config = {
        "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
        "weights": [1.0, 2.0],
        "multiscale_config": {"loss_matrices": ["ring", None]},
        "per_scale_loss": {"_target_": "anemoi.training.losses.CRPS", "scalers": [], "ignore_nans": True},
    }
    multiscale_loss = get_loss_function(DictConfig(config), scalers={}, data_indices=data_indices)
    pred, target, _ = _nan_target_inputs()  # two output variables, NaN in the first one ("a")
    forcing = torch.randn((*target.shape[:-1], 1), generator=torch.Generator().manual_seed(1))
    if nan_variable == "f":  # move the missing value from "a" to the forcing
        forcing[0, 0, 0, 1, 0] = float("nan")
        target = torch.nan_to_num(target, nan=0.5)
    target_full = torch.cat([forcing, target], dim=-1)

    loss = multiscale_loss(
        pred,
        target_full,
        pred_layout=IndexSpace.MODEL_OUTPUT,
        target_layout=IndexSpace.DATA_FULL,
    )

    # Same loss on tensors that are aligned beforehand, without a variable mapping.
    aligned = MultiscaleLossWrapper(per_scale_loss=CRPS(ignore_nans=True), weights=[1.0, 2.0])
    expected = aligned(pred, target)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)


def _time_aggregate_config(inner: dict) -> dict:
    return {
        "_target_": "anemoi.training.losses.aggregate.TimeAggregateLossWrapper",
        "time_aggregation_types": ["mean", "diff"],
        "loss_fn": inner,
    }


def _multiscale_config(inner: dict) -> dict:
    return {
        "_target_": "anemoi.training.losses.MultiscaleLossWrapper",
        "weights": [1.0, 2.0],
        "multiscale_config": {"loss_matrices": ["ring", None]},
        "per_scale_loss": inner,
    }


@pytest.mark.parametrize(
    "nesting",
    ["multiscale", "time_aggregate", "time_inside_multiscale", "multiscale_inside_time"],
)
def test_loss_wrappers_sit_inside_one_variable_mapper(mocker: MockerFixture, nesting: str) -> None:
    """Loss wrappers built from a config sit inside one variable mapper, however they are nested.

    The prediction comes in model-output order and the target in full-data order, here with a forcing and
    a diagnostic, so the same variable sits at different positions on the two sides. The mapper selects
    and lines them up first, so the wrappers only work on the variables that enter the loss.
    """
    mocker.patch(
        "anemoi.training.losses.multiscale.MultiscaleLossWrapper._load_smoothing_matrices",
        return_value=[_ring_smoother(), None],
    )
    data_indices = IndexCollection(
        DictConfig({"forcing": ["f"], "diagnostic": ["d"]}),
        {"a": 0, "f": 1, "d": 2, "b": 3},
    )
    crps = {"_target_": "anemoi.training.losses.CRPS", "scalers": []}
    config = {
        "multiscale": _multiscale_config(crps),
        "time_aggregate": _time_aggregate_config(crps),
        "time_inside_multiscale": _multiscale_config(_time_aggregate_config(crps)),
        "multiscale_inside_time": _time_aggregate_config(_multiscale_config(crps)),
    }[nesting]
    loss = get_loss_function(DictConfig(config), scalers={}, data_indices=data_indices)

    names = list(data_indices.model.output.ordered_names)
    pred_positions = [data_indices.model.output.name_to_index[name] for name in names]
    target_positions = [data_indices.name_to_index[name] for name in names]
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn((1, 2, 2, 4, len(names)), generator=generator)
    target = torch.randn((1, 2, 1, 4, len(data_indices.name_to_index)), generator=generator)

    value = loss(pred, target, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_FULL)
    expected = loss.loss(pred[..., pred_positions], target[..., target_positions])

    assert isinstance(loss, LossVariableMapper)
    assert not any(isinstance(module, LossVariableMapper) for module in loss.loss.modules())
    torch.testing.assert_close(value, expected)
