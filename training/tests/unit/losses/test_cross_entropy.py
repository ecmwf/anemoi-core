# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from omegaconf import DictConfig

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.models.layers.bounding import SoftmaxBounding
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import CrossEntropyLoss
from anemoi.training.losses import get_loss_function
from anemoi.training.schemas.training import CombinedLossSchema
from anemoi.training.schemas.training import CrossEntropyLossSchema
from anemoi.training.utils.enums import TensorDim

GRID = 7
GRIDDED_LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)


def _src(data: torch.Tensor) -> GriddedSource:
    """Wrap a ``(bs, time, ens, grid, classes)`` tensor in the source view the losses take."""
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"class_{index}" for index in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[GRIDDED_LAYOUT.grid], 2),
        layout=GRIDDED_LAYOUT,
    )


def _random_inputs(ens: int, num_classes: int = 4, soft: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Random logits (bs=2, t=1, ens, grid, C) and targets (bs=2, t=1, 1, grid, C).

    The loss takes probabilities: pass it ``pred.softmax(-1)``. The logits are what torch's cross-entropy takes.
    """
    gen = torch.Generator().manual_seed(0)
    pred = torch.randn(2, 1, ens, GRID, num_classes, generator=gen)
    if soft:
        target = torch.softmax(torch.randn(2, 1, 1, GRID, num_classes, generator=gen), dim=-1)
    else:
        target = F.one_hot(torch.randint(0, num_classes, (2, 1, 1, GRID), generator=gen), num_classes)
    return pred, target.float()


def _expected_ce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Members' mean cross-entropy from torch, summed over time and grid, averaged over the batch."""
    ce = F.cross_entropy(pred.movedim(-1, 1), target.expand_as(pred).movedim(-1, 1), reduction="none")
    return ce.mean(dim=2).sum(dim=(1, 2)).mean()


def _expected_ensemble_mean_ce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the members' mean probability, summed over time and grid, averaged over the batch."""
    mean_probs = pred.softmax(-1).mean(dim=2)
    ce = -(target[:, :, 0] * mean_probs.log()).sum(dim=-1)
    return ce.sum(dim=(1, 2)).mean()


@pytest.mark.parametrize(
    ("ensemble_mean", "expected"),
    [(False, (-math.log(0.10) - math.log(0.001)) / 2), (True, -math.log((0.10 + 0.001) / 2))],
    ids=["per_member", "ensemble_mean"],
)
def test_worked_example(ensemble_mean: bool, expected: float) -> None:
    # class 1 observed; member 1 gave it 10 %, member 2 gave it 0.1 %. By default each member is
    # scored and the losses averaged; with ensemble_mean the members' mean probability is scored.
    pred = torch.tensor([[0.90, 0.10], [0.999, 0.001]])[None, None, :, None, :]
    target = torch.tensor([0.0, 1.0])[None, None, None, None, :]
    loss = CrossEntropyLoss(ensemble_mean=ensemble_mean)(_src(pred), _src(target), squash_mode="sum")
    assert loss.item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("ensemble_mean", [False, True])
def test_softmax_bounding_gives_torch_cross_entropy(ensemble_mean: bool) -> None:
    """With a SoftmaxBounding in front, loss and gradient equal a cross-entropy on the logits from torch."""
    pred, target = _random_inputs(ens=3, soft=True)
    logits = pred.clone().requires_grad_()
    reference = pred.clone().requires_grad_()
    bounding = SoftmaxBounding(variables=[f"class_{index}" for index in range(pred.shape[-1])])

    loss = CrossEntropyLoss(ensemble_mean=ensemble_mean)(bounding(_src(logits)), _src(target), squash_mode="sum")
    expected = (_expected_ensemble_mean_ce if ensemble_mean else _expected_ce)(reference, target)
    loss.backward()
    expected.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(logits.grad, reference.grad)


def test_rejects_predictions_that_are_not_probabilities() -> None:
    pred, target = _random_inputs(ens=2)
    loss = CrossEntropyLoss()
    with pytest.raises(ValueError, match="SoftmaxBounding"):
        loss(_src(pred), _src(target))
    # the check runs again until it passes once
    with pytest.raises(ValueError, match="SoftmaxBounding"):
        loss(_src(pred), _src(target))
    loss(_src(pred.softmax(-1)), _src(target))
    assert loss._probabilities_checked


def test_zero_probability_gives_finite_loss_and_gradient() -> None:
    pred = torch.tensor([1.0, 0.0])[None, None, None, None, :].requires_grad_()
    target = torch.tensor([0.0, 1.0])[None, None, None, None, :]
    loss = CrossEntropyLoss(eps=1e-6)(_src(pred), _src(target), squash_mode="sum")
    assert loss.item() == pytest.approx(-math.log(1e-6))
    loss.backward()
    assert pred.grad[..., 1].item() == pytest.approx(-1e6)


def test_avg_squash_reports_ce_over_num_classes() -> None:
    pred, target = _random_inputs(ens=3, num_classes=5)
    probs = pred.softmax(-1)
    loss = CrossEntropyLoss()
    loss.add_scaler(TensorDim.GRID, torch.ones(GRID), name="grid")
    loss.add_scaler(TensorDim.VARIABLE, torch.ones(5), name="variable")
    expected = _expected_ce(pred, target)
    torch.testing.assert_close(loss(_src(probs), _src(target), squash_mode="sum"), expected)
    torch.testing.assert_close(loss(_src(probs), _src(target)), expected / 5)
    assert loss(_src(probs), _src(target), squash=False).shape == (5,)


def test_rejects_class_count_mismatch() -> None:
    pred, target = _random_inputs(ens=2)
    with pytest.raises(ValueError, match="classes"):
        CrossEntropyLoss()(_src(pred.softmax(-1)), _src(target[..., :3]))


@pytest.mark.parametrize("ensemble_mean", [False, True])
@pytest.mark.parametrize("nan_in", ["target", "pred"])
def test_ignore_nans_drops_the_grid_point(nan_in: str, ensemble_mean: bool) -> None:
    pred, target = _random_inputs(ens=3)
    pred = pred.softmax(-1)
    loss = CrossEntropyLoss(ignore_nans=True, ensemble_mean=ensemble_mean)
    dropped = target.clone()
    dropped[0, 0, 0, 2] = 0.0
    expected = loss(_src(pred), _src(dropped))

    if nan_in == "target":
        target[0, 0, 0, 2] = float("nan")
    else:
        pred[0, 0, 1, 2, 0] = float("nan")

    assert torch.isnan(CrossEntropyLoss(ensemble_mean=ensemble_mean)(_src(pred), _src(target)))
    torch.testing.assert_close(loss(_src(pred), _src(target)), expected)


@pytest.mark.parametrize("ensemble_mean", [False, True])
def test_tabular_source_without_ensemble_axis(ensemble_mean: bool) -> None:
    pred, target = _random_inputs(ens=1)
    pred, target = pred[0, 0, 0], target[0, 0, 0]  # (observations, classes)

    def view(data: torch.Tensor) -> TabularSource:
        return TabularSource(
            name="obs",
            values=[data],
            variables=[f"class_{index}" for index in range(data.shape[-1])],
            statistics={},
            coordinates=[torch.zeros(data.shape[0], 2)],
            layout=TensorLayout(grid=0, variables=1),
            boundaries=[(slice(0, data.shape[0]),)],
            timedeltas=[torch.zeros(data.shape[0])],
        )

    loss = CrossEntropyLoss(ensemble_mean=ensemble_mean)(view(pred.softmax(-1)), view(target), squash_mode="sum")
    torch.testing.assert_close(loss, F.cross_entropy(pred, target))


def test_built_from_config_inside_combined_loss() -> None:
    config = {
        "_target_": "anemoi.training.losses.combined.CombinedLoss",
        "scalers": ["grid"],
        "losses": [
            {
                "_target_": "anemoi.training.losses.CrossEntropyLoss",
                "ignore_nans": True,
                "eps": 1e-5,
                "ensemble_mean": True,
            },
        ],
    }
    schema = CombinedLossSchema.model_validate(config)
    assert isinstance(schema.losses[0], CrossEntropyLossSchema)
    loss = get_loss_function(
        DictConfig(schema.model_dump(by_alias=True)),
        scalers={"grid": (TensorDim.GRID, torch.ones(GRID))},
    )
    assert isinstance(loss, CombinedLoss)
    assert isinstance(loss.losses[0], CrossEntropyLoss)
    assert loss.losses[0].ignore_nans is True
    assert loss.losses[0].eps == 1e-5
    assert loss.losses[0].ensemble_mean is True
    assert "grid" in loss.losses[0].scaler
