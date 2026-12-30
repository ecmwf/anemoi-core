# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import math
from types import SimpleNamespace

import einops
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from pytest_mock import MockerFixture

from anemoi.models.data import Source, TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.spectral_helpers import latitude_quadrature
from anemoi.models.layers.spectral_transforms import InverseOctahedralSHT
from anemoi.training.losses import (
    CRPS,
    FourierCorrelationLoss,
    HuberLoss,
    LogCoshLoss,
    LogSpectralDistance,
    MAELoss,
    MSELoss,
    PowerSpectrumLoss,
    RMSELoss,
    SpectralAMSELoss,
    SpectralCRPSLoss,
    get_loss_function,
)
from anemoi.training.losses.base import BaseLoss, FunctionalLoss
from anemoi.training.train.methods.base import BaseTrainingModule, resolve_subgrid
from anemoi.training.utils.enums import TensorDim

spectral_loss_kwargs: dict[type[BaseLoss], dict[str, object]] = {
    LogSpectralDistance: {"transform": "fft2d", "x_dim": 4, "y_dim": 4},
    FourierCorrelationLoss: {"transform": "fft2d", "x_dim": 4, "y_dim": 4},
    SpectralCRPSLoss: {"transform": "fft2d", "x_dim": 4, "y_dim": 4},
    SpectralAMSELoss: {"transform": "octahedral_sht", "nlat": 8},
    PowerSpectrumLoss: {"transform": "octahedral_sht", "nlat": 8},
}
spectral_losses = list(spectral_loss_kwargs)
losses = [MSELoss, HuberLoss, MAELoss, RMSELoss, LogCoshLoss, CRPS, *spectral_losses]


GRIDDED_LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)


def _gridded_source_view(data: torch.Tensor) -> Source:
    """Wrap a five-dimensional loss tensor in the current public loss input type."""
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"variable_{index}" for index in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[GRIDDED_LAYOUT.grid], 2, device=data.device),
        layout=GRIDDED_LAYOUT,
    )


def _resolve_subgrid(cfg: dict, output_mask: SimpleNamespace | None = None) -> None:
    multi_cfg = OmegaConf.create({"data": cfg})
    resolve_subgrid(multi_cfg, {"data": output_mask})
    return multi_cfg["data"]


def _make_loss(target: str, output_mask: SimpleNamespace | None = None, **kwargs) -> BaseLoss:
    cfg = {"_target_": target, "scalers": []}
    cfg.update(kwargs)
    cfg = _resolve_subgrid(cfg, output_mask)
    return get_loss_function(DictConfig(cfg))


def _assert_variable_and_scalar_shapes(
    loss: BaseLoss,
    pred: torch.Tensor,
    target: torch.Tensor,
    nvars: int,
) -> None:
    out = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    assert out.shape == (nvars,), "squash=False should return per-variable loss"
    out_total = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=True)
    assert out_total.numel() == 1, "squash=True should return a single aggregated loss"


@pytest.mark.parametrize("scaler_name", ["stdev_tendency", "var_tendency"])
def test_tendency_scaler_logs_small_weights_including_data_index_zero(
    scaler_name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log the actual prognostic weights, including small values at dataset index zero."""
    data_indices = IndexCollection(
        DictConfig({"forcing": ["forcing"], "diagnostic": ["diag"], "target": ["truth"]}),
        {"a": 0, "forcing": 1, "truth": 2, "b": 3, "diag": 4},
    )
    weights = torch.tensor([0.0001234, 0.0005678, 1.0])
    with caplog.at_level(logging.INFO, logger="anemoi.training.losses.loss"):
        get_loss_function(
            DictConfig({"_target_": "anemoi.training.losses.MSELoss", "scalers": [scaler_name]}),
            scalers={scaler_name: (TensorDim.VARIABLE.value, weights)},
            data_indices=data_indices,
        )

    assert caplog.messages == [
        "Parameter a is being scaled by statistic_tendencies by 0.0001234",
        "Parameter b is being scaled by statistic_tendencies by 0.0005678",
    ]


@pytest.mark.parametrize("scaler_name", ["stdev_tendency", "var_tendency"])
def test_tendency_scaler_applies_without_data_indices(scaler_name: str) -> None:
    """Optional variable metadata must not prevent attaching and applying a tendency scaler."""
    loss = get_loss_function(
        DictConfig({"_target_": "anemoi.training.losses.MSELoss", "scalers": [scaler_name, "grid"]}),
        scalers={
            scaler_name: (TensorDim.VARIABLE.value, torch.tensor([2.0, 4.0])),
            "grid": (TensorDim.GRID.value, torch.ones(1)),
        },
    )
    pred = torch.tensor([1.0, 2.0]).reshape(1, 1, 1, 1, 2)

    # Mean weighted squared error: (2 * 1^2 + 4 * 2^2) / 2 = 9.
    torch.testing.assert_close(
        loss(_gridded_source_view(pred), _gridded_source_view(torch.zeros_like(pred))),
        torch.tensor(9.0),
    )


def test_unsquashed_loss_preserves_single_variable_dimension() -> None:
    pred = torch.ones((1, 1, 1, 4, 1), requires_grad=True)
    target = torch.zeros_like(pred)

    loss = MSELoss()(_gridded_source_view(pred), _gridded_source_view(target), squash=False)

    torch.testing.assert_close(loss, torch.tensor([4.0]))
    (grad,) = torch.autograd.grad(loss.sum(), pred)
    torch.testing.assert_close(grad, torch.full_like(pred, 2.0))


@pytest.mark.parametrize(
    "loss_cls",
    losses,
)
def test_manual_init(loss_cls: type[BaseLoss]) -> None:
    loss = loss_cls(**spectral_loss_kwargs.get(loss_cls, {}))
    assert isinstance(loss, BaseLoss)


def _expected_crps(preds: torch.Tensor, targets: torch.Tensor, alpha: float) -> torch.Tensor:
    ens_size = preds.shape[-1]
    mae = torch.mean(torch.abs(targets[..., None] - preds), dim=-1)
    pair_sum = torch.zeros_like(mae)
    for i in range(ens_size - 1):
        pair_sum += torch.sum(torch.abs(preds[..., i].unsqueeze(-1) - preds[..., i + 1 :]), dim=-1)
    coef = -(alpha / (ens_size * (ens_size - 1)) + (1.0 - alpha) / (ens_size**2))
    return mae + coef * pair_sum


def test_crps_defaults_to_almost_fair_stable_backend() -> None:
    loss = CRPS()
    assert loss.alpha == 0.95
    assert loss.backend == "stable"
    assert loss.name == "crps0.95"


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.95, 1.0])
def test_crps_backends_match_expected_formula(alpha: float) -> None:
    preds = torch.randn(2, 2, 3, 4, 5, dtype=torch.float64)
    targets = torch.randn(2, 2, 3, 4, dtype=torch.float64)

    expected = _expected_crps(preds, targets, alpha)
    naive = CRPS(alpha=alpha, backend="naive")._kernel_crps(preds, targets)
    stable = CRPS(alpha=alpha, backend="stable")._kernel_crps(preds, targets)

    torch.testing.assert_close(naive, expected)
    torch.testing.assert_close(stable, expected)


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_crps_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha must be in the range"):
        CRPS(alpha=alpha)


def test_crps_rejects_invalid_backend() -> None:
    with pytest.raises(ValueError, match="Unknown CRPS backend"):
        CRPS(backend="unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize("ignore_nans", [False, True])
def test_crps_with_singleton_target_ensemble_dim(ignore_nans: bool) -> None:
    pred = torch.zeros(2, 1, 4, 3, 2)
    target = torch.zeros(2, 1, 1, 3, 2)

    out = CRPS(ignore_nans=ignore_nans)(_gridded_source_view(pred), _gridded_source_view(target), squash=False)

    torch.testing.assert_close(out, torch.zeros(2))


@pytest.mark.parametrize("ensemble_dim", [0, 2, 4])
def test_crps_mask_nans_preserves_ensemble_sizes(ensemble_dim: int) -> None:
    pred = torch.ones(1, 1, 3, 3, 1)
    target = torch.ones(1, 1, 2, 3, 1)
    pred[:, :, 1, 0, 0] = torch.nan
    target[:, :, 0, 1, 0] = torch.nan

    expected_pred = torch.ones_like(pred)
    expected_target = torch.ones_like(target)
    expected_pred[:, :, :, :2, :] = 0
    expected_target[:, :, :, :2, :] = 0
    pred = pred.movedim(2, ensemble_dim)
    target = target.movedim(2, ensemble_dim)
    axes = ["batch", "time", "grid", "variables"]
    axes.insert(ensemble_dim, "ensemble")
    layout = TensorLayout(**{name: index for index, name in enumerate(axes)})

    masked_pred, masked_target = CRPS(ignore_nans=True).mask_nans(pred, target, layout)

    assert masked_pred.shape == pred.shape
    assert masked_target.shape == target.shape
    torch.testing.assert_close(masked_pred, expected_pred.movedim(2, ensemble_dim))
    torch.testing.assert_close(masked_target, expected_target.movedim(2, ensemble_dim))


@pytest.mark.parametrize("backend", ["naive", "stable"])
def test_crps_ignore_nans_masks_loss_and_gradients(backend: str) -> None:
    pred = torch.tensor([1.0, torch.nan, 9.0, 3.0, 5.0, 11.0]).reshape(1, 1, 2, 3, 1).requires_grad_()
    target = torch.tensor([0.0, 0.0, torch.nan]).reshape(1, 1, 1, 3, 1)

    loss = CRPS(alpha=0.0, backend=backend, ignore_nans=True)(_gridded_source_view(pred), _gridded_source_view(target))

    # Only the first point contributes: mean(|[1, 3] - 0|) - |3 - 1| / 4 = 1.5.
    torch.testing.assert_close(loss, torch.tensor(1.5))
    (grad,) = torch.autograd.grad(loss, pred)
    expected_grad = torch.tensor([0.75, 0.0, 0.0, 0.25, 0.0, 0.0]).reshape_as(pred)
    torch.testing.assert_close(grad, expected_grad)


@pytest.fixture
def functionalloss() -> type[FunctionalLoss]:
    class ReturnDifference(FunctionalLoss):
        def calculate_difference(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return pred - target

    return ReturnDifference


@pytest.fixture
def loss_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixture for loss inputs."""
    tensor_shape = [1, 1, 1, 4, 2]

    pred = torch.zeros(tensor_shape)
    pred[0, 0, 0, 0] = torch.tensor([1.0, 1.0])
    target = torch.zeros(tensor_shape)

    # With only one "grid point" differing by 1 in all
    # variables, the loss should be 1.0

    loss_result = torch.tensor([1.0])
    return pred, target, loss_result


@pytest.fixture
def loss_inputs_fine(
    loss_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixture for loss inputs with finer grid."""
    pred, target, loss_result = loss_inputs

    pred = torch.cat([pred, pred], dim=2)
    target = torch.cat([target, target], dim=2)

    return pred, target, loss_result


def test_assert_of_grid_dim(functionalloss: type[FunctionalLoss]) -> None:
    """Test that the grid dimension is set correctly."""
    loss = functionalloss()
    loss.add_scaler(TensorDim.VARIABLE, 1.0, name="variable_test")

    assert TensorDim.GRID not in loss.scaler, "Grid dimension should not be set"

    # A tensor whose layout has no variable axis cannot take a variable scaler.
    with pytest.raises(ValueError, match=r"'variables'.* is not defined"):
        loss.scale(torch.ones((4, 2)), layout=TensorLayout(grid=0, variables=None))


@pytest.mark.parametrize("add_grid_scaler", [False, True])
def test_scale_subset_indices_requires_tuple(
    functionalloss: type[FunctionalLoss],
    add_grid_scaler: bool,
) -> None:
    loss = functionalloss()
    if add_grid_scaler:
        loss.add_scaler(TensorDim.GRID, torch.tensor([1.0, 2.0, 3.0, 4.0]), name="grid_test")

    x = torch.arange(1 * 1 * 1 * 4 * 5, dtype=torch.float32).reshape(1, 1, 1, 4, 5)
    with pytest.raises(TypeError, match="must be a tuple"):
        loss.scale(x, subset_indices=[Ellipsis, [1, 3]])


@pytest.fixture
def simple_functionalloss(functionalloss: type[FunctionalLoss]) -> FunctionalLoss:
    loss = functionalloss()
    loss.add_scaler(TensorDim.GRID, torch.ones((4,)), name="unit_scaler")
    return loss


@pytest.fixture
def functionalloss_with_scaler(simple_functionalloss: FunctionalLoss) -> FunctionalLoss:
    loss = simple_functionalloss
    loss.add_scaler(TensorDim.GRID, torch.rand((4,)), name="test")
    return loss


@pytest.fixture
def functionalloss_with_scaler_fine(functionalloss: FunctionalLoss) -> FunctionalLoss:
    loss = functionalloss()
    loss.add_scaler(TensorDim.GRID, torch.rand((8,)), name="test")
    return loss


def test_simple_functionalloss(
    simple_functionalloss: FunctionalLoss,
    loss_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Test a functional loss."""
    pred, target, loss_result = loss_inputs

    loss = simple_functionalloss(_gridded_source_view(pred), _gridded_source_view(target))

    assert isinstance(loss, torch.Tensor)
    assert torch.allclose(loss, loss_result), "Loss should be equal to the expected result"


def test_batch_invariance(
    simple_functionalloss: FunctionalLoss,
    loss_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Test for batch invariance."""
    pred, target, loss_result = loss_inputs

    pred_batch_size_1 = pred
    target_batch_size_1 = target

    new_shape = list(pred.shape)
    new_shape[0] = 4

    pred_batch_size_2 = pred.expand(new_shape)
    target_batch_size_2 = target.expand(new_shape)

    assert pred_batch_size_1.shape != pred_batch_size_2.shape, "Batch size should be different"

    loss_batch_size_1 = simple_functionalloss(
        _gridded_source_view(pred_batch_size_1),
        _gridded_source_view(target_batch_size_1),
    )
    loss_batch_size_2 = simple_functionalloss(
        _gridded_source_view(pred_batch_size_2),
        _gridded_source_view(target_batch_size_2),
    )

    assert isinstance(loss_batch_size_1, torch.Tensor)
    assert torch.allclose(loss_batch_size_1, loss_result), "Loss should be equal to the expected result"

    assert isinstance(loss_batch_size_2, torch.Tensor)
    assert torch.allclose(loss_batch_size_2, loss_result), "Loss should be equal to the expected result"

    assert torch.allclose(loss_batch_size_1, loss_batch_size_2), "Losses should be equal between batch sizes"


def test_batch_invariance_without_squash(
    simple_functionalloss: FunctionalLoss,
    loss_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Test for batch invariance."""
    pred, target, _ = loss_inputs

    pred_batch_size_1 = pred
    target_batch_size_1 = target

    new_shape = list(pred.shape)
    new_shape[0] = 2

    pred_batch_size_2 = pred.expand(new_shape)
    target_batch_size_2 = target.expand(new_shape)

    assert pred_batch_size_1.shape != pred_batch_size_2.shape, "Batch size should be different"

    loss_batch_size_1 = simple_functionalloss(
        _gridded_source_view(pred_batch_size_1),
        _gridded_source_view(target_batch_size_1),
        squash=False,
    )
    loss_batch_size_2 = simple_functionalloss(
        _gridded_source_view(pred_batch_size_2),
        _gridded_source_view(target_batch_size_2),
        squash=False,
    )

    assert isinstance(loss_batch_size_1, torch.Tensor)
    assert isinstance(loss_batch_size_2, torch.Tensor)

    assert torch.allclose(loss_batch_size_1, loss_batch_size_2), "Losses should be equal between batch sizes"


def test_batch_invariance_with_scaler(
    functionalloss_with_scaler: FunctionalLoss,
    loss_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Test for batch invariance."""
    pred, target, _ = loss_inputs

    pred_batch_size_1 = pred
    target_batch_size_1 = target

    new_shape = list(pred.shape)
    new_shape[0] = 2

    pred_batch_size_2 = pred.expand(new_shape)
    target_batch_size_2 = target.expand(new_shape)

    assert pred_batch_size_1.shape != pred_batch_size_2.shape

    loss_batch_size_1 = functionalloss_with_scaler(
        _gridded_source_view(pred_batch_size_1),
        _gridded_source_view(target_batch_size_1),
    )
    loss_batch_size_2 = functionalloss_with_scaler(
        _gridded_source_view(pred_batch_size_2),
        _gridded_source_view(target_batch_size_2),
    )

    assert isinstance(loss_batch_size_1, torch.Tensor)
    assert isinstance(loss_batch_size_2, torch.Tensor)

    assert torch.allclose(loss_batch_size_1, loss_batch_size_2), "Losses should be equal between batch sizes"


def test_grid_invariance(
    functionalloss_with_scaler: FunctionalLoss,
    functionalloss_with_scaler_fine: FunctionalLoss,
    loss_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Test for batch invariance."""
    gdim = GRIDDED_LAYOUT.axis(TensorDim.GRID)
    pred_coarse, target_coarse, _ = loss_inputs
    pred_fine = torch.cat([pred_coarse, pred_coarse], dim=gdim)
    target_fine = torch.cat([target_coarse, target_coarse], dim=gdim)

    num_points_coarse = pred_coarse.shape[gdim]
    num_points_fine = pred_fine.shape[gdim]

    functionalloss_with_scaler.update_scaler("test", torch.ones((num_points_coarse,)) / num_points_coarse)
    functionalloss_with_scaler_fine.update_scaler("test", torch.ones((num_points_fine,)) / num_points_fine)

    loss_coarse = functionalloss_with_scaler(_gridded_source_view(pred_coarse), _gridded_source_view(target_coarse))
    loss_fine = functionalloss_with_scaler_fine(_gridded_source_view(pred_fine), _gridded_source_view(target_fine))

    assert isinstance(loss_coarse, torch.Tensor)
    assert isinstance(loss_fine, torch.Tensor)

    assert torch.allclose(loss_coarse, loss_fine), "Losses should be equal between grid sizes"


@pytest.mark.parametrize(
    "loss_cls",
    losses,
)
def test_dynamic_init_include(loss_cls: type[BaseLoss]) -> None:
    """Loss can be instantiated from a Hydra config with no ``scalers`` field."""
    loss_dic = {
        "_target_": f"anemoi.training.losses.{loss_cls.__name__}",
        **spectral_loss_kwargs.get(loss_cls, {}),
    }
    loss = get_loss_function(DictConfig(loss_dic))
    assert isinstance(loss, BaseLoss)


@pytest.mark.parametrize(
    "loss_cls",
    losses,
)
def test_dynamic_init_scaler(loss_cls: type[BaseLoss]) -> None:
    """Scalers listed by name in the config are attached to the loss."""
    loss_dic = {
        "_target_": f"anemoi.training.losses.{loss_cls.__name__}",
        **spectral_loss_kwargs.get(loss_cls, {}),
        "scalers": ["test"],
    }
    loss = get_loss_function(
        DictConfig(loss_dic),
        scalers={"test": ((TensorDim.GRID, TensorDim.VARIABLE), torch.ones((1, 2)))},
    )
    assert isinstance(loss, BaseLoss)

    assert "test" in loss.scaler
    dims, scaler = loss.scaler.tensors["test"]
    assert dims == (TensorDim.GRID, TensorDim.VARIABLE)
    torch.testing.assert_close(scaler, torch.ones((1, 2)))


@pytest.mark.parametrize(
    "loss_cls",
    losses,
)
def test_dynamic_init_add_all(loss_cls: type[BaseLoss]) -> None:
    """The ``"*"`` wildcard attaches every available scaler to the loss."""
    loss_dic = {
        "_target_": f"anemoi.training.losses.{loss_cls.__name__}",
        **spectral_loss_kwargs.get(loss_cls, {}),
        "scalers": ["*"],
    }
    loss = get_loss_function(
        DictConfig(loss_dic),
        scalers={"test": ((TensorDim.GRID, TensorDim.VARIABLE), torch.ones((1, 2)))},
    )
    assert isinstance(loss, BaseLoss)

    assert "test" in loss.scaler
    dims, scaler = loss.scaler.tensors["test"]
    assert dims == (TensorDim.GRID, TensorDim.VARIABLE)
    torch.testing.assert_close(scaler, torch.ones((1, 2)))


@pytest.mark.parametrize(
    "loss_cls",
    losses,
)
def test_dynamic_init_scaler_not_add(loss_cls: type[BaseLoss]) -> None:
    """An empty ``scalers`` list attaches none of the available scalers."""
    loss_dic = {
        "_target_": f"anemoi.training.losses.{loss_cls.__name__}",
        **spectral_loss_kwargs.get(loss_cls, {}),
        "scalers": [],
    }
    loss = get_loss_function(
        DictConfig(loss_dic),
        scalers={"test": (-1, torch.ones(2))},
    )
    assert isinstance(loss, BaseLoss)
    assert "test" not in loss.scaler


@pytest.mark.parametrize(
    "loss_cls",
    losses,
)
def test_dynamic_init_scaler_exclude(loss_cls: type[BaseLoss]) -> None:
    """``"!name"`` entries exclude scalers otherwise selected by ``"*"``."""
    loss_dic = {
        "_target_": f"anemoi.training.losses.{loss_cls.__name__}",
        **spectral_loss_kwargs.get(loss_cls, {}),
        "scalers": ["*", "!test"],
    }
    loss = get_loss_function(
        DictConfig(loss_dic),
        scalers={"test": (-1, torch.ones(2))},
    )
    assert isinstance(loss, BaseLoss)
    assert "test" not in loss.scaler


@pytest.mark.parametrize(
    "target",
    [
        "anemoi.training.losses.spectral.LogFFT2Distance",
        "anemoi.training.losses.spectral.FourierCorrelationLoss",
    ],
)
def test_fft2d_spectral_losses_shape_and_validation(target: str) -> None:
    """FFT2D spectral losses should produce expected output shapes and validate grid size."""
    loss = _make_loss(target, x_dim=710, y_dim=640)
    assert isinstance(loss, BaseLoss)
    assert hasattr(loss.transform, "x_dim")
    assert hasattr(loss.transform, "y_dim")

    # pred/target are (batch, steps, grid, vars)
    pred = torch.ones((6, 1, 1, 710 * 640, 2))
    target_tensor = torch.zeros((6, 1, 1, 710 * 640, 2))
    _assert_variable_and_scalar_shapes(loss, pred, target_tensor, nvars=2)

    # wrong grid size should fail (FFT2D reshape/assert)
    wrong = (torch.ones((6, 1, 1, 710 * 640 + 1, 2)), torch.zeros((6, 1, 1, 710 * 640 + 1, 2)))
    with pytest.raises(einops.EinopsError):
        _ = loss(*map(_gridded_source_view, wrong), squash=True)


@pytest.mark.parametrize(
    ("loss_cls", "ensemble_size", "transform_kwargs", "grid_shard_sizes", "spectral_shard_sizes"),
    [
        pytest.param(
            PowerSpectrumLoss,
            1,
            {"transform": "octahedral_sht", "nlat": 8},
            [104, 104],
            [2, 2],
            id="octahedral-sht-power-spectrum",
        ),
        pytest.param(
            LogSpectralDistance,
            1,
            {"transform": "fft2d", "x_dim": 4, "y_dim": 4},
            [8, 8],
            [8, 8],
            id="fft2d-log",
        ),
        pytest.param(
            FourierCorrelationLoss,
            1,
            {"transform": "fft2d", "x_dim": 4, "y_dim": 4},
            [8, 8],
            [8, 8],
            id="fft2d-fcl",
        ),
        pytest.param(
            SpectralCRPSLoss,
            4,
            {"transform": "fft2d", "x_dim": 4, "y_dim": 4},
            [8, 8],
            [8, 8],
            id="fft2d-crps",
        ),
        pytest.param(
            SpectralAMSELoss,
            1,
            {"transform": "octahedral_sht", "nlat": 8},
            [104, 104],
            [2, 2],
            id="octahedral-sht-amse",
        ),
        pytest.param(
            SpectralCRPSLoss,
            4,
            {"transform": "octahedral_sht", "nlat": 8},
            [104, 104],
            [8, 8],
            id="octahedral-sht-crps",
        ),
    ],
)
def test_spectral_losses_use_all_to_all_for_sharded_layout(
    loss_cls: type[BaseLoss],
    ensemble_size: int,
    transform_kwargs: dict[str, object],
    grid_shard_sizes: list[int],
    spectral_shard_sizes: list[int],
    mocker: MockerFixture,
) -> None:
    group = object()
    channel_shard_sizes = [1, 1]
    local_grid = grid_shard_sizes[0]

    loss = loss_cls(**transform_kwargs)
    loss.add_scaler(
        TensorDim.GRID,
        torch.ones(sum(spectral_shard_sizes)),
        name="spectral",
    )
    pred = torch.randn(1, 1, ensemble_size, local_grid, 2)
    target = torch.randn(1, 1, 1, local_grid, 2)

    def fake_all_to_all(
        x: torch.Tensor,
        dim_split: int,
        split_sizes: list[int],
        dim_concat: int,
        concat_sizes: list[int],
        _group: object,
    ) -> torch.Tensor:
        out_shape = list(x.shape)
        dim_split %= x.ndim
        dim_concat %= x.ndim
        out_shape[dim_split] = split_sizes[0]
        out_shape[dim_concat] = sum(concat_sizes)
        return torch.zeros(out_shape, dtype=x.dtype, device=x.device)

    get_sizes = mocker.patch(
        "anemoi.training.losses.spectral.get_shard_sizes",
        side_effect=[channel_shard_sizes, channel_shard_sizes, spectral_shard_sizes],
    )
    all_to_all = mocker.patch(
        "anemoi.training.losses.spectral.all_to_all_transpose",
        side_effect=fake_all_to_all,
    )
    mocker.patch("anemoi.training.losses.base.reduce_tensor", side_effect=lambda x, _group: x)
    mocker.patch("anemoi.training.losses.spectral.torch.distributed.get_rank", return_value=0)
    scale = mocker.spy(loss, "scale")

    out = loss(
        _gridded_source_view(pred),
        _gridded_source_view(target),
        group=group,
        grid_shard_slice=slice(0, local_grid),
        grid_shard_sizes=grid_shard_sizes,
        grid_dim=-2,
    )

    assert torch.isfinite(out).all()
    # The losses resolve the grid and variable axes to non-negative positions in the source layout.
    grid_axis, variable_axis = GRIDDED_LAYOUT.grid, GRIDDED_LAYOUT.variables
    assert get_sizes.call_count == 3
    assert get_sizes.call_args_list[0].args[1] == variable_axis
    assert get_sizes.call_args_list[1].args[1] == variable_axis
    assert get_sizes.call_args_list[2].args[1] == grid_axis

    assert all_to_all.call_count == 3
    assert all_to_all.call_args_list[0].args[1:] == (
        variable_axis,
        channel_shard_sizes,
        grid_axis,
        grid_shard_sizes,
        group,
    )
    assert all_to_all.call_args_list[1].args[1:] == (
        variable_axis,
        channel_shard_sizes,
        grid_axis,
        grid_shard_sizes,
        group,
    )
    assert all_to_all.call_args_list[2].args[1:] == (
        grid_axis,
        spectral_shard_sizes,
        variable_axis,
        channel_shard_sizes,
        group,
    )
    assert scale.call_args.kwargs["grid_shard_slice"] == slice(0, spectral_shard_sizes[0])


def test_reshard_spectral_loss_returns_global_slice_for_uneven_shards(mocker: MockerFixture) -> None:
    loss = LogSpectralDistance(transform="fft2d", x_dim=4, y_dim=4)
    group = object()
    spectral_shard_sizes = [9, 7]
    full_loss = torch.zeros(1, 1, 1, 16, 1)
    local_loss = torch.zeros(1, 1, 1, 7, 1)
    mocker.patch("anemoi.training.losses.spectral.get_shard_sizes", return_value=spectral_shard_sizes)
    mocker.patch("anemoi.training.losses.spectral.torch.distributed.get_rank", return_value=1)
    transpose = mocker.patch(
        "anemoi.training.losses.spectral.all_to_all_transpose",
        return_value=local_loss,
    )

    result, spectral_slice, global_spectral_size = loss._reshard_spectral_loss(
        full_loss,
        group,
        channel_shard_sizes=[1, 1],
        spectral_grid_dim=GRIDDED_LAYOUT.grid,
        variable_dim=GRIDDED_LAYOUT.variables,
    )

    assert result is local_loss
    assert spectral_slice == slice(9, 16)
    assert global_spectral_size == 16
    transpose.assert_called_once_with(
        full_loss,
        GRIDDED_LAYOUT.grid,
        spectral_shard_sizes,
        GRIDDED_LAYOUT.variables,
        [1, 1],
        group,
    )


@pytest.mark.parametrize("loss_cls", spectral_losses)
def test_spectral_losses_report_sharding_support(loss_cls: type[BaseLoss]) -> None:
    loss = loss_cls(**spectral_loss_kwargs[loss_cls])
    assert loss.supports_sharding is True
    assert loss.needs_shard_layout_info is True


def test_iter_leaf_losses_flat() -> None:
    """Test that iter_leaf_losses on a simple loss yields itself."""
    loss = MSELoss()
    leaves = list(loss.iter_leaf_losses())
    assert len(leaves) == 1
    assert leaves[0] is loss


def _octahedral_expected_points(nlat: int) -> int:
    half = [4 * (i + 1) + 16 for i in range(nlat // 2)]
    nlon = half + half[::-1]
    return int(sum(nlon))


@pytest.mark.parametrize(
    "loss_target",
    [
        ("anemoi.training.losses.spectral.SpectralAMSELoss"),
        ("anemoi.training.losses.spectral.PowerSpectrumLoss"),
    ],
)
def test_sht_powerspectraldensity_loss(loss_target: str) -> None:
    # test loss functions that use the power spectral density,
    # which is only implemented for the SHT transforms which require an octahedral grid
    nlat = 8
    nvars = 3
    expected_points = _octahedral_expected_points(nlat)

    loss = _make_loss(loss_target, transform="octahedral_sht", nlat=nlat)
    pred = torch.zeros((2, 1, 1, expected_points, nvars))
    target = torch.zeros_like(pred)
    _assert_variable_and_scalar_shapes(loss, pred, target, nvars=nvars)

    # Loss should fail with wrong grid size
    pred_wrong = torch.zeros((2, 1, 1, expected_points + 1, nvars))
    target_wrong = torch.zeros_like(pred_wrong)
    with pytest.raises(AssertionError):
        _ = loss(_gridded_source_view(pred_wrong), _gridded_source_view(target_wrong), squash=True)


@pytest.mark.parametrize("transform", ["fft2d", "dct2d"])
def test_amse_cartesian_transforms(transform: str) -> None:
    """AMSE works with the 2D transforms via radial-wavenumber binning."""
    nvars = 3
    x_dim, y_dim = 8, 6
    points = x_dim * y_dim

    loss = _make_loss(
        "anemoi.training.losses.spectral.SpectralAMSELoss",
        transform=transform,
        x_dim=x_dim,
        y_dim=y_dim,
    )

    # shapes (squash False -> per-variable, squash True -> scalar)
    pred = torch.zeros((2, 1, 1, points, nvars))
    target = torch.zeros_like(pred)
    _assert_variable_and_scalar_shapes(loss, pred, target, nvars=nvars)

    # AMSE(x, x) == 0 and AMSE >= 0 (fp64 to avoid the loss's known fp32 sqrt/square
    # eps-rounding, which is transform-agnostic)
    torch.manual_seed(0)
    pred = torch.randn(2, 1, 1, points, nvars, dtype=torch.float64)
    other = torch.randn(2, 1, 1, points, nvars, dtype=torch.float64)
    assert abs(loss(_gridded_source_view(pred), _gridded_source_view(pred), squash=True).item()) < 1e-6
    assert loss(_gridded_source_view(pred), _gridded_source_view(pred + other), squash=True).item() >= -1e-9

    # the transform's spectral-density contract (Parseval partition, cross self-consistency)
    # is covered for all transforms in models/tests/layers/test_spectral_density.py

    # gradients flow back through the radial-binning path (index_add_); the existing
    # backward tests cover the other spectral losses, not AMSE's binning
    pred = pred.clone().requires_grad_(True)
    loss(_gridded_source_view(pred), _gridded_source_view(target.double()), squash=True).backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()

    # patch-wise FFT2D has no single (ky, kx) plane to bin, so AMSE must reject it
    if transform == "fft2d":
        with pytest.raises(AssertionError, match="does not support patch-wise FFT2D"):
            SpectralAMSELoss(
                transform="fft2d",
                x_dim=x_dim,
                y_dim=y_dim,
                patch_size=[3, 4],
            )


@pytest.mark.parametrize("transform", ["fft2d", "dct2d"])
def test_powerspectrum_cartesian_transforms(transform: str) -> None:
    """PSL works with the 2D transforms via radial-wavenumber binning."""
    nvars = 3
    x_dim, y_dim = 8, 6
    points = x_dim * y_dim

    loss = _make_loss(
        "anemoi.training.losses.spectral.PowerSpectrumLoss",
        transform=transform,
        x_dim=x_dim,
        y_dim=y_dim,
    )

    pred = torch.zeros((2, 1, 1, points, nvars))
    target = torch.zeros_like(pred)
    _assert_variable_and_scalar_shapes(loss, pred, target, nvars=nvars)

    # PSL(x, x) == 0, and the power spectrum is phase-blind: PSL(x, -x) == 0 too
    torch.manual_seed(0)
    pred = torch.randn(2, 1, 1, points, nvars, dtype=torch.float64)
    assert abs(loss(_gridded_source_view(pred), _gridded_source_view(pred), squash=True).item()) < 1e-9
    assert abs(loss(_gridded_source_view(pred), _gridded_source_view(-pred), squash=True).item()) < 1e-9

    # gradients flow back through the radial-binning path (index_add_)
    pred = pred.clone().requires_grad_(True)
    loss(_gridded_source_view(pred), _gridded_source_view(target.double()), squash=True).backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()

    # patch-wise FFT2D has no single (ky, kx) plane to bin, so PSL must reject it
    if transform == "fft2d":
        with pytest.raises(AssertionError, match="does not support patch-wise FFT2D"):
            PowerSpectrumLoss(
                transform="fft2d",
                x_dim=x_dim,
                y_dim=y_dim,
                patch_size=[3, 4],
            )


def _two_sided_coefficients(spectral_coeffs: torch.Tensor) -> torch.Tensor:
    """Expand stored m >= 0 coefficients to the full m = -l..l spectrum of a real field.

    Input is ``[..., L, M, variables]``, output is ``[..., (truncation + 1)**2, variables]``.
    Coefficients at m < 0 are the complex conjugates of those at m > 0.
    """
    n_wavenumbers = spectral_coeffs.shape[-3]
    coefficients = []
    for total in range(n_wavenumbers):
        for zonal in range(-total, total + 1):
            stored = spectral_coeffs[..., total, abs(zonal), :]
            coefficients.append(stored if zonal >= 0 else stored.conj())
    return torch.stack(coefficients, dim=-2)


def _expected_two_sided_crps(loss: BaseLoss, pred_coeffs: torch.Tensor, target_coeffs: torch.Tensor) -> torch.Tensor:
    crps = loss._kernel_crps(
        einops.rearrange(pred_coeffs, "b t e m v -> b t v m e"),
        einops.rearrange(target_coeffs, "b t 1 m v -> b t v m 1"),
    )
    return crps.sum(dim=-1)[0, 0]


def _expected_two_sided_lsd(_loss: BaseLoss, pred_coeffs: torch.Tensor, target_coeffs: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(torch.float64).eps
    log_diff = torch.log(target_coeffs.abs() ** 2 + eps) - torch.log(pred_coeffs.abs() ** 2 + eps)
    return torch.sqrt((log_diff**2).sum(dim=-2)[0, 0, 0] + eps)


def _expected_two_sided_fcl(_loss: BaseLoss, pred_coeffs: torch.Tensor, target_coeffs: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(torch.float64).eps
    cross = (pred_coeffs * target_coeffs.conj()).real
    denom = torch.sqrt(pred_coeffs.abs() ** 2 * target_coeffs.abs() ** 2 + eps)
    return (1 - torch.clamp(cross / denom, min=-1.0, max=1.0)).sum(dim=-2)[0, 0, 0]


def _expected_two_sided_psl(_loss: BaseLoss, pred_coeffs: torch.Tensor, target_coeffs: torch.Tensor) -> torch.Tensor:
    psd_pred = _per_total_wavenumber_sum(pred_coeffs.abs() ** 2)
    psd_target = _per_total_wavenumber_sum(target_coeffs.abs() ** 2)
    return ((psd_pred - psd_target) ** 2).sum(dim=-2)[0, 0, 0]


def _expected_two_sided_amse(loss: BaseLoss, pred_coeffs: torch.Tensor, target_coeffs: torch.Tensor) -> torch.Tensor:
    psd_pred = _per_total_wavenumber_sum(pred_coeffs.abs() ** 2)
    psd_target = _per_total_wavenumber_sum(target_coeffs.abs() ** 2)
    cross = _per_total_wavenumber_sum((pred_coeffs * target_coeffs.conj()).real)
    amp_pred = torch.sqrt(psd_pred + loss.eps)
    amp_target = torch.sqrt(psd_target + loss.eps)
    coherence = cross / (amp_pred * amp_target + loss.eps)
    amse = (amp_pred - amp_target) ** 2 + 2 * torch.maximum(psd_pred, psd_target) * (1 - coherence)
    return amse.sum(dim=-2)[0, 0, 0]


def _per_total_wavenumber_sum(two_sided: torch.Tensor) -> torch.Tensor:
    """Sum a per-coefficient quantity from ``[..., L**2, variables]`` to ``[..., L, variables]``."""
    n_wavenumbers = round(two_sided.shape[-2] ** 0.5)
    l_index = torch.cat([torch.full((2 * total + 1,), total) for total in range(n_wavenumbers)])
    out_shape = (*two_sided.shape[:-2], n_wavenumbers, two_sided.shape[-1])
    return torch.zeros(out_shape, dtype=two_sided.dtype).index_add_(-2, l_index, two_sided)


@pytest.mark.parametrize(
    "transform_kwargs",
    [
        pytest.param({"transform": "octahedral_sht", "nlat": 8}, id="octahedral"),
        pytest.param({"transform": "regular_sht", "nlat": 8}, id="regular"),
        pytest.param({"transform": "reduced_sht", "grid": "n320"}, id="reduced-n320"),
    ],
)
@pytest.mark.parametrize(
    ("loss_cls", "ensemble_size", "expected_fn"),
    [
        pytest.param(SpectralCRPSLoss, 3, _expected_two_sided_crps, id="crps"),
        pytest.param(LogSpectralDistance, 1, _expected_two_sided_lsd, id="lsd"),
        pytest.param(FourierCorrelationLoss, 1, _expected_two_sided_fcl, id="fcl"),
        pytest.param(PowerSpectrumLoss, 1, _expected_two_sided_psl, id="psl"),
        pytest.param(SpectralAMSELoss, 1, _expected_two_sided_amse, id="amse"),
    ],
)
def test_sht_losses_score_the_two_sided_spectrum(
    loss_cls: type[BaseLoss],
    ensemble_size: int,
    expected_fn: object,
    transform_kwargs: dict[str, object],
) -> None:
    """SHT losses match the same score computed directly on all coefficients m = -l..l."""
    torch.manual_seed(0)
    truncation, nvars = 3, 2
    loss = loss_cls(**transform_kwargs, truncation=truncation)
    n_points = loss.transform._sht.n_grid_points
    pred = torch.randn(1, 1, ensemble_size, n_points, nvars, dtype=torch.float64)
    target = torch.randn(1, 1, 1, n_points, nvars, dtype=torch.float64)

    expected = expected_fn(
        loss,
        _two_sided_coefficients(loss.transform(pred)),
        _two_sided_coefficients(loss.transform(target)),
    )
    actual = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)

    torch.testing.assert_close(actual, expected)


def test_sht_amse_is_proportional_to_mse_for_a_scaled_prediction() -> None:
    """With coherence 1, SHT AMSE is (4 pi)^2 times the area-weighted MSE of the fields."""
    torch.manual_seed(0)
    nlat, truncation = 8, 3
    loss = SpectralAMSELoss(transform="octahedral_sht", nlat=nlat, truncation=truncation)
    inverse = InverseOctahedralSHT(nlat=nlat, truncation=truncation)

    # Band-limited real fields, so the grid quadrature below integrates their square exactly.
    coefficients = torch.randn(1, 1, 1, 2, truncation + 1, truncation + 1, dtype=torch.complex128).tril()
    coefficients[..., 0].imag = 0
    target = inverse(coefficients).movedim(-2, -1)
    pred = 0.5 * target

    _, latitude_weights = latitude_quadrature(nlat, "legendre-gauss")
    area_weights = torch.cat(
        [
            torch.full((n_lon,), weight * 2 * math.pi / n_lon, dtype=torch.float64)
            for weight, n_lon in zip(latitude_weights, loss.transform.lons_per_lat, strict=True)
        ],
    ) / (4 * math.pi)
    expected = (4 * math.pi) ** 2 * (area_weights[:, None] * (pred - target)[0, 0, 0] ** 2).sum(dim=0)

    out = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)

    torch.testing.assert_close(out, expected, rtol=1e-6, atol=0)


def test_sht_fourier_correlation_is_zero_for_a_perfect_prediction() -> None:
    """Unused entries with m > l must not add to the Fourier correlation loss."""
    torch.manual_seed(0)
    nlat = 8
    loss = FourierCorrelationLoss(transform="octahedral_sht", nlat=nlat)
    target = torch.randn(1, 1, 1, _octahedral_expected_points(nlat), 2, dtype=torch.float64)

    out = loss(_gridded_source_view(target.clone()), _gridded_source_view(target), squash=False)

    torch.testing.assert_close(out, torch.zeros_like(out), atol=1e-10, rtol=0)


@pytest.mark.parametrize("transform", ["fft2d", "dct2d"])
def test_spectral_crps_cartesian_transform(transform: str) -> None:
    bs, ens, nvars = 2, 5, 3
    x_dim, y_dim = 8, 6
    grid = x_dim * y_dim

    pred = torch.randn(bs, 1, ens, grid, nvars)
    target = torch.randn(bs, 1, 1, grid, nvars)

    loss = _make_loss(
        "anemoi.training.losses.spectral.SpectralCRPSLoss",
        transform=transform,
        x_dim=x_dim,
        y_dim=y_dim,
    )

    _assert_variable_and_scalar_shapes(loss, pred, target, nvars=nvars)


@pytest.mark.parametrize("coefficient_magnitude", [True, False])
def test_spectral_crps_scores_the_selected_coefficient_values(
    coefficient_magnitude: bool,
    mocker: MockerFixture,
) -> None:
    pred_spec = torch.tensor(
        [[[[[1.0 + 2.0j], [-2.0 + 1.0j]], [[-1.0 - 1.0j], [3.0 + 4.0j]], [[2.0 - 2.0j], [1.0j]]]]],
        dtype=torch.complex128,
    )
    target_spec = torch.tensor(
        [[[[[1.0 - 1.0j], [2.0 + 2.0j]]]]],
        dtype=torch.complex128,
    )
    loss = SpectralCRPSLoss(
        transform="fft2d",
        x_dim=1,
        y_dim=1,
        alpha=0.7,
        coefficient_magnitude=coefficient_magnitude,
    )
    mocker.patch.object(loss, "_to_spectral_flat", side_effect=[pred_spec, target_spec])

    pred_for_score = torch.abs(pred_spec) if coefficient_magnitude else pred_spec
    target_for_score = torch.abs(target_spec) if coefficient_magnitude else target_spec
    expected = loss._kernel_crps(
        einops.rearrange(pred_for_score, "b t e m v -> b t v m e"),
        einops.rearrange(target_for_score, "b t 1 m v -> b t v m 1"),
    ).sum(dim=-1)[0, 0]
    actual = loss(
        _gridded_source_view(torch.empty(1, 1, 3, 1, 1, dtype=torch.float64)),
        _gridded_source_view(torch.empty(1, 1, 1, 1, 1, dtype=torch.float64)),
        squash=False,
    )

    torch.testing.assert_close(actual, expected)


def test_spectral_crps_coefficient_magnitude_has_finite_zero_gradient() -> None:
    pred = torch.zeros(1, 1, 3, 4, 2, dtype=torch.float64, requires_grad=True)
    target = torch.zeros(1, 1, 1, 4, 2, dtype=torch.float64)
    loss = SpectralCRPSLoss(
        transform="fft2d",
        x_dim=2,
        y_dim=2,
        coefficient_magnitude=True,
    )

    score = loss(_gridded_source_view(pred), _gridded_source_view(target))
    score.backward()

    assert torch.isfinite(score)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_spectral_crps_factory_sets_coefficient_magnitude() -> None:
    loss = _make_loss(
        "anemoi.training.losses.SpectralCRPSLoss",
        transform="fft2d",
        x_dim=2,
        y_dim=2,
        coefficient_magnitude=True,
    )

    assert isinstance(loss, SpectralCRPSLoss)
    assert loss.coefficient_magnitude is True


def test_spectral_crps_fft2d_projection(mocker: MockerFixture) -> None:
    from scipy.sparse import eye

    bs, ens, nvars = 2, 5, 3
    x_dim, y_dim = 8, 6
    grid = x_dim * y_dim

    pred = torch.randn(bs, 1, ens, grid, nvars)
    target = torch.randn(bs, 1, 1, grid, nvars)

    sparse_mat = eye(grid, format="csr")
    mocker.patch("anemoi.models.layers.graph_provider.load_npz", return_value=sparse_mat)

    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.spectral.SpectralCRPSLoss",
                "transform": "fft2d",
                "x_dim": x_dim,
                "y_dim": y_dim,
                "projection_config": {"matrix_path": "/path/to/projection_matrix.npz"},
                "scalers": [],
            },
        ),
    )

    out = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    assert out.shape == (nvars,), "fft2d: per-variable CRPS expected"
    out_total = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=True)
    assert out_total.numel() == 1, "fft2d: scalar CRPS expected"


def test_spectral_loss_projection_actually_applied(mocker: MockerFixture) -> None:
    """Projection must be applied: a non-square matrix (n_src→n_dst) is used, FFT2D.

    FFT2D is configured for n_dst. If projection is skipped the reshape raises EinopsError.
    """
    from scipy.sparse import csr_matrix

    n_src, x_dim, y_dim = 12, 4, 2  # 12 input nodes, project down to 8
    n_dst = x_dim * y_dim
    bs, nvars = 1, 2

    # Simple non-square projection: first n_dst rows of identity (drop last 4 nodes)
    proj = csr_matrix(np.eye(n_dst, n_src, dtype=np.float32))
    mocker.patch("anemoi.models.layers.graph_provider.load_npz", return_value=proj)

    loss = LogSpectralDistance(
        transform="fft2d",
        x_dim=x_dim,
        y_dim=y_dim,
        projection_config={"matrix_path": "/fake/path.npz"},
    )

    pred = torch.randn(bs, 1, 1, n_src, nvars)
    target = torch.randn(bs, 1, 1, n_src, nvars)
    result = loss(_gridded_source_view(pred), _gridded_source_view(target))
    assert result.numel() == 1


@pytest.mark.parametrize(
    "subgrid",
    [
        (0, 8),
        "output_mask",
    ],
)
def test_spectral_loss_subgrid_actually_applied(subgrid: str | tuple) -> None:
    """Subgrid must be applied: input has 2x the expected nodes, slice selects half.

    If subgrid is skipped FFT2D fails to reshape the oversized spatial dimension.
    """
    x_dim, y_dim = 4, 2  # FFT2D expects 8 nodes
    n_total = 16  # input has 16 nodes; slice=(0, 8) should reduce to 8
    bs, nvars = 1, 2
    loss_cfg = {
        "transform": "fft2d",
        "x_dim": x_dim,
        "y_dim": y_dim,
        "subgrid": subgrid,
    }

    output_mask = SimpleNamespace(as_tuple=lambda: (0, 8))

    loss = _make_loss("anemoi.training.losses.spectral.LogSpectralDistance", output_mask=output_mask, **loss_cfg)

    pred = torch.randn(bs, 1, 1, n_total, nvars)
    target = torch.randn(bs, 1, 1, n_total, nvars)
    result = loss(_gridded_source_view(pred), _gridded_source_view(target))
    assert result.numel() == 1


def test_build_loss_configs_resolves_spectral_subgrid_through_module() -> None:
    """``subgrid: output_mask`` must be resolved.

    Test if this is indeed the case when a combined+spectral loss config
    is processed through the training module's own config path.
    """
    training_loss = OmegaConf.create(
        {
            "datasets": {
                "data": {
                    "_target_": "anemoi.training.losses.combined.CombinedLoss",
                    "loss_weights": [0.5, 0.5],
                    "ignore_nans": False,
                    "losses": [
                        {
                            "_target_": "anemoi.training.losses.MSELoss",
                            "scalers": ["node_weights"],
                        },
                        {
                            "_target_": "anemoi.training.losses.FourierCorrelationLoss",
                            "transform": "fft2d",
                            "x_dim": 4,
                            "y_dim": 2,
                            "subgrid": "output_mask",
                        },
                    ],
                },
            },
        },
    )

    mask_tuple = (0, 8)
    mock_self = SimpleNamespace(
        config=OmegaConf.create({"training": {"training_loss": training_loss}}),
        output_mask={"data": SimpleNamespace(as_tuple=lambda: mask_tuple)},
    )

    loss_configs = BaseTrainingModule._build_loss_configs(mock_self)

    sub_losses = loss_configs["data"]["losses"]

    assert tuple(sub_losses[1]["subgrid"]) == mask_tuple
    assert "subgrid" not in sub_losses[0]


def test_spectral_loss_projection_wrong_output_size_raises(mocker: MockerFixture) -> None:
    """Projection that outputs wrong node count should raise on FFT2D reshape."""
    from scipy.sparse import csr_matrix

    n_src, x_dim, y_dim = 12, 4, 2  # FFT2D expects 8 nodes
    n_wrong = 10  # projection outputs 10 nodes, not 8
    proj = csr_matrix(np.eye(n_wrong, n_src, dtype=np.float32))
    mocker.patch("anemoi.models.layers.graph_provider.load_npz", return_value=proj)

    loss = LogSpectralDistance(
        transform="fft2d",
        x_dim=x_dim,
        y_dim=y_dim,
        projection_config={"matrix_path": "/fake/path.npz"},
    )
    pred = torch.randn(1, 1, 1, n_src, 2)
    target = torch.randn(1, 1, 1, n_src, 2)
    with pytest.raises(einops.EinopsError):
        loss(_gridded_source_view(pred), _gridded_source_view(target))


def test_spectral_loss_subgrid_out_of_bounds_raises() -> None:
    """Subgrid that requests more nodes than available should raise."""
    x_dim, y_dim = 4, 2  # expects 8 nodes
    n_total = 6  # fewer nodes than slice end requests

    loss = LogSpectralDistance(
        transform="fft2d",
        x_dim=x_dim,
        y_dim=y_dim,
        subgrid=(0, 8),  # requests 8 nodes but only 6 exist
    )
    pred = torch.randn(1, 1, 1, n_total, 2)
    target = torch.randn(1, 1, 1, n_total, 2)

    with pytest.raises(einops.EinopsError):
        loss(_gridded_source_view(pred), _gridded_source_view(target))


def test_spectral_loss_ambiguous_projection_config_raises() -> None:
    """Specifying both matrix_path and edges_name in projection_config should raise."""
    with pytest.raises(ValueError, match="at most one of"):
        LogSpectralDistance(
            transform="fft2d",
            x_dim=4,
            y_dim=2,
            projection_config={
                "matrix_path": "/fake/path.npz",
                "edges_name": ("data", "to", "target"),
            },
        )


def test_spectral_crps_projection_applies_subgrid_before_projection(mocker: MockerFixture) -> None:
    from scipy.sparse import eye

    bs, ens, nvars = 2, 5, 3
    x_dim, y_dim = 8, 6
    projected_grid = x_dim * y_dim
    source_grid = projected_grid * 2

    pred = torch.randn(bs, 1, ens, source_grid, nvars)
    target = torch.randn(bs, 1, 1, source_grid, nvars)

    mocker.patch("anemoi.models.layers.graph_provider.load_npz", return_value=eye(projected_grid, format="csr"))

    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.spectral.SpectralCRPSLoss",
                "transform": "fft2d",
                "x_dim": x_dim,
                "y_dim": y_dim,
                "subgrid": (0, projected_grid),
                "projection_config": {"matrix_path": "/path/to/projection_matrix.npz"},
                "scalers": [],
            },
        ),
    )

    out = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    assert out.shape == (nvars,)


def test_spectral_crps_projection_from_graph_config() -> None:
    from torch_geometric.data import HeteroData

    bs, ens, nvars = 2, 5, 3
    x_dim, y_dim = 2, 2
    grid = x_dim * y_dim

    graph = HeteroData()
    graph["data"].x = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.017453292],
            [0.017453292, 0.0],
            [0.017453292, 0.017453292],
        ],
        dtype=torch.float32,
    )
    graph["data"].num_nodes = grid

    pred = torch.randn(bs, 1, ens, grid, nvars)
    target = torch.randn(bs, 1, 1, grid, nvars)

    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.spectral.SpectralCRPSLoss",
                "transform": "fft2d",
                "x_dim": x_dim,
                "y_dim": y_dim,
                "projection_config": {
                    "node_builder": {
                        "_target_": "anemoi.graphs.nodes.LatLonNodes",
                        "latitudes": [0.0, 0.0, 1.0, 1.0],
                        "longitudes": [0.0, 1.0, 0.0, 1.0],
                    },
                    "num_nearest_neighbours": 3,
                    "sigma": 0.01,
                    "row_normalize": False,
                },
                "scalers": [],
            },
        ),
        graph_data=graph,
        data_node_name="data",
    )

    out = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    assert out.shape == (nvars,)

    # Target-grid mode applies the Gaussian (sigma-weighted) KNN weights by default; a
    # uniform fallback (the regression) would make every non-zero edge weight identical.
    weights = loss.projection_provider.get_edges().to_dense()
    assert weights[weights != 0].std() > 1e-6


def test_spectral_crps_projection_from_existing_edges() -> None:
    from torch_geometric.data import HeteroData

    bs, ens, nvars = 2, 5, 3
    x_dim, y_dim = 2, 2
    grid = x_dim * y_dim
    edges_name = ("data", "to", "projection")

    graph = HeteroData()
    graph["data"].num_nodes = grid
    graph["projection"].num_nodes = grid
    graph[edges_name].edge_index = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]],
        dtype=torch.long,
    )
    graph[edges_name].gauss_weight = torch.ones(grid)

    pred = torch.randn(bs, 1, ens, grid, nvars)
    target = torch.randn(bs, 1, 1, grid, nvars)

    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.spectral.SpectralCRPSLoss",
                "transform": "fft2d",
                "x_dim": x_dim,
                "y_dim": y_dim,
                "projection_config": {
                    "edges_name": edges_name,
                    "edge_weight_attribute": "gauss_weight",
                },
                "scalers": [],
            },
        ),
        graph_data=graph,
        data_node_name="data",
    )

    out = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    assert out.shape == (nvars,)


@pytest.mark.parametrize(
    ("transform", "transform_kwargs"),
    [
        pytest.param("regular_sht", {"nlat": 8, "nlon": 12}, id="regular-gaussian"),
        pytest.param(
            "regular_sht",
            {"nlat": 8, "nlon": 12, "latitude_grid": "equiangular-poles"},
            id="regular-equiangular-poles",
        ),
        pytest.param("octahedral_sht", {"nlat": 8}, id="octahedral"),
        pytest.param("reduced_sht", {"grid": "n320", "truncation": 3}, id="reduced"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_spectral_crps_sht_transforms(
    transform: str,
    transform_kwargs: dict[str, object],
    mocker: MockerFixture,
    dtype: torch.dtype,
) -> None:
    ring_sizes = [20, 24, 28, 32, 32, 28, 24, 20]
    if transform == "regular_sht":
        ring_sizes = [transform_kwargs["nlon"]] * transform_kwargs["nlat"]
    if transform == "reduced_sht":
        # Use a small reduced grid while exercising the real ReducedSHT transform.
        latitudes = np.repeat(np.arange(len(ring_sizes)), ring_sizes)
        mocker.patch("anemoi.transform.grids.named.lookup", return_value={"latitudes": latitudes})

    nvars = 2
    pred = torch.randn(2, 1, 4, sum(ring_sizes), nvars, dtype=dtype, requires_grad=True)
    target = torch.randn(2, 1, 1, sum(ring_sizes), nvars, dtype=dtype)
    loss = _make_loss(
        "anemoi.training.losses.spectral.SpectralCRPSLoss",
        transform=transform,
        **transform_kwargs,
    )

    per_variable = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    assert per_variable.shape == (nvars,)
    assert torch.isfinite(per_variable).all()

    scalar = loss(_gridded_source_view(pred), _gridded_source_view(target), squash=True)
    assert scalar.numel() == 1
    assert torch.isfinite(scalar).all()
    scalar.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_mse_ignore_nans() -> None:
    """MSELoss should ignore NaNs with ignore_nans=True."""
    pred = torch.randn(3, 4, 5, 6, 7)
    pred.requires_grad_()
    target = torch.randn(3, 4, 5, 6, 7)
    target[..., 0, 0] = torch.nan

    loss = MSELoss(ignore_nans=True)

    out = loss(_gridded_source_view(pred), _gridded_source_view(target))
    assert torch.isfinite(out).all(), "Expected finite loss with ignore_nans=True"

    (grad,) = torch.autograd.grad(out, pred, retain_graph=True)
    assert torch.isfinite(grad).all(), "Expected finite gradients"


def test_mse_nans() -> None:
    """MSELoss should propagate NaNs with ignore_nans=False."""
    pred = torch.randn(3, 4, 5, 6, 7)
    pred.requires_grad_()
    target = torch.randn(3, 4, 5, 6, 7)
    target[..., 0, 0] = torch.nan

    loss = MSELoss(ignore_nans=False)

    out = loss(_gridded_source_view(pred), _gridded_source_view(target))
    assert torch.isnan(out).any(), "Expected nan loss with ignore_nans=False"


@pytest.mark.parametrize("squash", [True, False])
def test_rmse_zero_error_has_finite_zero_gradients(squash: bool) -> None:
    """RMSELoss should have finite zero gradients when predictions match targets."""
    pred = torch.ones((1, 1, 1, 4, 2), dtype=torch.float64, requires_grad=True)
    target = torch.ones((1, 1, 1, 4, 2), dtype=torch.float64)

    loss = RMSELoss()(_gridded_source_view(pred), _gridded_source_view(target), squash=squash)
    loss.sum().backward()

    torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert pred.grad is not None
    torch.testing.assert_close(pred.grad, torch.zeros_like(pred))


def test_rmse_unsquashed_zero_and_nonzero_variable_gradients() -> None:
    """A zero-error variable must not poison gradients of other variables in RMSELoss."""
    pred = torch.tensor(
        [[[[[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    target = torch.ones_like(pred)

    loss = RMSELoss()(_gridded_source_view(pred), _gridded_source_view(target), squash=False)
    loss.sum().backward()

    torch.testing.assert_close(loss, torch.tensor([0.0, 2.0], dtype=torch.float64))
    assert pred.grad is not None
    expected_grad = torch.zeros_like(pred)
    expected_grad[..., 1] = 0.5
    torch.testing.assert_close(pred.grad, expected_grad)


def test_rmse_nans() -> None:
    """RMSELoss should propagate NaNs with ignore_nans=False."""
    pred = torch.randn(1, 1, 1, 4, 2)
    target = torch.randn(1, 1, 1, 4, 2)
    target[..., 0, 0] = torch.nan

    out = RMSELoss(ignore_nans=False)(_gridded_source_view(pred), _gridded_source_view(target))
    assert torch.isnan(out).any(), "Expected nan loss with ignore_nans=False"


@pytest.mark.parametrize("subgrid", [None, (0, 12)])
def test_regular_sht_loss_schema_and_subgrid(subgrid: tuple[int, int] | None) -> None:
    from anemoi.training.schemas.training import SpectralLossSchema

    config = {
        "_target_": "anemoi.training.losses.SpectralCRPSLoss",
        "scalers": [],
        "transform": "regular_sht",
        "nlat": 8,
        "nlon": 12,
        "latitude_grid": "equiangular-poles",
        "subgrid": subgrid,
    }
    if subgrid is None:
        schema = SpectralLossSchema.model_validate(config)
        assert schema.model_dump()["latitude_grid"] == "equiangular-poles"
        assert schema.model_dump()["nlon"] == 12
    else:
        with pytest.raises(ValueError, match="require the full grid"):
            SpectralLossSchema.model_validate(config)
        with pytest.raises(ValueError, match="require the full grid"):
            SpectralCRPSLoss(transform="regular_sht", nlat=8, nlon=12, subgrid=subgrid)
