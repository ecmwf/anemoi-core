# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data.sources import TabularSource
from anemoi.training.losses.scaler_tensor import LossScaler
from anemoi.training.schemas.training import BaseTrainingSchema
from anemoi.training.schemas.training import LossGradientScalingSchema
from anemoi.training.train.methods.base import BaseTrainingModule

GRIDDED = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
TABULAR = TensorLayout(ensemble=0, grid=1, variables=2)
NORM_DIMS = (2, 3)  # ensemble, grid


def _gridded(values: torch.Tensor) -> GriddedSource:
    return GriddedSource(
        name="data",
        values=values,
        variables=[f"v{i}" for i in range(values.shape[-1])],
        statistics={},
        coordinates=torch.zeros(values.shape[3], 2),
        layout=GRIDDED,
    )


def _tabular(samples: list[torch.Tensor]) -> TabularSource:
    return TabularSource(
        name="obs",
        values=samples,
        variables=[f"v{i}" for i in range(samples[0].shape[-1])],
        statistics={},
        coordinates=[torch.zeros(sample.shape[1], 2) for sample in samples],
        layout=TABULAR,
        boundaries=[(slice(0, sample.shape[1]),) for sample in samples],
        timedeltas=[torch.zeros(sample.shape[1]) for sample in samples],
    )


def scaled_grad(grad: torch.Tensor, scaler: LossScaler | None = None, group: object = None) -> torch.Tensor:
    x = torch.zeros(grad.shape, dtype=grad.dtype, requires_grad=True)
    out = (scaler or LossScaler())(_gridded(x), group=group)
    out.values.backward(grad)
    return x.grad


def var_norms(grad: torch.Tensor) -> torch.Tensor:
    return grad.float().square().sum(dim=NORM_DIMS).sqrt()


@pytest.fixture
def grad() -> torch.Tensor:
    torch.manual_seed(0)
    # (batch, time, ens, grid, var), with very different scales per variable
    return torch.randn(2, 3, 4, 50, 6) * torch.logspace(-6, 0, 6)


def test_forward_is_identity(grad: torch.Tensor) -> None:
    x = torch.randn_like(grad)
    assert torch.equal(LossScaler()(_gridded(x)).values, x)


def test_equalises_variable_norms(grad: torch.Tensor) -> None:
    norms = var_norms(scaled_grad(grad))
    torch.testing.assert_close(norms, norms[..., :1].expand_as(norms))


@pytest.mark.parametrize("alpha", [1e-8, 1.0, 1e6])
def test_positively_homogeneous(grad: torch.Tensor, alpha: float) -> None:
    torch.testing.assert_close(scaled_grad(alpha * grad), alpha * scaled_grad(grad))


def test_zero_gradient_variable_is_inactive(grad: torch.Tensor) -> None:
    grad = grad.clone()
    grad[..., 3] = 0.0
    out = scaled_grad(grad)
    assert torch.isfinite(out).all()
    assert (out[..., 3] == 0).all()
    keep = [0, 1, 2, 4, 5]
    torch.testing.assert_close(out[..., keep], scaled_grad(grad[..., keep].contiguous()))


def test_all_zero_row_stays_zero(grad: torch.Tensor) -> None:
    grad = grad.clone()
    grad[0, 1] = 0.0
    out = scaled_grad(grad)
    assert torch.isfinite(out).all()
    assert (out[0, 1] == 0).all()


def test_power_zero_is_identity(grad: torch.Tensor) -> None:
    torch.testing.assert_close(scaled_grad(grad, LossScaler(power=0.0)), grad)


def test_max_gain_bounds_weight_ratio(grad: torch.Tensor) -> None:
    out = scaled_grad(grad, LossScaler(max_gain=10.0))
    weight = var_norms(out) / var_norms(grad)
    ratio = weight.amax(dim=-1) / weight.amin(dim=-1)
    assert (ratio <= 10.0 * (1 + 1e-5)).all()
    assert (ratio >= 10.0 * (1 - 1e-5)).all()  # the 1e6 spread in the fixture saturates the cap


def test_bf16_gradient(grad: torch.Tensor) -> None:
    out = scaled_grad(grad.bfloat16())
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), scaled_grad(grad.bfloat16().float()), rtol=1e-2, atol=1e-3)


def test_weights_shared_across_ensemble(grad: torch.Tensor) -> None:
    ratio = scaled_grad(grad) / grad
    torch.testing.assert_close(ratio, ratio[:, :, :1, :1].expand_as(ratio))


def test_sharded_grid_matches_full_grid(grad: torch.Tensor, monkeypatch: pytest.MonkeyPatch) -> None:
    shards = grad[..., :20, :].contiguous(), grad[..., 20:, :].contiguous()
    full = scaled_grad(grad)
    shard_group = object()

    def fake_world_size(group: object) -> int:
        assert group is shard_group
        return 2

    monkeypatch.setattr(torch.distributed, "get_world_size", fake_world_size)
    for rank, shard in enumerate(shards):
        other = shards[1 - rank]

        def fake_all_reduce(tensor: torch.Tensor, group: object, other: torch.Tensor = other) -> None:
            assert group is shard_group
            tensor += other.float().square().sum(dim=NORM_DIMS, keepdim=True)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        expected = full[..., :20, :] if rank == 0 else full[..., 20:, :]
        torch.testing.assert_close(scaled_grad(shard, group=shard_group), expected)


def test_tabular_samples_are_scaled_separately() -> None:
    torch.manual_seed(0)
    samples = [torch.zeros(2, n, 3, requires_grad=True) for n in (5, 9)]
    grads = [torch.randn(2, n, 3) * torch.tensor([1e-4, 1.0, 1e2]) for n in (5, 9)]
    out = LossScaler()(_tabular(samples))
    torch.autograd.backward(out.values, grads)
    for sample, grad in zip(samples, grads, strict=True):
        norms = sample.grad.square().sum(dim=(0, 1)).sqrt()  # over members and rows
        torch.testing.assert_close(norms, norms[:1].expand_as(norms))
        # a sample is scaled like the same tensor in a one-row gridded source
        torch.testing.assert_close(sample.grad, scaled_grad(grad[None, None])[0, 0])


def test_scaler_has_no_state() -> None:
    assert LossScaler(power=0.5, max_gain=100.0).state_dict() == {}


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (None, None),
        (False, None),
        (True, (1.0, None)),
        (LossGradientScalingSchema(), None),
        (LossGradientScalingSchema(enabled=True, power=0.5, max_gain=100.0), (0.5, 100.0)),
        (OmegaConf.create({"enabled": True, "max_gain": 10.0}), (1.0, 10.0)),
        (OmegaConf.create({"enabled": False}), None),
    ],
)
def test_from_config(config: object, expected: tuple[float, float | None] | None) -> None:
    scaler = LossScaler.from_config(config)
    if expected is None:
        assert scaler is None
    else:
        assert (scaler.power, scaler.max_gain) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (False, LossGradientScalingSchema()),
        (True, LossGradientScalingSchema(enabled=True)),
        (
            {"enabled": True, "power": 0.5, "max_gain": 100},
            LossGradientScalingSchema(enabled=True, power=0.5, max_gain=100),
        ),
    ],
)
def test_schema_accepts_legacy_bool(value: object, expected: LossGradientScalingSchema) -> None:
    coerced = BaseTrainingSchema.coerce_loss_gradient_scaling(value)
    assert LossGradientScalingSchema.model_validate(coerced) == expected


def test_schema_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="greater than or equal"):
        LossGradientScalingSchema(enabled=True, max_gain=0.5)
    with pytest.raises(ValueError, match="greater than or equal"):
        LossGradientScalingSchema(enabled=True, power=-1.0)


class GroupSpy(LossScaler):
    def __init__(self) -> None:
        super().__init__()
        self.groups = []

    def forward(self, x: object, group: object = None) -> object:
        self.groups.append(group)
        return x


def _module(scaler: torch.nn.Module | None, model_comm_group: object = None) -> SimpleNamespace:
    return SimpleNamespace(loss_gradient_scaler=scaler, model_comm_group=model_comm_group)


@pytest.mark.parametrize("enabled", [False, True])
def test_training_module_scales_the_prediction(enabled: bool) -> None:
    torch.manual_seed(0)
    module = _module(LossScaler() if enabled else None)
    pred = torch.randn(1, 1, 1, 30, 4, requires_grad=True)
    scaled = BaseTrainingModule._scale_loss_gradient(module, _gridded(pred), grid_shard_slice=None)
    (scaled.values.square() * torch.tensor([1.0, 3.0, 10.0, 1.0])).sum().backward()
    norms = var_norms(pred.grad)[0, 0]
    assert torch.allclose(norms, norms[:1].expand_as(norms)) == enabled


def test_training_module_skips_predictions_without_gradient() -> None:
    spy = GroupSpy()
    BaseTrainingModule._scale_loss_gradient(_module(spy), _gridded(torch.zeros(1, 1, 1, 3, 2)), grid_shard_slice=None)
    assert spy.groups == []


@pytest.mark.parametrize("sharded", [False, True])
def test_training_module_passes_group_only_when_sharded(sharded: bool) -> None:
    group = object()
    spy = GroupSpy()
    pred = _gridded(torch.randn(1, 1, 1, 30, 4, requires_grad=True))
    BaseTrainingModule._scale_loss_gradient(
        _module(spy, model_comm_group=group),
        pred,
        grid_shard_slice=slice(0, 30) if sharded else None,
    )
    assert spy.groups == [group if sharded else None]
