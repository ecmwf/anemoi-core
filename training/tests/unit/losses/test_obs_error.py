# (C) Copyright 2026- Anemoi contributors.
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
from omegaconf import DictConfig

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import CRPS
from anemoi.training.losses import ObsErrorPerturbedLoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.obs_error import resolve_obs_error_std
from anemoi.training.utils.enums import TensorDim

NAMES = ["lsm", "z_500", "t_500", "t_850", "u_850", "2t"]
N2I = {n: i for i, n in enumerate(reversed(NAMES))}  # scrambled data order
NORM_MUL = torch.tensor([0.5 if n.startswith("t_") else 0.1 if n == "2t" else 1.0 for n in reversed(NAMES)])


def _indices() -> IndexCollection:
    return IndexCollection(DictConfig({"forcing": ["lsm"], "diagnostic": []}), N2I)


class RecordingLoss(BaseLoss):
    def __init__(self) -> None:
        super().__init__()
        self.pred = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor, squash: bool = True, **kwargs) -> torch.Tensor:
        del target, squash, kwargs
        self.pred = pred
        return pred.sum()


def _wrapper(**kwargs) -> tuple[ObsErrorPerturbedLoss, IndexCollection]:
    di = _indices()
    loss = ObsErrorPerturbedLoss(
        RecordingLoss(),
        data_indices=di,
        obs_error_std=kwargs.pop("obs_error_std", {"t_*": 2.0, "2t": 3.0, "t_850": 4.0}),
        normalizer=SimpleNamespace(_norm_mul=NORM_MUL),
        **kwargs,
    )
    return loss, di


def test_exact_name_beats_pattern() -> None:
    std = resolve_obs_error_std(["t_500", "t_850", "u_850", "2t"], {"t_*": 2.0, "t_850": 4.0, "u_*": 0.0})
    assert std == {"t_500": 2.0, "t_850": 4.0}


def test_noise_has_the_normalised_obs_error_std_in_training_only() -> None:
    loss, di = _wrapper(scale=0.5)
    out = di.model.output.name_to_index
    torch.manual_seed(0)
    pred = torch.zeros((2, 1, 8, 2000, len(out)))
    loss.train()
    loss(pred, torch.zeros(1))
    std = loss.loss.pred.std(dim=(0, 1, 2, 3))
    expected = {"t_500": 0.5 * 2.0 * 0.5, "t_850": 0.5 * 4.0 * 0.5, "2t": 0.5 * 3.0 * 0.1, "z_500": 0.0, "u_850": 0.0}
    for name, value in expected.items():
        assert float(std[out[name]]) == pytest.approx(value, rel=0.03, abs=1e-6)
    loss.eval()
    loss(pred, torch.zeros(1))
    assert torch.equal(loss.loss.pred, pred)


def test_members_get_independent_noise_and_gradients_pass() -> None:
    loss, di = _wrapper()
    pred = torch.zeros((1, 1, 4, 50, len(di.model.output.full)), requires_grad=True)
    loss.train()
    loss(pred, torch.zeros(1)).backward()
    seen = loss.loss.pred
    t = di.model.output.name_to_index["t_500"]
    assert not torch.allclose(seen[0, 0, 0, :, t], seen[0, 0, 1, :, t])
    assert torch.equal(pred.grad, torch.ones_like(pred))


def test_built_by_factory_around_crps() -> None:
    di = _indices()
    config = DictConfig(
        {
            "_target_": "anemoi.training.losses.ObsErrorPerturbedLoss",
            "obs_error_std": {"t_*": 1.0},
            "loss_fn": {"_target_": "anemoi.training.losses.CRPS", "scalers": ["node_weights"], "ignore_nans": True},
        },
    )
    scalers = {"node_weights": ((TensorDim.GRID.value,), torch.full((4,), 0.25))}
    loss = get_loss_function(config, scalers=scalers, data_indices=di, normalizer=SimpleNamespace(_norm_mul=NORM_MUL))
    assert isinstance(loss, ObsErrorPerturbedLoss)
    assert [type(leaf) for leaf in loss.iter_leaf_losses()] == [CRPS]  # inside the variable mapper
    pred = torch.zeros((1, 1, 2, 4, len(di.model.output.full)))
    target = torch.zeros((1, 1, 1, 4, len(N2I)))
    loss.eval()
    assert float(loss(pred, target, pred_layout="model_output", target_layout="data_full")) == pytest.approx(0.0)


def test_needs_a_normaliser_and_a_match() -> None:
    di = _indices()
    with pytest.raises(ValueError, match="normaliser"):
        ObsErrorPerturbedLoss(RecordingLoss(), data_indices=di, obs_error_std={"t_*": 1.0})
    with pytest.raises(ValueError, match="matches no model output"):
        ObsErrorPerturbedLoss(
            RecordingLoss(),
            data_indices=di,
            obs_error_std={"q_*": 1.0},
            normalizer=SimpleNamespace(_norm_mul=NORM_MUL),
        )
