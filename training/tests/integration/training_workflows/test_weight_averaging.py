# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Check EMA during GraphTransformer training and validation."""

from typing import Any

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, open_dict

from anemoi.training.train.train import AnemoiTrainer
from anemoi.utils.testing import GetTestArchive, skip_if_offline

DECAY = 0.9


def _layout(module: torch.nn.Module) -> tuple[list, list]:
    """List parameter and buffer names, shapes, and dtypes in module order."""
    parameters = [(name, tensor.shape, tensor.dtype) for name, tensor in module.named_parameters()]
    buffers = [(name, tensor.shape, tensor.dtype) for name, tensor in module.named_buffers()]
    return parameters, buffers


def _copy_parameters(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in module.named_parameters()}


def _assert_parameters_equal(module: torch.nn.Module, expected: dict[str, torch.Tensor], what: str) -> None:
    for name, tensor in module.named_parameters():
        assert torch.equal(tensor, expected[name]), f"{what}: parameter {name} differs"


class _CheckAveraging(pl.Callback):
    """Check each EMA update and the weight swap around validation.

    Register this callback after weight averaging so the checks see the result of each update and swap.
    """

    def __init__(self, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.validations = 0
        self.training: dict[str, torch.Tensor] = {}
        self.averaged: dict[str, torch.Tensor] = {}

    @staticmethod
    def _averaged_model(trainer: pl.Trainer) -> Any:
        (callback,) = [cb for cb in trainer.callbacks if isinstance(cb, pl.callbacks.WeightAveraging)]
        return callback._average_model

    def on_train_batch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule, *args: Any) -> None:
        del pl_module, args
        averaged = self._averaged_model(trainer)
        self._before_update = _copy_parameters(averaged.module)
        self._first_update = int(averaged.n_averaged) == 0

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, *args: Any) -> None:
        del args
        averaged = self._averaged_model(trainer).module

        # Lightning pairs tensors by position, so both models must list them in the same order.
        assert _layout(averaged) == _layout(pl_module), "averaged and live model list different tensors"

        live = dict(pl_module.named_parameters())
        with torch.no_grad():
            for name, tensor in averaged.named_parameters():
                if self._first_update:
                    expected = live[name]
                else:
                    expected = self.decay * self._before_update[name] + (1 - self.decay) * live[name]
                torch.testing.assert_close(tensor, expected, msg=f"parameter {name} is not the moving average")

        # Buffers such as graph edge indices should match the live model exactly.
        for (name, tensor), (_, live_tensor) in zip(averaged.named_buffers(), pl_module.named_buffers(), strict=True):
            assert torch.equal(tensor, live_tensor), f"buffer {name} differs from the live model"

        self.updates += 1
        self.training = _copy_parameters(pl_module)
        self.averaged = _copy_parameters(averaged)

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        # Validation uses the averaged weights and keeps the training weights in the averaged model.
        _assert_parameters_equal(pl_module, self.averaged, "live model during validation")
        _assert_parameters_equal(
            self._averaged_model(trainer).module,
            self.training,
            "averaged model during validation",
        )

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        averaged = self._averaged_model(trainer).module
        _assert_parameters_equal(pl_module, self.training, "live model after validation")
        _assert_parameters_equal(averaged, self.averaged, "averaged model after validation")
        self.validations += 1


@skip_if_offline
@pytest.mark.slow
def test_ema_averages_every_parameter_of_a_real_model(
    global_graphtransformer_base_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
) -> None:
    """Check that EMA updates every parameter and copies every buffer at each training step.

    The test also checks that validation swaps the training and averaged weights, then restores both exactly.
    """
    cfg, urls = global_graphtransformer_base_config
    for url in urls:
        get_test_archive(url)
    cfg.dataloader.limit_batches.validation = 1
    with open_dict(cfg):
        cfg.training.weight_averaging = {
            "_target_": "anemoi.training.diagnostics.callbacks.weight_averaging.EMAWeightAveraging",
            "decay": DECAY,
        }

    trainer = AnemoiTrainer(cfg)
    check = _CheckAveraging(DECAY)
    trainer.callbacks.append(check)
    trainer.train()

    total_steps = int(cfg.training.max_epochs * cfg.dataloader.limit_batches.training)
    assert check.updates == total_steps
    assert check.validations >= 1, "no validation ran after a training step"
    assert any(not buffer.is_floating_point() for buffer in trainer.model.buffers()), "no integer buffer was checked"
    assert any(not torch.equal(check.training[name], check.averaged[name]) for name in check.training), (
        "training never moved the weights away from their average"
    )
