# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for weight averaging callback functionality."""

from types import SimpleNamespace

import omegaconf
import pytest
import pytorch_lightning as pl
import torch
import yaml

from anemoi.training.diagnostics.callbacks import _get_weight_averaging_callback
from anemoi.training.diagnostics.callbacks.weight_averaging import (
    EMAWeightAveraging,
    SWAWeightAveraging,
    averaged_weights,
)

default_config = """
training:
  weight_averaging: null
"""


class _ModelWithIntegerBuffer(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.register_buffer("indices", torch.tensor([0], dtype=torch.long))


def test_weight_averaging_disabled_when_null() -> None:
    """No callback is returned when weight_averaging is null."""
    config = omegaconf.OmegaConf.create(yaml.safe_load(default_config))
    callbacks = _get_weight_averaging_callback(config.training.weight_averaging)
    assert callbacks == []


def test_ema_callback_instantiates() -> None:
    """Anemoi EMA callback is instantiated from a hydra-style config."""
    config = omegaconf.OmegaConf.create(yaml.safe_load(default_config))
    config.training.weight_averaging = {
        "_target_": "anemoi.training.diagnostics.callbacks.weight_averaging.EMAWeightAveraging",
        "decay": 0.999,
    }
    callbacks = _get_weight_averaging_callback(config.training.weight_averaging)
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], EMAWeightAveraging)
    assert isinstance(callbacks[0], pl.callbacks.EMAWeightAveraging)


def test_swa_callback_instantiates() -> None:
    """Anemoi SWA callback is instantiated from a hydra-style config."""
    config = omegaconf.OmegaConf.create(yaml.safe_load(default_config))
    config.training.weight_averaging = {
        "_target_": "anemoi.training.diagnostics.callbacks.weight_averaging.SWAWeightAveraging",
    }
    callbacks = _get_weight_averaging_callback(config.training.weight_averaging)
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], SWAWeightAveraging)
    assert isinstance(callbacks[0], pl.callbacks.WeightAveraging)


def test_weight_averaging_syncs_fixed_buffers_without_averaging_them() -> None:
    model = _ModelWithIntegerBuffer()
    callback = EMAWeightAveraging()
    callback.setup(None, model, "fit")
    assert callback._average_model is not None

    callback._average_model.update_parameters(model)
    model.weight.data.fill_(2.0)
    model.indices.fill_(1)
    callback._average_model.update_parameters(model)

    assert callback._average_model.module.indices.item() == 1


@pytest.mark.parametrize("callback_class", [EMAWeightAveraging, SWAWeightAveraging])
def test_should_update_respects_step_schedule(callback_class: type) -> None:
    """update_every_n_steps and update_starting_at_step gate step updates."""
    callback = callback_class(update_every_n_steps=5, update_starting_at_step=100)

    assert not callback.should_update(step_idx=0)
    assert not callback.should_update(step_idx=95)
    assert not callback.should_update(step_idx=101)
    assert callback.should_update(step_idx=100)
    assert callback.should_update(step_idx=105)


def _train_one_batch(callback: pl.Callback, model: pl.LightningModule, global_step: int) -> None:
    """Call the callback as Lightning does after the optimizer step that brings the run to ``global_step``."""
    callback.on_train_batch_end(SimpleNamespace(global_step=global_step), model, None, None, 0)


@pytest.mark.parametrize("callback_class", [EMAWeightAveraging, SWAWeightAveraging])
def test_averaged_model_follows_training_model_until_first_update(callback_class: type) -> None:
    model = _ModelWithIntegerBuffer()
    callback = callback_class(update_starting_at_step=2)
    callback.setup(None, model, "fit")
    averaged = callback._average_model

    model.weight.data.fill_(2.0)
    model.indices.fill_(7)
    _train_one_batch(callback, model, global_step=1)
    assert averaged.n_averaged == 0
    assert averaged.module.weight.item() == 2.0
    assert averaged.module.indices.item() == 7

    # Validation and checkpoints read the averaged model: before the first update they get the training weights.
    callback.on_validation_epoch_start(None, model)
    assert model.weight.item() == 2.0
    callback.on_validation_epoch_end(None, model)
    checkpoint = {"state_dict": model.state_dict()}
    callback.on_save_checkpoint(None, model, checkpoint)
    assert checkpoint["state_dict"]["weight"].item() == 2.0
    assert checkpoint["current_model_state"]["weight"].item() == 2.0

    # The update after step index 2 starts the average. From then on the averaged model keeps its own weights.
    model.weight.data.fill_(3.0)
    _train_one_batch(callback, model, global_step=3)
    assert averaged.n_averaged == 1
    model.weight.data.fill_(5.0)
    _train_one_batch(callback, model, global_step=4)
    assert averaged.n_averaged == 2
    average = averaged.module.weight.item()
    assert 3.0 <= average < 5.0

    callback.on_validation_epoch_start(None, model)
    assert model.weight.item() == average
    callback.on_validation_epoch_end(None, model)
    assert model.weight.item() == 5.0


@pytest.mark.parametrize("callback_class", [EMAWeightAveraging, SWAWeightAveraging])
def test_model_keeps_training_weights_when_training_ends(callback_class: type) -> None:
    model = _ModelWithIntegerBuffer()
    callback = callback_class()
    callback.setup(None, model, "fit")
    callback._average_model.update_parameters(model)
    model.weight.data.fill_(2.0)

    callback.on_train_end(None, model)

    assert model.weight.item() == 2.0
    assert callback._average_model.module.weight.item() == 1.0


def test_averaged_weights_does_not_swap_after_lightning_finalized_the_weights() -> None:
    model = _ModelWithIntegerBuffer()
    callback = EMAWeightAveraging()
    callback.setup(None, model, "fit")
    callback._average_model.update_parameters(model)
    model.weight.data.fill_(2.0)
    trainer = SimpleNamespace(callbacks=[callback], lightning_module=model)

    with averaged_weights(trainer):
        assert model.weight.item() == 1.0

    callback._weights_finalized = True
    with averaged_weights(trainer):
        assert model.weight.item() == 2.0
