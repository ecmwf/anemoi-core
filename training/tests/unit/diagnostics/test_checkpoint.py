# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import datetime
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.demos.boring_classes import BoringModel
from torch import nn

from anemoi.training.diagnostics.callbacks import AnemoiCheckpoint
from anemoi.training.diagnostics.callbacks.weight_averaging import EMAWeightAveraging
from anemoi.training.utils.jsonify import map_config_to_primitives
from anemoi.utils.checkpoints import load_metadata
from anemoi.utils.config import DotDict


class DummyModel(torch.nn.Module):
    """Dummy pytorch model for testing."""

    def __init__(self, *, config: DotDict, metadata: dict):
        super().__init__()

        self.config = config
        self.metadata = metadata
        self.supporting_arrays = {}
        # Mirror AnemoiModelInterface's graph_data so AnemoiCheckpoint._save_checkpoint's
        # graph_data null-out has something to act on.
        self.graph_data = {"dummy": "graph"}
        self.fc1 = nn.Linear(32, 5)
        self.fc2 = nn.Linear(5, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)


class DummyModule(BoringModel):
    """Dummy lightning module for testing."""

    def __init__(self, *, config: DotDict, metadata: dict) -> None:
        super().__init__()
        self.model = DummyModel(config=config, metadata=metadata)
        self.save_hyperparameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@pytest.fixture
def tmp_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    # returns a session-scoped temporary directory
    return str(tmp_path_factory.mktemp("test_checkpoint"))


@pytest.fixture
def config() -> DictConfig:
    config = DictConfig({"diagnostics": {"log": {"wandb": {"enabled": False}, "mlflow": {"enabled": False}}}})
    return DotDict(map_config_to_primitives(OmegaConf.to_container(config, resolve=True)))


@pytest.fixture
def checkpoint_settings(tmp_path: str) -> dict[str : str | bool]:
    return {
        "dirpath": tmp_path,
        "verbose": False,
        "save_weights_only": False,
        "auto_insert_metric_name": False,
        "save_on_train_epoch_end": False,
        "enable_version_counter": False,
    }


@pytest.fixture
def callback(tmp_path: str, checkpoint_settings: dict) -> AnemoiCheckpoint:
    callback = AnemoiCheckpoint(
        filename="{step}",
        save_last=True,
        train_time_interval=datetime.timedelta(seconds=0.1),
        save_top_k=3,
        monitor="step",
        mode="max",
        **checkpoint_settings,
    )
    callback.dirpath = tmp_path
    return callback


def test_on_train_start_initializes_timer(tmp_path: Path) -> None:
    """Regression test for #952: on_train_start must initialize _last_time_checked via super().

    Without the super() call, _last_time_checked stays None and every time-based checkpoint
    is silently skipped because on_train_batch_end short-circuits on `prev_time_check is None`.
    """
    import time

    dirpath = str(tmp_path) + "/test_timer_init"
    callback = AnemoiCheckpoint(
        filename="{step}",
        save_last=True,
        train_time_interval=datetime.timedelta(seconds=60),
        save_top_k=1,
        monitor="step",
        mode="max",
        dirpath=dirpath,
    )

    # Before on_train_start fires, the timer must be uninitialised
    assert callback._last_time_checked is None, "_last_time_checked should be None before on_train_start"

    trainer = MagicMock()
    trainer.is_global_zero = False
    pl_module = MagicMock()
    before = time.monotonic()
    callback.on_train_start(trainer, pl_module)
    after = time.monotonic()

    assert callback._last_time_checked is not None, (
        "_last_time_checked is still None after on_train_start — super().on_train_start() is probably missing"
    )
    assert before <= callback._last_time_checked <= after, (
        "_last_time_checked value is outside the expected time window"
    )


def test_time_based_checkpoint_skip_logic_after_interval(tmp_path: Path) -> None:
    """Verify that after on_train_start + elapsed interval, skip_time evaluates to False.

    This directly simulates the check inside ModelCheckpoint.on_train_batch_end and
    confirms that the timer initialised by on_train_start works correctly.
    """
    import time

    interval = datetime.timedelta(seconds=0.05)  # 50 ms
    dirpath = str(tmp_path) + "/checkpoint_test"
    callback = AnemoiCheckpoint(
        filename="{step}",
        save_last=True,
        train_time_interval=interval,
        save_top_k=1,
        monitor="step",
        mode="max",
        dirpath=dirpath,
    )
    trainer = MagicMock()
    trainer.is_global_zero = False
    pl_module = MagicMock()
    callback.on_train_start(trainer, pl_module)
    # Simulate the skip_time check from on_train_batch_end BEFORE the interval passes
    now = time.monotonic()
    prev = callback._last_time_checked
    skip_time_before = prev is None or (now - prev) < interval.total_seconds()
    assert skip_time_before is True, "Checkpoint should be skipped immediately after start"

    # Wait longer than the interval
    time.sleep(0.1)  # 100 ms > 50 ms

    # Simulate the skip_time check AFTER the interval has passed
    now = time.monotonic()
    skip_time_after = prev is None or (now - prev) < interval.total_seconds()
    assert skip_time_after is False, (
        "Checkpoint should NOT be skipped after the interval has elapsed — "
        "if this fails, _last_time_checked was never set (super() missing)"
    )


@pytest.fixture
def metadata(config: DictConfig) -> dict:
    return map_config_to_primitives(
        {
            "config": config,
        },
    )


@pytest.fixture
def model(metadata: dict, config: DictConfig) -> DummyModule:
    kwargs = {
        "metadata": metadata,
        "config": config,
    }
    return DummyModule(**kwargs)


@pytest.mark.data_dependent
def test_training_checkpoint_has_its_own_uuid(tmp_path: str, callback: AnemoiCheckpoint, model: DummyModule) -> None:
    """Test that a training checkpoint stores a different uuid from its inference checkpoint.

    Args:
        tmp_path (str): path to checkpoint dir.
        callback (AnemoiCheckpoint): callback to store checkpoints.
        model (DummyModule): dummy lightning module.
    """
    trainer = Trainer(default_root_dir=tmp_path, accelerator="cpu", callbacks=[callback], max_epochs=2, logger=False)
    trainer.fit(model)

    for inference_ckpt_path in Path(tmp_path).iterdir():
        if str(inference_ckpt_path.name).startswith("inference"):
            training_ckpt_name = inference_ckpt_path.name.replace("inference-", "")

            if Path(tmp_path + "/" + training_ckpt_name).exists():
                inference_uuid = load_metadata(inference_ckpt_path)["uuid"]
                training_ckpt_path = tmp_path + "/" + training_ckpt_name
                training_uuid = load_metadata(training_ckpt_path)["uuid"]

                training_model = DummyModule.load_from_checkpoint(training_ckpt_path, weights_only=False)

                assert training_uuid == training_model.hparams["metadata"]["uuid"]
                assert training_uuid != inference_uuid

    shutil.rmtree(tmp_path)


class TrainedDummyModule(DummyModule):
    """DummyModule that trains the inner model, so averaged and raw weights differ."""

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        del batch_idx
        return self.model(batch).abs().mean()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.model.parameters(), lr=0.1)


@pytest.mark.parametrize(
    "update_starting_at_step",
    [None, 100],
    ids=["averaged", "before-first-update"],
)
def test_checkpoint_written_when_training_ends(
    tmp_path: str,
    metadata: dict,
    config: DictConfig,
    checkpoint_settings: dict,
    update_starting_at_step: int | None,
) -> None:
    """The last checkpoint keeps the training weights, and its inference checkpoint matches ``state_dict``.

    Training ends two steps after the last save of the step interval, so the checkpoint callback
    writes the last checkpoint when training ends.
    """
    averaging_started = update_starting_at_step is None
    dirpath = Path(tmp_path) / f"train_end_{update_starting_at_step}"
    callback = AnemoiCheckpoint(
        **{**checkpoint_settings, "dirpath": str(dirpath)},
        filename="{step}",
        save_last=True,
        every_n_train_steps=4,
        save_top_k=-1,
        monitor="step",
        mode="max",
    )

    trainer = Trainer(
        default_root_dir=str(dirpath),
        accelerator="cpu",
        callbacks=[EMAWeightAveraging(decay=0.9, update_starting_at_step=update_starting_at_step), callback],
        max_steps=6,
        limit_train_batches=2,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    module = TrainedDummyModule(config=config, metadata=metadata)
    initial = module.model.fc1.weight.detach().clone()
    trainer.fit(module)

    saved = torch.load(dirpath / "last.ckpt", weights_only=False)
    assert saved["global_step"] == 6
    averaged = saved["state_dict"]["model.fc1.weight"]
    training = saved["current_model_state"]["model.fc1.weight"]
    assert not torch.equal(training, initial)
    # Until the first averaging update the training weights stand in for the average.
    assert torch.equal(averaged, training) != averaging_started

    inference_model = torch.load(dirpath / "inference-last.ckpt", weights_only=False)
    assert torch.equal(inference_model.fc1.weight, averaged)

    assert torch.equal(module.model.fc1.weight, training)


def test_resume_before_averaging_starts_matches_uninterrupted_run(
    tmp_path: str,
    metadata: dict,
    config: DictConfig,
) -> None:
    """A run stopped before the first averaging update and resumed ends with the average of the uninterrupted run."""

    def fit(name: str, max_steps: int, ckpt_path: Path | None = None) -> dict:
        seed_everything(0)
        dirpath = Path(tmp_path) / name
        trainer = Trainer(
            default_root_dir=str(dirpath),
            accelerator="cpu",
            callbacks=[
                EMAWeightAveraging(decay=0.9, update_starting_at_step=5),
                AnemoiCheckpoint(dirpath=str(dirpath), filename="{step}", save_last=True, every_n_train_steps=4),
            ],
            max_steps=max_steps,
            limit_train_batches=2,
            limit_val_batches=0,
            num_sanity_val_steps=0,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(TrainedDummyModule(config=config, metadata=metadata), ckpt_path=ckpt_path, weights_only=False)
        return torch.load(dirpath / "last.ckpt", weights_only=False)

    uninterrupted = fit("uninterrupted", max_steps=8)
    stopped = fit("resumed", max_steps=4)
    assert stopped["averaging_state"]["n_averaged"] == 0
    resumed = fit("resumed", max_steps=8, ckpt_path=Path(tmp_path) / "resumed" / "last.ckpt")

    assert resumed["averaging_state"]["n_averaged"] == uninterrupted["averaging_state"]["n_averaged"] > 0
    for weights in ("state_dict", "current_model_state"):
        for name, value in uninterrupted[weights].items():
            assert torch.equal(resumed[weights][name], value), f"{weights}: {name} differs"
    assert not torch.equal(
        resumed["state_dict"]["model.fc1.weight"],
        resumed["current_model_state"]["model.fc1.weight"],
    )
