# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf, open_dict

from anemoi.models.layers.processor import PointWiseMLPProcessor
from anemoi.training.train.train import AnemoiTrainer
from anemoi.utils.testing import GetTestArchive, GetTestData, skip_if_offline
from tests.integration.helpers import assert_keys_exist

requires_zmq = pytest.mark.skipif(importlib.util.find_spec("zmq") is None, reason="the dataset cache needs pyzmq")


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_global(
    global_config: tuple[DictConfig, str, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url, _ = global_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_without_config_validation(
    gnn_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, url = gnn_config
    get_test_archive(url)

    cfg.config_validation = False
    cfg.system.input.graph = "dummpy.pt"  # Mandatory input when running without config validation
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_stretched(
    stretched_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = stretched_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_multidatasets(
    multidatasets_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = multidatasets_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_multidomain(
    multidomain_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = multidomain_config
    for url in urls:
        get_test_archive(url)

    trainer = AnemoiTrainer(cfg)
    trainer.train()

    model = trainer.model.model.model
    assert len(model.encoder) == 1
    assert len(model.decoder) == 1
    assert model.dataset2hidden == {
        "data": "hidden",
        "data_2": "hidden_2",
    }
    num_nodes = model.graph_geometry.num_nodes
    assert num_nodes["data"] != num_nodes["data_2"]
    assert num_nodes["hidden"] != num_nodes["hidden_2"]
    assert trainer.model.trainer.global_step == 4

    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_lam(
    lam_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = lam_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_lam_with_existing_graph(
    lam_config_with_graph: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, urls = lam_config_with_graph
    for url in urls:
        get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_ensemble(
    ensemble_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = ensemble_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_hierarchical(
    hierarchical_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, urls = hierarchical_config
    for url in urls:
        get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_point_wise(
    point_wise_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Training cycle of the point-wise model, which encodes, processes and decodes each grid point independently."""
    cfg, url = point_wise_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()

    assert isinstance(trainer.model.model.model.processor, PointWiseMLPProcessor)
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_autoencoder(
    autoencoder_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = autoencoder_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_temporal_downscaler(
    temporal_downscaler_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Full training-cycle smoke-test for the temporal downscaler task."""
    cfg, url = temporal_downscaler_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_edm_transport(
    edm_transport_config: tuple[DictConfig, str],
    get_test_archive: callable,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = edm_transport_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_flow_matching(
    flow_matching_config: tuple[DictConfig, str],
    get_test_archive: callable,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = flow_matching_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_flow_matching_with_residual(
    flow_matching_config: tuple[DictConfig, str],
    get_test_archive: callable,
) -> None:
    """The state transport model adds a configured residual connection to its prognostic outputs."""
    cfg, url = flow_matching_config
    with open_dict(cfg):
        cfg.model.residual = {
            "datasets": {"data": {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1}},
        }
    get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
@pytest.mark.mlflow
def test_training_cycle_mlflow_dry_run(
    mlflow_dry_run_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    from anemoi.training.commands.mlflow import prepare_mlflow_run_id

    cfg, url = mlflow_dry_run_config

    # Generate a dry run ID and attach the run to it. `training.run_id` was removed;
    # a prepared run is now named by a resume RunIdSource. The prepared run has no
    # checkpoint directory yet, so this also exercises the dry-run gate: the trainer
    # must clear `start_from_checkpoint` and start fresh rather than looking for a
    # checkpoint that was never written.
    run_id, _ = prepare_mlflow_run_id(
        config=cfg,
    )
    with open_dict(cfg):
        cfg.training.checkpoint = {
            "source": {
                "_target_": "anemoi.training.checkpoint.sources.run.RunIdSource",
                "run_id": run_id,
                "fork": False,
            },
        }

    # Get training data
    get_test_archive(url)

    # Run training
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_imerg_target(
    imerg_target_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, url = imerg_target_config
    get_test_archive(url)
    AnemoiTrainer(cfg).train()


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_multidatasets_transport(
    multidatasets_transport_config: tuple[DictConfig, list[str]],
    get_test_archive: callable,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, urls = multidatasets_transport_config
    for url in urls:
        get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_spatial_downscaler(
    spatial_downscaler_config: tuple[DictConfig, list[str], list[str]],
    get_test_archive: GetTestArchive,
    get_test_data: GetTestData,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Training cycle of the spatial downscaler (O48 to O96, two snapshots)."""
    cfg, urls, test_data_paths = spatial_downscaler_config
    for url in urls:
        get_test_archive(url)
    for path in test_data_paths:
        get_test_data(path)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_temporal_downscaler_ensemble(
    temporal_downscaler_ensemble_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = temporal_downscaler_ensemble_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_offset_forecaster(
    offset_forecaster_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    cfg, url = offset_forecaster_config
    get_test_archive(url)
    trainer = AnemoiTrainer(cfg)
    trainer.train()
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_offset_forecaster_tendency_transport(
    offset_forecaster_tendency_transport_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    partial_metadata_schema: dict[str, Any],
) -> None:
    """Train the tendency transport path with irregular inputs and two forecast lead times."""
    cfg, url = offset_forecaster_tendency_transport_config
    get_test_archive(url)

    trainer = AnemoiTrainer(cfg)
    trainer.train()

    assert trainer.task.name == "offset-forecaster"
    assert trainer.datamodule.statistics_tendencies["data"]["lead_times"] == ["6h", "12h"]
    assert trainer.model.model.statistics_tendencies["data"]["lead_times"] == ["6h", "12h"]
    assert trainer.metadata["metadata_inference"]["data"]["timesteps"]["input_offsets"] == ["-12h", "0h"]
    assert trainer.metadata["metadata_inference"]["data"]["timesteps"]["output_offsets"] == ["6h", "12h"]
    assert_keys_exist(trainer.metadata, partial_metadata_schema)


class _CacheRecorder(pl.Callback):
    """Record the cache counters of each training epoch.

    The datamodule stops the cache at the end of ``fit``, so the counters must be read during training.
    """

    def __init__(self) -> None:
        self.epochs: list[dict[str, int]] = []
        self._before: dict[str, int] | None = None

    @staticmethod
    def _counters(trainer: pl.Trainer) -> dict[str, int]:
        cache = trainer.datamodule.cache
        assert cache is not None, "the dataset cache is not active"
        return {
            "hits": cache.cache_hits_local.value,
            "misses": cache.cache_misses.value,
            "full": int(cache.cache_full.value),
        }

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        self._before = self._counters(trainer)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        after = self._counters(trainer)
        self.epochs.append(
            {
                "hits": after["hits"] - self._before["hits"],
                "misses": after["misses"] - self._before["misses"],
                "full": after["full"],
            },
        )


class _CachedTrainer(AnemoiTrainer):
    """Trainer that adds a cache recorder callback."""

    def __init__(self, config: DictConfig, recorder: _CacheRecorder) -> None:
        self._recorder = recorder
        super().__init__(config)

    @property
    def callbacks(self) -> list[pl.Callback]:
        return [*super().callbacks, self._recorder]


def _enable_cache(cfg: DictConfig, cache_dir: Path) -> DictConfig:
    """Set the cache under ``cache_dir``.

    The cache needs torch distributed, so the single device strategy is replaced by DDP.
    Training shuffles are disabled so that each epoch reads the same records.
    """
    with open_dict(cfg):
        cfg.system.hardware.cache_dir = str(cache_dir)
        cfg.system.hardware.accelerator = "cpu"
        cfg.dataloader.multiprocessing_context = "fork"
        cfg.training.max_epochs = 2
        cfg.diagnostics.plot.callbacks = []
        cfg.diagnostics.callbacks = []
        cfg.training.strategy = OmegaConf.create(
            {
                "_target_": "anemoi.training.distributed.strategy.DDPGroupStrategy",
                "num_gpus_per_model": cfg.system.hardware.num_gpus_per_model,
                "read_group_size": 1,
                "use_local_synchronization": False,
                "broadcast_buffers": False,
                "static_graph": False,
                "find_unused_parameters": False,
            },
        )
    return cfg


@skip_if_offline
@pytest.mark.slow
@requires_zmq
def test_training_cycle_dataset_cache(
    gnn_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    tmp_path: Path,
) -> None:
    """The cache fills in the first epoch and serves the records in the second."""
    cfg, url = gnn_config
    get_test_archive(url)
    cache_dir = tmp_path / "dataset_cache"
    cfg = _enable_cache(cfg, cache_dir)

    recorder = _CacheRecorder()
    trainer = _CachedTrainer(cfg, recorder)
    trainer.datamodule.ds_train.shuffle = False
    trainer.train()

    assert len(recorder.epochs) == 2
    first, second = recorder.epochs
    assert first["misses"] > 0, "the first epoch did not read from the dataset"
    # Samples that overlap in time share records, so the first epoch can also have some hits
    assert second["hits"] > 0, "the second epoch did not read from the cache"
    # A few samples can differ between epochs (for example in validation), so some misses are possible
    assert second["misses"] < first["misses"], "the second epoch did not read less from the dataset"
    assert second["hits"] > second["misses"], "the second epoch did not mostly read from the cache"
    assert not second["full"]

    # The cache files are on the temporary directory, and nowhere else
    cache_files = [path for path in cache_dir.rglob("*") if path.is_file()]
    assert cache_files, "the cache did not write files under cache_dir"
    assert trainer.datamodule.cache is None, "the datamodule did not stop the cache"


@skip_if_offline
@pytest.mark.slow
def test_training_cycle_without_dataset_cache(
    gnn_config: tuple[DictConfig, str],
    get_test_archive: GetTestArchive,
    tmp_path: Path,
) -> None:
    """With ``cache_dir`` null, training does not make a cache."""
    cfg, url = gnn_config
    get_test_archive(url)
    cfg.system.hardware.cache_dir = None
    cfg.training.max_epochs = 1

    trainer = AnemoiTrainer(cfg)
    trainer.train()

    assert trainer.datamodule.cache is None
    assert not list(tmp_path.glob("**/cache-*"))
