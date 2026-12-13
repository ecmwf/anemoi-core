# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any

import pytest
from omegaconf import DictConfig, open_dict

from anemoi.models.layers.processor import PointWiseMLPProcessor
from anemoi.training.train.train import AnemoiTrainer
from anemoi.utils.testing import GetTestArchive, GetTestData, skip_if_offline
from tests.integration.helpers import assert_keys_exist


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
@pytest.mark.parametrize("multidatasets_config", ["mixed_frequency"], indirect=True)
def test_training_cycle_mixed_frequency_datasets(
    multidatasets_config: tuple[DictConfig, list[str]],
    get_test_archive: GetTestArchive,
) -> None:
    cfg, urls = multidatasets_config
    for url in urls:
        get_test_archive(url)
    cfg.task.rollout = {"start": 1, "epoch_increment": 1, "maximum": 2}
    cfg.model.compile = []
    cfg.graph.nodes.hidden.node_builder.resolution = 1
    for stage in ("training", "validation"):
        dataset_config = cfg.dataloader[stage].datasets.cerra.dataset_config
        with open_dict(dataset_config):
            dataset_config.thinning = 16
    cfg.graph.nodes.cerra.node_builder.dataset = cfg.dataloader.training.datasets.cerra.dataset_config
    for edge in cfg.graph.edges:
        if edge.source_name == edge.target_name == "hidden":
            edge.edge_builders[0].scale_resolutions = 1

    trainer = AnemoiTrainer(cfg)
    trainer.train()

    assert trainer.model.n_step_input == {"era5": 2, "cerra": 3}
    assert trainer.model.n_step_output == {"era5": 1, "cerra": 2}
    assert trainer.task.rollout.step == 2
    assert trainer.model.trainer.global_step > 0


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
