# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf
from pydantic import ValidationError

from anemoi.training.schemas.base_schema import BaseSchema, UnvalidatedBaseSchema
from anemoi.utils.testing import skip_if_offline

LOGGER = logging.getLogger(__name__)

GLOBAL_CONFIGS = pytest.mark.parametrize(
    "config_fixture",
    ["global_gnn_config", "global_graphtransformer_config"],
    ids=["gnn", "graphtransformer"],
)


@GLOBAL_CONFIGS
def test_config_validation_global_config(config_fixture: str, request: pytest.FixtureRequest) -> None:
    cfg, _ = request.getfixturevalue(config_fixture)
    BaseSchema(**cfg)


@GLOBAL_CONFIGS
def test_config_validation_accepts_unknown_projection_kind(config_fixture: str, request: pytest.FixtureRequest) -> None:
    # projection_kind is a free-form string; unknown values are validated lazily at
    # runtime in Projection.from_kind, not at schema load time.
    cfg, _ = request.getfixturevalue(config_fixture)
    cfg.diagnostics.plot.settings.projection_kind = "invalid_projection"
    validated = BaseSchema(**cfg)
    assert validated.diagnostics.plot.settings.projection_kind == "invalid_projection"


@GLOBAL_CONFIGS
def test_config_without_validation_accepts_invalid_projection_kind(
    config_fixture: str,
    request: pytest.FixtureRequest,
) -> None:
    cfg, _ = request.getfixturevalue(config_fixture)
    cfg.config_validation = False
    cfg.diagnostics.plot.settings.projection_kind = "invalid_projection"
    cfg_obj = OmegaConf.to_object(cfg)
    unvalidated = UnvalidatedBaseSchema(**DictConfig(cfg_obj))
    assert unvalidated.diagnostics.plot.settings.projection_kind == "invalid_projection"


@pytest.mark.parametrize(
    "overrides",
    [
        ["config_validation=True", "diagnostics.log.mlflow.enabled=True", "diagnostics.log.mlflow.offline=True"],
        ["config_validation=True", "diagnostics.log.mlflow.enabled=False"],
        ["config_validation=False", "diagnostics.log.mlflow.enabled=True", "diagnostics.log.mlflow.offline=True"],
        ["config_validation=False", "diagnostics.log.mlflow.enabled=False"],
    ],
    ids=["pydantic_MLflow", "pydantic_no_MLflow", "no_pydantic_MLflow", "no_pydantic_no_MLflow"],
)
def test_config_validation_mlflow_configs(
    global_gnn_base_config: tuple[DictConfig, list[str]],
    overrides: list[str],
) -> None:
    from anemoi.training.diagnostics.logger import get_mlflow_logger
    from anemoi.training.diagnostics.mlflow.logger import AnemoiMLflowLogger

    cfg, _ = global_gnn_base_config
    config = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    if config.config_validation:
        OmegaConf.resolve(config)
        config = BaseSchema(**config)
        assert config.diagnostics.log.mlflow.target_ == "anemoi.training.diagnostics.mlflow.logger.AnemoiMLflowLogger"
    else:
        config = OmegaConf.to_object(config)
        config = UnvalidatedBaseSchema(**DictConfig(config))

    from anemoi.training.schemas.base_schema import convert_to_omegaconf

    config = convert_to_omegaconf(config)

    # Minimal inputs required by get_mlflow_logger
    run_id = None
    fork_run_id = None
    paths = config.system.output
    logger_config = config.diagnostics.log

    logger_cfg = getattr(logger_config, "mlflow", None)
    if getattr(logger_cfg, "enabled", False):
        LOGGER.info("%s logger enabled", "MLFLOW")

        logger = get_mlflow_logger(
            run_id=run_id,
            fork_run_id=fork_run_id,
            paths=paths,
            logger_config=logger_config,
        )
        assert Path(logger_config.mlflow.save_dir) == Path(config.system.output.logs.mlflow)
        assert isinstance(logger, AnemoiMLflowLogger)


def test_config_validation_stretched(stretched_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = stretched_config
    BaseSchema(**cfg)


def test_config_validation_multidatasets(multidatasets_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = multidatasets_config
    BaseSchema(**cfg)


def test_config_validation_multidomain(multidomain_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = multidomain_config
    BaseSchema(**cfg)

    cfg.model.model.hidden_nodes_name = ["hidden", "hidden_2"]
    with pytest.raises(ValueError, match="Only hierarchical models take a list of hidden node names"):
        BaseSchema(**cfg)


def test_config_validation_lam(lam_config: DictConfig) -> None:
    cfg, _ = lam_config
    BaseSchema(**cfg)


@skip_if_offline
def test_config_validation_ensemble(ensemble_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = ensemble_config
    BaseSchema(**cfg)


def test_config_validation_ensemble_graph_multiscale(
    ensemble_graph_multiscale_config: tuple[DictConfig, list[str]],
) -> None:
    cfg, _ = ensemble_graph_multiscale_config
    BaseSchema(**cfg)


def test_config_validation_ensemble_truncated_connection(
    ensemble_truncated_connection_config: tuple[DictConfig, list[str]],
) -> None:
    cfg, _ = ensemble_truncated_connection_config
    BaseSchema(**cfg)


def test_config_validation_hierarchical(hierarchical_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = hierarchical_config
    BaseSchema(**cfg)


def test_config_validation_point_wise(point_wise_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = point_wise_config
    BaseSchema(**cfg)


def test_config_validation_autoencoder(autoencoder_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = autoencoder_config
    BaseSchema(**cfg)


def test_config_validation_temporal_downscaler(temporal_downscaler_config: tuple[DictConfig, list[str]]) -> None:
    """Schema-level validation for the temporal downscaler config."""
    cfg, _ = temporal_downscaler_config
    BaseSchema(**cfg)


@pytest.mark.parametrize(
    "config_fixture",
    ["edm_transport_state_config", "edm_transport_tendency_config"],
    ids=["transport_edm_diffusion", "transport_edm_diffusion_tendency"],
)
def test_config_validation_edm_transport(config_fixture: str, request: pytest.FixtureRequest) -> None:
    cfg, _ = request.getfixturevalue(config_fixture)
    BaseSchema(**cfg)


def test_config_validation_flow_matching(flow_matching_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = flow_matching_config
    BaseSchema(**cfg)


def test_config_validation_rejects_a_training_condition_of_the_other_objective(
    flow_matching_config: tuple[DictConfig, list[str]],
) -> None:
    cfg, _ = flow_matching_config
    cfg.training.transport.training_condition = {"distribution": "karras", "sigma_max": 1.0, "sigma_min": 0.1}

    with pytest.raises(ValidationError, match="'karras', which is not one of its distributions"):
        BaseSchema(**cfg)


@pytest.mark.parametrize(
    "config_fixture",
    ["multidatasets_transport_state_config", "multidatasets_transport_tendency_config"],
    ids=["multi_transport_edm_diffusion", "multi_transport_edm_diffusion_tendency"],
)
def test_config_validation_multidatasets_transport(config_fixture: str, request: pytest.FixtureRequest) -> None:
    cfg, _ = request.getfixturevalue(config_fixture)
    BaseSchema(**cfg)


def test_config_validation_spatial_downscaler(
    spatial_downscaler_config: tuple[DictConfig, list[str], list[str]],
) -> None:
    cfg, _, _ = spatial_downscaler_config
    BaseSchema(**cfg)

    # tp is predicted as a state and bounded at 0, as in the forecaster.
    assert list(cfg.model.state_variables.hres) == ["tp"]
    hres_processors = cfg.data.datasets.hres.processors
    assert list(hres_processors.postprocessor.config.relu) == ["tp"]
    assert "tp" in hres_processors.normalizer.config.std


def test_config_validation_temporal_downscaler_ensemble(
    temporal_downscaler_ensemble_config: tuple[DictConfig, list[str]],
) -> None:
    cfg, _ = temporal_downscaler_ensemble_config
    BaseSchema(**cfg)


def test_config_validation_offset_forecaster_config(offset_forecaster_config: tuple[DictConfig, list[str]]) -> None:
    cfg, _ = offset_forecaster_config
    BaseSchema(**cfg)


def test_config_validation_offset_forecaster_tendency_transport(
    offset_forecaster_tendency_transport_config: tuple[DictConfig, list[str]],
) -> None:
    cfg, _ = offset_forecaster_tendency_transport_config
    BaseSchema(**cfg)
