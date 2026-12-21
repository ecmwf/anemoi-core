# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf, open_dict

from anemoi.models.migrations import Migrator
from anemoi.training.testing import GetTmpPath
from anemoi.utils.testing import GetTestData, TemporaryDirectoryForTestData
from tests.integration.helpers import handle_truncation_matrices

CONFIG_DIR = Path(__file__).parent / "config"


@pytest.fixture
def testing_modifications_with_temp_dir(config_with_tempdir: DictConfig) -> DictConfig:
    testing_modifications = OmegaConf.load(CONFIG_DIR / "testing_modifications.yaml")
    testing_modifications_with_tempdir = OmegaConf.merge(testing_modifications, config_with_tempdir)

    assert isinstance(testing_modifications_with_tempdir, DictConfig)
    return testing_modifications_with_tempdir


@pytest.fixture(
    params=[
        ["config_validation=True", "diagnostics.log.mlflow.enabled=True", "diagnostics.log.mlflow.offline=True"],
        ["config_validation=True", "diagnostics.log.mlflow.enabled=False"],
        [
            "config_validation=False",
            "diagnostics.log.mlflow.enabled=True",
            "system.input.graph=null",
            "diagnostics.log.mlflow.offline=True",
        ],
        ["config_validation=False", "diagnostics.log.mlflow.enabled=False", "system.input.graph=null"],
    ],
    ids=["pydantic_MLflow", "pydantic_no_MLflow", "no_pydantic_MLflow", "no_pydantic_no_MLflow"],
)
def gnn_config_mlflow(
    request: pytest.FixtureRequest,
    gnn_config: tuple[DictConfig, str],
) -> tuple[DictConfig, str, str]:
    overrides = request.param
    config, _ = gnn_config

    cfg = OmegaConf.merge(
        config,
        OmegaConf.from_dotlist(overrides),
    )
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.fixture
def gnn_config_with_rollout(gnn_config: tuple[DictConfig, str, str]) -> tuple[DictConfig, str, str]:
    cfg, url_dataset = gnn_config
    cfg.task.rollout = {
        "start": 1,
        "epoch_increment": 1,
        "maximum": 4,
    }
    return cfg, url_dataset


def build_global_config(
    overrides: list[str],
    testing_modifications: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str, str]:

    model_architecture = overrides[0].split("=")[1]

    with initialize_config_module(version_base=None, config_module="anemoi.training.config", job_name="test_config"):
        template = compose(config_name="config", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_global.yaml")

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    imputer_modifications = OmegaConf.load(CONFIG_DIR / "imputer_modifications.yaml")

    OmegaConf.set_struct(template.data, False)
    cfg = OmegaConf.merge(
        template,
        testing_modifications,
        use_case_modifications,
        imputer_modifications,
    )
    OmegaConf.resolve(cfg)

    return cfg, url_dataset, model_architecture


@pytest.fixture(
    params=[["model=gnn"], ["model=graphtransformer"]],
    ids=["gnn", "graphtransformer"],
)
def global_config(
    request: pytest.FixtureRequest,
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str, str]:
    return build_global_test_config(request.param, testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def global_gnn_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """``global_config[gnn]``, for tests that cannot use the parametrized fixture."""
    cfg, url, _ = build_global_test_config(["model=gnn"], testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def global_graphtransformer_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """``global_config[graphtransformer]``, for tests that cannot use the parametrized fixture."""
    cfg, url, _ = build_global_test_config(
        ["model=graphtransformer"],
        testing_modifications_with_temp_dir,
        get_tmp_path,
    )
    return cfg, url


def build_global_test_config(
    overrides: list[str],
    testing_modifications: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str, str]:
    """Build the global test config: multistep input and output, with a time-step loss scaler."""
    cfg, url, model_architecture = build_global_config(overrides, testing_modifications, get_tmp_path)

    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2

    OmegaConf.set_struct(cfg.training.scalers.datasets.data, False)
    cfg.training.scalers.datasets.data["output_steps"] = {
        "_target_": "anemoi.training.losses.scalers.TimeStepScaler",
        "norm": "unit-sum",
        "weights": [1.0, 2.0],
    }

    cfg.training.training_loss.datasets.data.scalers = [
        "pressure_level",
        "general_variable",
        "node_weights",
        "output_steps",
    ]
    return cfg, url, model_architecture


@pytest.fixture
def stretched_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    with initialize_config_module(version_base=None, config_module="anemoi.training.config", job_name="test_stretched"):
        template = compose(config_name="stretched")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_stretched.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    tmp_dir_forcing_dataset, url_forcing_dataset = get_tmp_path(use_case_modifications.system.input.forcing_dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    use_case_modifications.system.input.forcing_dataset = str(tmp_dir_forcing_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, [url_dataset, url_forcing_dataset]


@pytest.fixture
def multidatasets_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
    request: pytest.FixtureRequest,
) -> tuple[DictConfig, list[str]]:
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_multidatasets",
    ):
        template = compose(config_name=getattr(request, "param", "multi"))

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_multidatasets.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    tmp_dir_dataset_b, url_dataset_b = get_tmp_path(use_case_modifications.system.input.dataset_b)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    use_case_modifications.system.input.dataset_b = str(tmp_dir_dataset_b)

    OmegaConf.set_struct(template.dataloader, False)  # allow thinning in the dataset_config
    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)

    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2

    return cfg, [url_dataset, url_dataset_b]


@pytest.fixture
def multidomain_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_multidomain",
    ):
        template = compose(config_name="multidomain")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_multidomain.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    tmp_dir_forcing_dataset, url_forcing_dataset = get_tmp_path(use_case_modifications.system.input.forcing_dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    use_case_modifications.system.input.forcing_dataset = str(tmp_dir_forcing_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, [url_dataset, url_forcing_dataset]


@pytest.fixture
def lam_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    with initialize_config_module(version_base=None, config_module="anemoi.training.config", job_name="test_lam"):
        template = compose(config_name="lam")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_lam.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    tmp_dir_forcing_dataset, url_forcing_dataset = get_tmp_path(use_case_modifications.system.input.forcing_dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    use_case_modifications.system.input.forcing_dataset = str(tmp_dir_forcing_dataset)
    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    # The 'auto' neighbour search uses pyg-lib when it is installed and sklearn otherwise, and the two
    # can select different edges on the cutout grid. The edges size trainable parameters, so pin the
    # backend for the graph to match the existing LAM checkpoint wherever the tests run.
    with open_dict(cfg):
        for edge in cfg.graph.edges:
            for builder in edge.edge_builders:
                if builder._target_.endswith(("CutOffEdges", "KNNEdges")):
                    builder.backend = "sklearn"
    return cfg, [url_dataset, url_forcing_dataset]


@pytest.fixture
def lam_config_with_graph(
    lam_config: tuple[DictConfig, list[str]],
    get_test_data: GetTestData,
) -> tuple[DictConfig, list[str]]:
    existing_graph_config = OmegaConf.load(Path.cwd() / "training/src/anemoi/training/config/graph/existing.yaml")
    cfg, urls = lam_config
    cfg.graph = existing_graph_config

    url_graph = "anemoi-integration-tests/training/graphs/lam-graph-2026-02-19.pt"
    cfg.system.input.graph = Path(get_test_data(url_graph))
    cfg.diagnostics.plot.callbacks = []  # remove plotting callbacks as they are tested in the lam training cycle test
    cfg.diagnostics.callbacks = []  # no extra callbacks
    return cfg, urls


@pytest.fixture
def ensemble_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
    get_test_data: GetTestData,
) -> tuple[DictConfig, str]:
    overrides = ["model=graphtransformer_ens", "graph=multi_scale"]

    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_ensemble_crps",
    ):
        template = compose(config_name="ensemble_crps", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_ensemble_crps.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)

    cfg = handle_truncation_matrices(cfg, get_test_data)
    assert isinstance(cfg, DictConfig)

    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, url_dataset


@pytest.fixture
def ensemble_graph_multiscale_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    overrides = ["model=graphtransformer_ens", "graph=multi_scale"]

    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_ensemble_graph",
    ):
        template = compose(config_name="ensemble_crps", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_ensemble_crps.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    cfg.training.training_loss.datasets.data.weights = [1.0, 1.0, 1.0, 1.0, 1.0]
    cfg.training.training_loss.datasets.data.multiscale_config = {
        "num_scales": 4,
        "base_num_nearest_neighbours": 16,
        "base_sigma": 0.01570,
        "scale_factor": 2,
    }

    cfg.training.validation_metrics.datasets.data.multiscale.weights = [1.0, 1.0, 1.0, 1.0, 1.0]
    cfg.training.validation_metrics.datasets.data.multiscale.multiscale_config = {
        "num_scales": 4,
        "base_num_nearest_neighbours": 16,
        "base_sigma": 0.01570,
        "scale_factor": 2,
    }

    cfg.diagnostics.plot.callbacks = []
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)

    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, url_dataset


@pytest.fixture
def ensemble_truncated_connection_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    overrides = ["model=graphtransformer_ens", "graph=multi_scale"]

    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_ensemble_truncated_connection",
    ):
        template = compose(config_name="ensemble_crps", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_ensemble_crps.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    cfg.training.training_loss.datasets.data.multiscale_config = None
    cfg.training.training_loss.datasets.data.weights = [1.0]

    cfg.training.validation_metrics.datasets.data.multiscale.multiscale_config = None
    cfg.training.validation_metrics.datasets.data.multiscale.weights = [1.0]
    cfg.diagnostics.plot.callbacks = []

    cfg.model.residual = OmegaConf.create(
        {
            "_target_": "anemoi.models.layers.residual.TruncatedConnection",
            "truncation_config": {
                "grid": "o32",
                "num_nearest_neighbours": 3,
                "sigma": 1.0,
            },
        },
    )

    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)

    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, url_dataset


@pytest.fixture
def hierarchical_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_hierarchical",
    ):
        template = compose(config_name="hierarchical")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_global.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    cfg.diagnostics.callbacks = []  # no extra callbacks

    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, [url_dataset]


@pytest.fixture
def point_wise_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_point_wise",
    ):
        template = compose(config_name="point_wise")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_global.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    cfg.diagnostics.plot.callbacks = []
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, url_dataset


@pytest.fixture
def autoencoder_config(
    testing_modifications_with_temp_dir: OmegaConf,
    get_tmp_path: GetTmpPath,
) -> tuple[OmegaConf, list[str]]:
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_autoencoder",
    ):
        template = compose(config_name="autoencoder")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_autoencoder.yaml")
    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    return cfg, [url_dataset]


def _single_dataset_config(
    overrides: list[str],
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """Build a test config for one dataset using the given Hydra overrides."""
    with initialize_config_module(version_base=None, config_module="anemoi.training.config", job_name="test_config"):
        template = compose(config_name="config", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_global.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    cfg.diagnostics.plot.callbacks = []  # remove plotting callbacks as they are tested in global training cycle test
    cfg.diagnostics.callbacks = []  # no extra callbacks
    return cfg, url_dataset


@pytest.fixture
def gnn_config(testing_modifications_with_temp_dir: DictConfig, get_tmp_path: GetTmpPath) -> tuple[DictConfig, str]:
    return _single_dataset_config([], testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def graphtransformer_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    return _single_dataset_config(["model=graphtransformer"], testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture(scope="session")
def migrator() -> Migrator:
    return Migrator()


EXISTING_CHECKPOINTS_DIR = "anemoi-integration-tests/training/checkpoints"

# Training checkpoints written by an earlier version of anemoi-training, mapped to the
# config fixture they were trained with. Each is the ``last.ckpt`` of the training-cycle
# test using that fixture (e.g. ``test_training_cycle_lam`` for ``lam_config``); to
# refresh one, run that test with ``--slow --basetemp=<dir>`` and upload the file.
# They should only need refreshing if the testing configuration changes in a way that
# affects the model architecture or training procedure. Checkpoint migration should handle
# any necessary updates to make the checkpoint compatible with the current code.

EXISTING_CHECKPOINTS = {
    "gnn": ("global_gnn_config", "testing-checkpoint-gnn-global-2026-08-18.ckpt"),
    "graphtransformer": (
        "global_graphtransformer_config",
        "testing-checkpoint-graphtransformer-global-2026-08-18.ckpt",
    ),
    "lam": ("lam_config", "testing-checkpoint-lam-2026-12-18.ckpt"),
    "ensemble": ("ensemble_config", "testing-checkpoint-ensemble-2026-12-18.ckpt"),
    "multidatasets": ("multidatasets_config", "testing-checkpoint-multidatasets-2026-12-18.ckpt"),
    "edm_transport_tendency": (
        "edm_transport_tendency_config",
        "testing-checkpoint-edm-transport-tendency-2026-12-18.ckpt",
    ),
    "temporal_downscaler": ("temporal_downscaler_config", "testing-checkpoint-temporal-downscaler-2026-12-18.ckpt"),
}


def stage_existing_checkpoint(cfg: DictConfig, checkpoint: Path | str, migrator: Migrator) -> Path:
    """Migrate an existing checkpoint into a run of ``cfg`` and configure ``cfg`` to resume that run."""
    _, new_ckpt, _ = migrator.sync(checkpoint)

    checkpoint_dir = Path(cfg.system.output.root + "/" + cfg.system.output.checkpoints.root + "/dummy_id")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    staged = checkpoint_dir / "last.ckpt"
    torch.save(new_ckpt, staged)

    # A RunIdSource (fork=false) resolves the run's last.ckpt and a WarmStartLoader restores it.
    with open_dict(cfg):
        cfg.training.checkpoint = {
            "source": {
                "_target_": "anemoi.training.checkpoint.sources.run.RunIdSource",
                "run_id": "dummy_id",
                "fork": False,
            },
            "loading": {"_target_": "anemoi.training.checkpoint.loading.strategies.WarmStartLoader"},
        }
        cfg.diagnostics.plot.callbacks = []  # plotting callbacks are tested in the training cycle tests
        cfg.diagnostics.callbacks = []  # no extra callbacks
    cfg.training.max_epochs = 3
    return staged


@pytest.fixture
def global_config_with_checkpoint(
    migrator: Migrator,
    global_config: tuple[DictConfig, str, str],
    get_test_data: GetTestData,
) -> tuple[OmegaConf, str]:

    cfg, dataset_url, model_architecture = global_config

    if model_architecture not in EXISTING_CHECKPOINTS:
        msg = f"Unknown architecture in config {cfg.model.architecture}"
        raise ValueError(msg)
    _, checkpoint_name = EXISTING_CHECKPOINTS[model_architecture]
    existing_ckpt = get_test_data(f"{EXISTING_CHECKPOINTS_DIR}/{checkpoint_name}")
    stage_existing_checkpoint(cfg, existing_ckpt, migrator)
    return cfg, dataset_url


@pytest.fixture(params=list(EXISTING_CHECKPOINTS), ids=list(EXISTING_CHECKPOINTS))
def config_with_existing_checkpoint(
    request: pytest.FixtureRequest,
    migrator: Migrator,
    get_test_data: GetTestData,
) -> tuple[DictConfig, list[str], Path]:
    """A config resuming a run from an existing checkpoint, one per entry of ``EXISTING_CHECKPOINTS``.

    Returns the config, the URLs of the datasets to download and the staged, migrated checkpoint.
    """
    config_fixture, checkpoint_name = EXISTING_CHECKPOINTS[request.param]
    cfg, urls = request.getfixturevalue(config_fixture)
    existing_ckpt = get_test_data(f"{EXISTING_CHECKPOINTS_DIR}/{checkpoint_name}")
    staged = stage_existing_checkpoint(cfg, existing_ckpt, migrator)
    return cfg, urls if isinstance(urls, list) else [urls], staged


@pytest.fixture
def temporal_downscaler_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """Compose a runnable configuration for the temporal downscaling model with multiple output steps.

    It is based on `temporal_downscaling.yaml` and only patches paths pointing to the
    sample dataset that the tests download locally.
    """
    # No model override here - the template already sets the dedicated
    # temporal downscaling model + task.
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_temporal_downscaler",
    ):
        template = compose(config_name="temporal_downscaler_ensemble.yaml")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_temporal_downscaler.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, url_dataset


@pytest.fixture
def imerg_target_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    with initialize_config_module(version_base=None, config_module="anemoi.training.config", job_name="test_filtering"):
        template = compose(config_name="config")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_filtering.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    OmegaConf.set_struct(template.data, False)  # allow new keys under data (e.g. target)
    OmegaConf.set_struct(
        template.training.training_loss.datasets.data,
        False,
    )  # allow new keys under data (e.g. target)
    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, url_dataset


def build_edm_transport_config(
    overrides: list[str],
    testing_modifications: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """Build the EDM entry config with the given Hydra overrides."""
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_edm_transport",
    ):
        template = compose(config_name="transport", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_transport.yaml")
    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications, use_case_modifications)
    OmegaConf.resolve(cfg)
    return cfg, url_dataset


@pytest.fixture(
    params=[[], ["model=graphtransformer_transport_tendency"]],
    ids=["transport_edm_diffusion", "transport_edm_diffusion_tendency"],
)
def edm_transport_config(
    request: pytest.FixtureRequest,
    testing_modifications_with_temp_dir: OmegaConf,
    get_tmp_path: GetTmpPath,
) -> tuple[OmegaConf, str]:
    """The EDM entry config with the state model or, through an override, the tendency model."""
    return build_edm_transport_config(request.param, testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def edm_transport_tendency_config(
    testing_modifications_with_temp_dir: OmegaConf,
    get_tmp_path: GetTmpPath,
) -> tuple[OmegaConf, str]:
    """The tendency variant of ``edm_transport_config``, for tests that cannot use the parametrized fixture."""
    return build_edm_transport_config(
        ["model=graphtransformer_transport_tendency"],
        testing_modifications_with_temp_dir,
        get_tmp_path,
    )


@pytest.fixture
def flow_matching_config(
    testing_modifications_with_temp_dir: OmegaConf,
    get_tmp_path: GetTmpPath,
) -> tuple[OmegaConf, str]:
    """The flow-matching entry config: one dataset, state model."""
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_flow_matching",
    ):
        template = compose(config_name="transport_flow_matching")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_transport.yaml")
    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    return cfg, url_dataset


@pytest.fixture(
    params=[False, True],
    ids=["multi_transport_edm_diffusion", "multi_transport_edm_diffusion_tendency"],
)
def multidatasets_transport_config(
    request: pytest.FixtureRequest,
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    """The two-dataset EDM entry config with the state model or, through an override, the tendency model."""
    is_tendency = request.param
    overrides = ["model=graphtransformer_multi_transport_tendency"] if is_tendency else []

    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_multi_transport",
    ):
        template = compose(config_name="multi_transport", overrides=overrides)

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_multidatasets.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    tmp_dir_dataset_b, url_dataset_b = get_tmp_path(use_case_modifications.system.input.dataset_b)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    use_case_modifications.system.input.dataset_b = str(tmp_dir_dataset_b)

    OmegaConf.set_struct(template.dataloader, False)  # allow thinning in the dataset_config
    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    if is_tendency:
        cfg.task.multistep_input = 3
        cfg.task.multistep_output = 2
    else:
        cfg.task.multistep_input = 2
        cfg.task.multistep_output = 1
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)

    cfg.diagnostics.plot.callbacks = []  # tested in the multidatasets / EDM transport cases
    return cfg, [url_dataset, url_dataset_b]


# tp is learned as a state (model.state_variables), so it needs no tendency statistics.
SPATIAL_DOWNSCALER_TENDENCY_STATISTICS = {
    "mean": {"10u": 0.00436932, "10v": 0.00327185, "2t": 0.0562636},
    "minimum": {"10u": -65.4177, "10v": -80.4492, "2t": -25.248},
    "maximum": {"10u": 69.6479, "10v": 72.633, "2t": 28.5995},
    "stdev": {"10u": 1.3768, "10v": 1.38414, "2t": 1.45},
}


@pytest.fixture
def spatial_downscaler_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
    temporary_directory_for_test_data: TemporaryDirectoryForTestData,
    tmp_path: Path,
) -> tuple[DictConfig, list[str], list[str]]:
    """The spatial downscaler (O48 to O96) with its tendency statistics written to a temporary file.

    Returns the config, the dataset archives to fetch with ``get_test_archive`` and the test-data
    files (the O48 to O96 projection matrix) to fetch with ``get_test_data``. Nothing is downloaded
    here, so the config can be validated offline.
    """
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_spatial_downscaler",
    ):
        template = compose(config_name="spatial_downscaler")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_spatial_downscaler.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    tmp_dir_dataset_lres, url_dataset_lres = get_tmp_path(use_case_modifications.system.input.dataset_lres)
    use_case_modifications.system.input.dataset_lres = str(tmp_dir_dataset_lres)
    path_truncation = use_case_modifications.system.input.truncation
    use_case_modifications.system.input.truncation = temporary_directory_for_test_data(path_truncation)

    tendency_statistics_path = tmp_path / "tendency_statistics.npz"
    np.savez(
        tendency_statistics_path,
        **{key: np.array(values, dtype=object) for key, values in SPATIAL_DOWNSCALER_TENDENCY_STATISTICS.items()},
    )
    use_case_modifications.system.input.tendency_statistics_file = str(tendency_statistics_path)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, [url_dataset, url_dataset_lres], [path_truncation]


@pytest.fixture
def mlflow_dry_run_config(gnn_config: tuple[DictConfig, str], mlflow_server: str) -> tuple[DictConfig, str]:
    cfg, url = gnn_config
    cfg["diagnostics"]["log"]["mlflow"]["enabled"] = True
    cfg["diagnostics"]["log"]["mlflow"]["tracking_uri"] = mlflow_server
    cfg["diagnostics"]["log"]["mlflow"]["offline"] = False
    return cfg, url


@pytest.fixture
def temporal_downscaler_ensemble_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
    get_test_data: GetTestData,
) -> tuple[DictConfig, str]:

    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_temporal_downscaler_ensemble",
    ):
        template = compose(config_name="temporal_downscaler_ensemble")

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_temporal_downscaler_ensemble.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)

    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)
    OmegaConf.resolve(cfg)

    cfg = handle_truncation_matrices(cfg, get_test_data)
    assert isinstance(cfg, DictConfig)

    return cfg, url_dataset


@pytest.fixture
def offset_forecaster_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    cfg, url, _ = build_global_config(
        ["model=graphtransformer"],
        testing_modifications_with_temp_dir,
        get_tmp_path,
    )

    OmegaConf.set_struct(cfg.task, False)
    cfg.task = {
        "_target_": "anemoi.training.tasks.OffsetForecaster",
        "input_offsets": ["-12H", "0H"],
        "output_offsets": ["6H", "12H"],
        "rollout": {
            "start": 2,
            "epoch_increment": 0,
            "maximum": 2,
        },
    }

    return cfg, url


@pytest.fixture
def offset_forecaster_tendency_transport_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """Compose a multi-output tendency transport model using irregular input offsets."""
    with initialize_config_module(
        version_base=None,
        config_module="anemoi.training.config",
        job_name="test_offset_forecaster_tendency_transport",
    ):
        template = compose(config_name="transport", overrides=["model=graphtransformer_transport_tendency"])

    use_case_modifications = OmegaConf.load(CONFIG_DIR / "test_transport.yaml")
    assert isinstance(use_case_modifications, DictConfig)

    tmp_dir_dataset, url_dataset = get_tmp_path(use_case_modifications.system.input.dataset)
    use_case_modifications.system.input.dataset = str(tmp_dir_dataset)
    cfg = OmegaConf.merge(template, testing_modifications_with_temp_dir, use_case_modifications)

    OmegaConf.set_struct(cfg.task, False)
    cfg.task = {
        "_target_": "anemoi.training.tasks.OffsetForecaster",
        "input_offsets": ["-12H", "0H"],
        "output_offsets": ["6H", "12H"],
        "rollout": {
            "start": 1,
            "epoch_increment": 0,
            "maximum": 1,
        },
        "validation_rollout": 1,
    }
    cfg.training.max_epochs = 1
    cfg.dataloader.limit_batches.training = 1
    cfg.dataloader.limit_batches.validation = 1
    cfg.diagnostics.plot.callbacks = []

    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    return cfg, url_dataset


@pytest.fixture(scope="session")
def partial_metadata_schema() -> dict[str, Any]:
    """Defines the expected structure of the metadata dictionary produced by the trainer.

    We only check a partial schema here, since we are in the process of consolidating the metadata structure
    and content.
    The goal is to prevent regressions in the metadata structure we are establishing for anemoi-inference
    while allowing flexibility in the rest of the metadata content and structure as we iterate towards
    a complete schema.
    After the consolidation is complete, we can migrate to a complete schema and potentially
    use pydantic for validation.
    Before making changes to the partial schema below, check whether the change is compatible with anemoi-inference.
    """
    return {
        "version": None,
        "config": None,
        "seed": None,
        "base_seed": None,
        "run_id": None,
        "dataset": None,
        "data_indices": None,
        "provenance_training": None,
        "timestamp": None,
        "metadata_inference": {
            "seed": None,
            "base_seed": None,
            "run_id": None,
            "dataset_names": list,  # list of datasets
            "task": None,
            "__datasets__": {  # schema applied to each dataset entry
                "data_type": None,
                "grid_size": None,
                "timesteps": {
                    "relative_date_indices_training": None,
                    "input_relative_date_indices": None,
                    "output_relative_date_indices": None,
                    "timestep": None,
                    # extra entries populated by offset-forecaster only
                    "input_offsets": None,
                    "output_offsets": None,
                    "rollout_shift": None,
                    "advance_map": None,
                },
                "data_indices": {
                    "input": None,
                    "output": None,
                },
                "variable_types": {
                    "forcing": None,
                    "target": None,
                    "prognostic": None,
                    "diagnostic": None,
                },
            },
        },
    }
