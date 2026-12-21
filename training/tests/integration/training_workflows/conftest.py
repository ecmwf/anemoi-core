# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from dataclasses import dataclass, replace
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

# Imputes 2t with a constant (no default imputation), so that the global config tests an imputer.
CONSTANT_IMPUTER = {
    "data": {
        "datasets": {
            "data": {
                "processors": {
                    "const_imputer": {
                        "_target_": "anemoi.models.preprocessing.imputer.ConstantImputer",
                        "config": {"default": "none", 0: ["2t"]},
                    },
                },
            },
        },
    },
}


@dataclass(frozen=True)
class ConfigRecipe:
    """The configs that a test config is composed of.

    The ``template`` from ``anemoi.training.config``, composed with the Hydra ``overrides``, is merged
    with ``testing_modifications.yaml``, the test's output directory and then the ``overlays``, in order.

    Attributes
    ----------
    template : str
        Name of the config in ``anemoi.training.config``.
    overlays : tuple[str | dict, ...]
        File names in ``CONFIG_DIR`` or inline configs, merged in order.
    plots : bool
        Whether the config keeps the plot callbacks of its template and overlays; ``False`` removes them.
    overrides : tuple[str, ...]
        Hydra overrides of the template.
    datasets : tuple[str, ...]
        Keys of ``system.input`` with dataset URLs, replaced by the local paths the datasets are fetched to.
    unlocked : tuple[str, ...]
        Template paths at which the overlays may add new keys.
    """

    template: str
    overlays: tuple[str | dict, ...]
    plots: bool
    overrides: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ("dataset",)
    unlocked: tuple[str, ...] = ()

    def with_overrides(self, *overrides: str) -> "ConfigRecipe":
        """Return the recipe with additional Hydra overrides."""
        return replace(self, overrides=self.overrides + overrides)


# The test configs, one per use case. The fixtures below add the steps that are not plain config merges.
GLOBAL = ConfigRecipe("config", ("test_global.yaml", CONSTANT_IMPUTER), plots=True, unlocked=("data",))
SINGLE_DATASET = ConfigRecipe("config", ("test_global.yaml",), plots=False)
HIERARCHICAL = ConfigRecipe("hierarchical", ("test_global.yaml",), plots=False)
POINT_WISE = ConfigRecipe("point_wise", ("test_global.yaml",), plots=False)
STRETCHED = ConfigRecipe("stretched", ("test_stretched.yaml",), plots=True, datasets=("dataset", "forcing_dataset"))
MULTIDATASETS = ConfigRecipe(
    "multi",
    ("test_multidatasets.yaml",),
    plots=True,
    datasets=("dataset", "dataset_b"),
    unlocked=("dataloader",),  # thinning in the dataset_config
)
MULTIDOMAIN = ConfigRecipe(
    "multidomain",
    ("test_multidomain.yaml",),
    plots=False,
    datasets=("dataset", "forcing_dataset"),
)
LAM = ConfigRecipe("lam", ("test_lam.yaml",), plots=True, datasets=("dataset", "forcing_dataset"))
ENSEMBLE = ConfigRecipe(
    "ensemble_crps",
    ("test_ensemble_crps.yaml",),
    plots=True,
    overrides=("model=graphtransformer_ens", "graph=multi_scale"),
)
AUTOENCODER = ConfigRecipe("autoencoder", ("test_autoencoder.yaml",), plots=True)
TEMPORAL_DOWNSCALER = ConfigRecipe("temporal_downscaler", ("test_temporal_downscaler.yaml",), plots=False)
TEMPORAL_DOWNSCALER_ENSEMBLE = replace(TEMPORAL_DOWNSCALER, template="temporal_downscaler_ensemble")
IMERG_TARGET = ConfigRecipe(
    "config",
    ("test_filtering.yaml",),
    plots=True,
    unlocked=("data", "training.training_loss.datasets.data"),  # the imerg target and its loss
)
EDM_TRANSPORT = ConfigRecipe("transport", ("test_transport.yaml",), plots=True)
EDM_TRANSPORT_TENDENCY = replace(EDM_TRANSPORT, plots=False).with_overrides("model=graphtransformer_transport_tendency")
FLOW_MATCHING = ConfigRecipe("transport_flow_matching", ("test_transport.yaml",), plots=True)
MULTIDATASETS_TRANSPORT = ConfigRecipe(
    "multi_transport",
    ("test_multidatasets.yaml",),
    plots=False,
    datasets=("dataset", "dataset_b"),
    unlocked=("dataloader",),  # thinning in the dataset_config
)
# The plot callbacks come from the template.
SPATIAL_DOWNSCALER = ConfigRecipe(
    "spatial_downscaler",
    ("test_spatial_downscaler.yaml",),
    plots=True,
    datasets=("dataset", "dataset_lres"),
)


def without_plot_callbacks(cfg: DictConfig) -> DictConfig:
    """Remove all plot callbacks from ``cfg``, in place, and return it."""
    cfg.diagnostics.plot.callbacks = []
    return cfg


def compose_test_config(
    recipe: ConfigRecipe,
    testing_modifications: DictConfig,
    get_tmp_path: GetTmpPath,
    *extra_overlays: dict | DictConfig,
) -> tuple[DictConfig, list[str]]:
    """Compose and resolve the test config of ``recipe``.

    Parameters
    ----------
    recipe : ConfigRecipe
        The configs to compose.
    testing_modifications : DictConfig
        The modifications shared by all tests, including the test's output directory.
    get_tmp_path : GetTmpPath
        Maps a dataset URL to the local path that the dataset is fetched to.
    *extra_overlays : dict | DictConfig
        Configs merged after the recipe's overlays, for values only known at test time.

    Returns
    -------
    tuple[DictConfig, list[str]]
        The resolved config and the URLs of the dataset archives, in the order of ``recipe.datasets``.
    """
    with initialize_config_module(version_base=None, config_module="anemoi.training.config", job_name="test_config"):
        template = compose(config_name=recipe.template, overrides=list(recipe.overrides))
    for path in recipe.unlocked:
        OmegaConf.set_struct(OmegaConf.select(template, path), False)

    overlays = [OmegaConf.load(CONFIG_DIR / o) if isinstance(o, str) else OmegaConf.create(o) for o in recipe.overlays]
    cfg = OmegaConf.merge(template, testing_modifications, *overlays)

    urls = []
    for key in recipe.datasets:
        tmp_dir_dataset, url_dataset = get_tmp_path(cfg.system.input[key])
        cfg.system.input[key] = str(tmp_dir_dataset)
        urls.append(url_dataset)

    cfg = OmegaConf.merge(cfg, *extra_overlays)
    OmegaConf.resolve(cfg)
    assert isinstance(cfg, DictConfig)

    if not recipe.plots:
        without_plot_callbacks(cfg)
    assert bool(cfg.diagnostics.plot.callbacks) == recipe.plots, f"{recipe.template}: expected plots={recipe.plots}"
    return cfg, urls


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


def build_global_test_config(
    model: str,
    testing_modifications: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """Build the global test config: multistep input and output, with a time-step loss scaler."""
    cfg, (url,) = compose_test_config(GLOBAL.with_overrides(f"model={model}"), testing_modifications, get_tmp_path)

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
    return cfg, url


@pytest.fixture(params=["gnn", "graphtransformer"])
def global_config(
    request: pytest.FixtureRequest,
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str, str]:
    """The global test config for each model; also returns the model."""
    cfg, url = build_global_test_config(request.param, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url, request.param


@pytest.fixture
def global_gnn_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """``global_config[gnn]``, for tests that cannot use the parametrized fixture."""
    return build_global_test_config("gnn", testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def global_graphtransformer_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """``global_config[graphtransformer]``, for tests that cannot use the parametrized fixture."""
    return build_global_test_config("graphtransformer", testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def stretched_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    return compose_test_config(STRETCHED, testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def multidatasets_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    cfg, urls = compose_test_config(MULTIDATASETS, testing_modifications_with_temp_dir, get_tmp_path)
    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, urls


@pytest.fixture
def multidomain_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    return compose_test_config(MULTIDOMAIN, testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def lam_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    cfg, urls = compose_test_config(LAM, testing_modifications_with_temp_dir, get_tmp_path)
    # The 'auto' neighbour search uses pyg-lib when it is installed and sklearn otherwise, and the two
    # can select different edges on the cutout grid. The edges size trainable parameters, so pin the
    # backend for the graph to match the existing LAM checkpoint wherever the tests run.
    with open_dict(cfg):
        for edge in cfg.graph.edges:
            for builder in edge.edge_builders:
                if builder._target_.endswith(("CutOffEdges", "KNNEdges")):
                    builder.backend = "sklearn"
    return cfg, urls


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
    without_plot_callbacks(cfg)  # plotting is tested in the lam training cycle test
    return cfg, urls


@pytest.fixture
def ensemble_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
    get_test_data: GetTestData,
) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(ENSEMBLE, testing_modifications_with_temp_dir, get_tmp_path)
    cfg = handle_truncation_matrices(cfg, get_test_data)
    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, url


@pytest.fixture
def ensemble_graph_multiscale_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    recipe = replace(ENSEMBLE, plots=False)
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    multiscale_config = {
        "num_scales": 4,
        "base_num_nearest_neighbours": 16,
        "base_sigma": 0.01570,
        "scale_factor": 2,
    }
    cfg.training.training_loss.datasets.data.weights = [1.0, 1.0, 1.0, 1.0, 1.0]
    cfg.training.training_loss.datasets.data.multiscale_config = multiscale_config
    cfg.training.validation_metrics.datasets.data.multiscale.weights = [1.0, 1.0, 1.0, 1.0, 1.0]
    cfg.training.validation_metrics.datasets.data.multiscale.multiscale_config = multiscale_config
    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, url


@pytest.fixture
def ensemble_truncated_connection_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    recipe = replace(ENSEMBLE, plots=False)
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    cfg.training.training_loss.datasets.data.multiscale_config = None
    cfg.training.training_loss.datasets.data.weights = [1.0]
    cfg.training.validation_metrics.datasets.data.multiscale.multiscale_config = None
    cfg.training.validation_metrics.datasets.data.multiscale.weights = [1.0]
    cfg.model.residual = {
        "_target_": "anemoi.models.layers.residual.TruncatedConnection",
        "truncation_config": {
            "grid": "o32",
            "num_nearest_neighbours": 3,
            "sigma": 1.0,
        },
    }
    cfg.task.multistep_input = 3
    cfg.task.multistep_output = 2
    return cfg, url


@pytest.fixture
def hierarchical_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    return compose_test_config(HIERARCHICAL, testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def point_wise_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(POINT_WISE, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def autoencoder_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    return compose_test_config(AUTOENCODER, testing_modifications_with_temp_dir, get_tmp_path)


@pytest.fixture
def gnn_config(testing_modifications_with_temp_dir: DictConfig, get_tmp_path: GetTmpPath) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(SINGLE_DATASET, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def graphtransformer_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    recipe = SINGLE_DATASET.with_overrides("model=graphtransformer")
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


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
    "temporal_downscaler_ensemble": (
        "temporal_downscaler_ensemble_config",
        "testing-checkpoint-temporal-downscaler-2026-12-18.ckpt",
    ),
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
    """The deterministic temporal downscaling model with multiple output steps."""
    cfg, (url,) = compose_test_config(TEMPORAL_DOWNSCALER, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def imerg_target_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(IMERG_TARGET, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture(
    params=[True, False],
    ids=["transport_edm_diffusion", "transport_edm_diffusion_tendency"],
)
def edm_transport_config(
    request: pytest.FixtureRequest,
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The EDM entry config with the state model or, through an override, the tendency model.

    Only the state model plots: the tendency model has the same plot callbacks.
    """
    is_state = request.param
    recipe = EDM_TRANSPORT if is_state else EDM_TRANSPORT_TENDENCY
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def edm_transport_tendency_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The tendency variant of ``edm_transport_config``, for tests that cannot use the parametrized fixture."""
    cfg, (url,) = compose_test_config(EDM_TRANSPORT_TENDENCY, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def flow_matching_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The flow-matching entry config: one dataset, state model."""
    cfg, (url,) = compose_test_config(FLOW_MATCHING, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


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
    recipe = MULTIDATASETS_TRANSPORT
    if is_tendency:
        recipe = recipe.with_overrides("model=graphtransformer_multi_transport_tendency")
    cfg, urls = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    if is_tendency:
        cfg.task.multistep_input = 3
        cfg.task.multistep_output = 2
    else:
        cfg.task.multistep_input = 2
        cfg.task.multistep_output = 1
    return cfg, urls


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
    path_truncation = OmegaConf.load(CONFIG_DIR / "test_spatial_downscaler.yaml").system.input.truncation

    tendency_statistics_path = tmp_path / "tendency_statistics.npz"
    np.savez(
        tendency_statistics_path,
        **{key: np.array(values, dtype=object) for key, values in SPATIAL_DOWNSCALER_TENDENCY_STATISTICS.items()},
    )
    local_inputs = {
        "system": {
            "input": {
                "truncation": temporary_directory_for_test_data(path_truncation),
                "tendency_statistics_file": str(tendency_statistics_path),
            },
        },
    }
    cfg, urls = compose_test_config(
        SPATIAL_DOWNSCALER,
        testing_modifications_with_temp_dir,
        get_tmp_path,
        local_inputs,
    )
    return cfg, urls, [path_truncation]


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
) -> tuple[DictConfig, str]:
    """The ensemble temporal downscaling model with multiple output steps."""
    cfg, (url,) = compose_test_config(TEMPORAL_DOWNSCALER_ENSEMBLE, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def offset_forecaster_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    recipe = replace(GLOBAL, plots=False).with_overrides("model=graphtransformer")
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)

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
    cfg, (url,) = compose_test_config(EDM_TRANSPORT_TENDENCY, testing_modifications_with_temp_dir, get_tmp_path)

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
    return cfg, url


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
