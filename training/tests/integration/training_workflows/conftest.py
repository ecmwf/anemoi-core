# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from dataclasses import dataclass, replace
from importlib.resources import files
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

    def with_overlays(self, *overlays: str | dict) -> "ConfigRecipe":
        """Return the recipe with additional overlays, merged after its own."""
        return replace(self, overlays=self.overlays + overlays)

    def without_plots(self) -> "ConfigRecipe":
        """Return the recipe without plot callbacks."""
        return replace(self, plots=False)


# Inline overlays, for modifications shared by several recipes or too small for a file.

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

MULTISTEP = {"task": {"multistep_input": 3, "multistep_output": 2}}

# Weights the two output steps of MULTISTEP differently in the loss.
OUTPUT_STEP_SCALER = {
    "training": {
        "scalers": {
            "datasets": {
                "data": {
                    "output_steps": {
                        "_target_": "anemoi.training.losses.scalers.TimeStepScaler",
                        "norm": "unit-sum",
                        "weights": [1.0, 2.0],
                    },
                },
            },
        },
        "training_loss": {
            "datasets": {"data": {"scalers": ["pressure_level", "general_variable", "node_weights", "output_steps"]}},
        },
    },
}

ONE_BATCH_ONE_EPOCH = {
    "training": {"max_epochs": 1},
    "dataloader": {"limit_batches": {"training": 1, "validation": 1}},
}


# The test configs, one per use case. The fixtures below add the steps that are not plain config merges.
# Plotting is tested once per use case and output layout; the other configs remove the plot callbacks.
GLOBAL = ConfigRecipe(
    "config",
    ("test_global.yaml", CONSTANT_IMPUTER, MULTISTEP, OUTPUT_STEP_SCALER),
    plots=True,
    unlocked=("data", "training.scalers.datasets.data"),
)
SINGLE_DATASET = ConfigRecipe("config", ("test_global.yaml",), plots=False)
HIERARCHICAL = ConfigRecipe("hierarchical", ("test_global.yaml",), plots=False)
POINT_WISE = ConfigRecipe("point_wise", ("test_global.yaml",), plots=False)
AUTOENCODER = ConfigRecipe("autoencoder", ("test_autoencoder.yaml",), plots=True)
IMERG_TARGET = ConfigRecipe(
    "config",
    ("test_filtering.yaml",),
    plots=True,
    unlocked=("data", "training.training_loss.datasets.data"),  # the imerg target and its loss
)
STRETCHED = ConfigRecipe("stretched", ("test_stretched.yaml",), plots=True, datasets=("dataset", "forcing_dataset"))
MULTIDOMAIN = ConfigRecipe(
    "multidomain",
    ("test_multidomain.yaml",),
    plots=False,
    datasets=("dataset", "forcing_dataset"),
)
LAM = ConfigRecipe("lam", ("test_lam.yaml",), plots=True, datasets=("dataset", "forcing_dataset"))
MULTIDATASETS = ConfigRecipe(
    "multi",
    ("test_multidatasets.yaml", MULTISTEP),
    plots=True,
    datasets=("dataset", "dataset_b"),
    unlocked=("dataloader",),  # thinning in the dataset_config
)
ENSEMBLE = ConfigRecipe(
    "ensemble_crps",
    ("test_ensemble_crps.yaml", MULTISTEP),
    plots=True,
    overrides=("model=graphtransformer_ens", "graph=multi_scale"),
)
EDM_TRANSPORT = ConfigRecipe("transport", ("test_transport.yaml",), plots=True)
EDM_TRANSPORT_TENDENCY = EDM_TRANSPORT.without_plots().with_overrides("model=graphtransformer_transport_tendency")
FLOW_MATCHING = ConfigRecipe("transport_flow_matching", ("test_transport.yaml",), plots=True)
MULTIDATASETS_TRANSPORT = ConfigRecipe(
    "multi_transport",
    ("test_multidatasets.yaml",),
    plots=False,
    datasets=("dataset", "dataset_b"),
    unlocked=("dataloader",),  # thinning in the dataset_config
)
MULTIDATASETS_TRANSPORT_TENDENCY = MULTIDATASETS_TRANSPORT.with_overrides(
    "model=graphtransformer_multi_transport_tendency",
).with_overlays(MULTISTEP)
# The offset-forecaster task replaces the task of the template, see with_offset_forecaster_task.
OFFSET_FORECASTER = ConfigRecipe(
    "config",
    ("test_global.yaml", CONSTANT_IMPUTER),
    plots=False,
    overrides=("model=graphtransformer",),
    unlocked=("data",),
)
OFFSET_FORECASTER_TENDENCY_TRANSPORT = EDM_TRANSPORT_TENDENCY.with_overlays(ONE_BATCH_ONE_EPOCH)
TEMPORAL_DOWNSCALER = ConfigRecipe("temporal_downscaler", ("test_temporal_downscaler.yaml",), plots=False)
TEMPORAL_DOWNSCALER_ENSEMBLE = replace(TEMPORAL_DOWNSCALER, template="temporal_downscaler_ensemble")
# The plot callbacks come from the template.
SPATIAL_DOWNSCALER = ConfigRecipe(
    "spatial_downscaler",
    ("test_spatial_downscaler.yaml",),
    plots=True,
    datasets=("dataset", "dataset_lres"),
)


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


# Modifications that replace a part of a composed config. A merge would keep the keys of the replaced part.


def without_plot_callbacks(cfg: DictConfig) -> DictConfig:
    """Remove all plot callbacks from ``cfg``, in place, and return it."""
    cfg.diagnostics.plot.callbacks = []
    return cfg


def with_offset_forecaster_task(cfg: DictConfig, rollout: int, **task_options: Any) -> DictConfig:
    """Replace the task of ``cfg``, in place, by an offset forecaster with a fixed rollout, and return it."""
    cfg.task = {
        "_target_": "anemoi.training.tasks.OffsetForecaster",
        "input_offsets": ["-12H", "0H"],
        "output_offsets": ["6H", "12H"],
        "rollout": {"start": rollout, "epoch_increment": 0, "maximum": rollout},
        **task_options,
    }
    return cfg


def with_multiscale_loss(cfg: DictConfig, multiscale_config: dict | None, weights: list[float]) -> DictConfig:
    """Set the scales of the multiscale training loss and validation metric of ``cfg``, in place, and return it."""
    for loss in (cfg.training.training_loss.datasets.data, cfg.training.validation_metrics.datasets.data.multiscale):
        loss.multiscale_config = multiscale_config
        loss.weights = weights
    return cfg


def pin_neighbour_search_backend(cfg: DictConfig, backend: str) -> DictConfig:
    """Set the neighbour search ``backend`` of the cut-off and KNN edges of ``cfg``, in place, and return it."""
    with open_dict(cfg):
        for edge in cfg.graph.edges:
            for builder in edge.edge_builders:
                if builder._target_.endswith(("CutOffEdges", "KNNEdges")):
                    builder.backend = backend
    return cfg


@pytest.fixture
def testing_modifications_with_temp_dir(config_with_tempdir: DictConfig) -> DictConfig:
    testing_modifications = OmegaConf.load(CONFIG_DIR / "testing_modifications.yaml")
    testing_modifications_with_tempdir = OmegaConf.merge(testing_modifications, config_with_tempdir)

    assert isinstance(testing_modifications_with_tempdir, DictConfig)
    return testing_modifications_with_tempdir


# Global forecasters


@pytest.fixture(params=["gnn", "graphtransformer"])
def global_config(
    request: pytest.FixtureRequest,
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str, str]:
    """The global test config for each model; also returns the model."""
    recipe = GLOBAL.with_overrides(f"model={request.param}")
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url, request.param


@pytest.fixture
def global_gnn_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """``global_config[gnn]``, for tests that cannot use the parametrized fixture."""
    recipe = GLOBAL.with_overrides("model=gnn")
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def global_graphtransformer_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """``global_config[graphtransformer]``, for tests that cannot use the parametrized fixture."""
    recipe = GLOBAL.with_overrides("model=graphtransformer")
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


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


@pytest.fixture(
    params=[
        ["config_validation=True", "diagnostics.log.mlflow.enabled=True", "diagnostics.log.mlflow.offline=True"],
        ["config_validation=True", "diagnostics.log.mlflow.enabled=False"],
        ["config_validation=False", "diagnostics.log.mlflow.enabled=True", "diagnostics.log.mlflow.offline=True"],
        ["config_validation=False", "diagnostics.log.mlflow.enabled=False"],
    ],
    ids=["pydantic_MLflow", "pydantic_no_MLflow", "no_pydantic_MLflow", "no_pydantic_no_MLflow"],
)
def gnn_config_mlflow(request: pytest.FixtureRequest, gnn_config: tuple[DictConfig, str]) -> DictConfig:
    cfg, _ = gnn_config
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(request.param))
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.fixture
def gnn_config_with_rollout(gnn_config: tuple[DictConfig, str]) -> tuple[DictConfig, str]:
    cfg, url = gnn_config
    cfg.task.rollout = {"start": 1, "epoch_increment": 1, "maximum": 4}
    return cfg, url


@pytest.fixture
def mlflow_dry_run_config(gnn_config: tuple[DictConfig, str], mlflow_server: str) -> tuple[DictConfig, str]:
    cfg, url = gnn_config
    cfg.diagnostics.log.mlflow.enabled = True
    cfg.diagnostics.log.mlflow.tracking_uri = mlflow_server
    cfg.diagnostics.log.mlflow.offline = False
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
def imerg_target_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(IMERG_TARGET, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


# Regional and multi-domain forecasters


@pytest.fixture
def stretched_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    return compose_test_config(STRETCHED, testing_modifications_with_temp_dir, get_tmp_path)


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
    pin_neighbour_search_backend(cfg, "sklearn")
    return cfg, urls


@pytest.fixture
def lam_config_with_graph(
    lam_config: tuple[DictConfig, list[str]],
    get_test_data: GetTestData,
) -> tuple[DictConfig, list[str]]:
    cfg, urls = lam_config
    cfg.graph = OmegaConf.load(files("anemoi.training.config") / "graph" / "existing.yaml")
    url_graph = "anemoi-integration-tests/training/graphs/lam-graph-2026-02-19.pt"
    cfg.system.input.graph = Path(get_test_data(url_graph))
    without_plot_callbacks(cfg)  # plotting is tested in the lam training cycle test
    return cfg, urls


@pytest.fixture
def multidatasets_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, list[str]]:
    return compose_test_config(MULTIDATASETS, testing_modifications_with_temp_dir, get_tmp_path)


# Ensemble forecasters


@pytest.fixture
def ensemble_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
    get_test_data: GetTestData,
) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(ENSEMBLE, testing_modifications_with_temp_dir, get_tmp_path)
    cfg = handle_truncation_matrices(cfg, get_test_data)
    return cfg, url


@pytest.fixture
def ensemble_graph_multiscale_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The ensemble config with a multiscale loss whose scales are computed from the graph."""
    recipe = ENSEMBLE.without_plots()
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    multiscale_config = {"num_scales": 4, "base_num_nearest_neighbours": 16, "base_sigma": 0.01570, "scale_factor": 2}
    with_multiscale_loss(cfg, multiscale_config, weights=[1.0] * 5)
    return cfg, url


@pytest.fixture
def ensemble_truncated_connection_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The ensemble config with a truncated residual connection and a single-scale loss."""
    recipe = ENSEMBLE.without_plots()
    cfg, (url,) = compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)
    with_multiscale_loss(cfg, multiscale_config=None, weights=[1.0])
    cfg.model.residual = {
        "_target_": "anemoi.models.layers.residual.TruncatedConnection",
        "truncation_config": {"grid": "o32", "num_nearest_neighbours": 3, "sigma": 1.0},
    }
    return cfg, url


# Transport (diffusion and flow-matching) models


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
    recipe = MULTIDATASETS_TRANSPORT_TENDENCY if is_tendency else MULTIDATASETS_TRANSPORT
    return compose_test_config(recipe, testing_modifications_with_temp_dir, get_tmp_path)


# Offset forecasters


@pytest.fixture
def offset_forecaster_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    cfg, (url,) = compose_test_config(OFFSET_FORECASTER, testing_modifications_with_temp_dir, get_tmp_path)
    with_offset_forecaster_task(cfg, rollout=2)
    return cfg, url


@pytest.fixture
def offset_forecaster_tendency_transport_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """A multi-output tendency transport model using irregular input offsets."""
    cfg, (url,) = compose_test_config(
        OFFSET_FORECASTER_TENDENCY_TRANSPORT,
        testing_modifications_with_temp_dir,
        get_tmp_path,
    )
    with_offset_forecaster_task(cfg, rollout=1, validation_rollout=1)
    return cfg, url


# Downscalers


@pytest.fixture
def temporal_downscaler_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The deterministic temporal downscaling model with multiple output steps."""
    cfg, (url,) = compose_test_config(TEMPORAL_DOWNSCALER, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


@pytest.fixture
def temporal_downscaler_ensemble_config(
    testing_modifications_with_temp_dir: DictConfig,
    get_tmp_path: GetTmpPath,
) -> tuple[DictConfig, str]:
    """The ensemble temporal downscaling model with multiple output steps."""
    cfg, (url,) = compose_test_config(TEMPORAL_DOWNSCALER_ENSEMBLE, testing_modifications_with_temp_dir, get_tmp_path)
    return cfg, url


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


# Existing checkpoints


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
    # Trained with the former temporal_downscaler_config, which matched temporal_downscaler_ensemble_config.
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
) -> tuple[DictConfig, str]:
    """``global_config`` resuming a run from the existing checkpoint of its model."""
    cfg, url, model = global_config
    _, checkpoint_name = EXISTING_CHECKPOINTS[model]
    existing_ckpt = get_test_data(f"{EXISTING_CHECKPOINTS_DIR}/{checkpoint_name}")
    stage_existing_checkpoint(cfg, existing_ckpt, migrator)
    return cfg, url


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
