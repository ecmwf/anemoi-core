# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os

# Use non-GUI backend before any test (or plot) code imports matplotlib.
# Avoids slow backend probing (Tk/Qt) in headless/CI and speeds up plotting tests.
import matplotlib as mpl

mpl.use("Agg")

# Newer mlflow releases put the filesystem tracking backend ("./mlruns") in maintenance
# mode and raise unless this opt-out is set; the offline logger tests depend on the
# file store. Set before any test code imports mlflow.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from typing import Any

import numpy as np
import pytest
from _pytest.fixtures import SubRequest
from omegaconf import DictConfig
from torch_geometric.data import HeteroData

pytest_plugins = "anemoi.utils.testing"

PYTEST_MARKED_TESTS = [
    "multigpu",
    "mlflow",
    "metadata",
]


@pytest.fixture
def config(request: SubRequest) -> DictConfig:
    from hydra import compose, initialize_config_module

    overrides = request.param
    with initialize_config_module(version_base=None, config_module="anemoi.training.config"):
        # config is relative to a module
        return compose(config_name="debug", overrides=overrides)


@pytest.fixture
def datamodule():  # noqa: ANN201
    """Lazy-load AnemoiDatasetsDataModule to avoid expensive import at test collection time."""
    from hydra import compose, initialize_config_module

    from anemoi.training.data.datamodule import AnemoiDatasetsDataModule

    with initialize_config_module(version_base=None, config_module="anemoi.training.config"):
        # config is relative to a module
        cfg = compose(config_name="config")
    return AnemoiDatasetsDataModule(cfg)


@pytest.fixture
def graph_with_nodes() -> HeteroData:
    """Graph with 12 nodes."""
    import torch
    from torch_geometric.data import HeteroData

    lats = [-0.15, 0, 0.15]
    lons = [0, 0.25, 0.5, 0.75]
    coords = np.array([[lat, lon] for lat in lats for lon in lons])
    graph = HeteroData()
    graph["test_nodes"].x = 2 * torch.pi * torch.tensor(coords)
    graph["test_nodes"].test_attr = (torch.tensor(coords) ** 2).sum(1)
    graph["test_nodes"].mask = torch.tensor([True] * len(coords))
    return graph


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--multigpu",
        action="store_true",
        dest="multigpu",
        default=False,
        help="enable tests marked as requiring multiple GPUs",
    )
    parser.addoption(
        "--mlflow",
        action="store_true",
        dest="mlflow",
        default=False,
        help="enable tests marked as requiring MLFlow test server",
    )
    parser.addoption(
        "--metadata",
        action="store_true",
        dest="metadata",
        default=False,
        help="enable tests marked as testing metadata reading",
    )
    parser.addoption(
        "--mlflow-server",
        dest="mlflow_server",
        default=None,
        help="MLFlow server for tests requiring MLFlow (only if --mlflow is set)",
    )
    parser.addoption(
        "--accuracy-reference-id",
        dest="accuracy_reference_id",
        default="",
        help="MLflow run ID to compare the accuracy test against (empty: use the hard-coded reference)",
    )
    parser.addoption(
        "--update-reference",
        action="store_true",
        dest="update_reference",
        default=False,
        help=(
            "make passed benchmark runs on main reference runs, and prune old MLflow runs "
            "(only for the nightly CI workflow)"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    # Fail at startup rather than hours into the run: an unset MLFLOW_TEST_URL in CI
    # expands to an empty --mlflow-server, which only surfaces as an opaque
    # "URL must be provided if authentication is enabled." once an MLFlow test is reached.
    if config.getoption("mlflow") and not config.getoption("mlflow_server"):
        msg = "MLFlow server must be provided via --mlflow-server when using --mlflow"
        raise pytest.UsageError(msg)


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    # The multi-GPU tests run under srun with one process per GPU: no xdist workers with -n logical (pytest.ini).
    if config.getoption("--multigpu"):
        return 0
    return None


@pytest.fixture
def mlflow_server(pytestconfig: Any) -> str:
    return pytestconfig.getoption("mlflow_server")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Automatically skip PYTEST_MARKED_TESTS unless options are used in CLI."""
    for option_name in PYTEST_MARKED_TESTS:
        if not config.getoption(f"--{option_name}"):
            skip_marker = pytest.mark.skip(
                reason=f"Skipping tests requiring {option_name}, use --{option_name} to enable",
            )
            for item in items:
                if item.get_closest_marker(option_name):
                    item.add_marker(skip_marker)
