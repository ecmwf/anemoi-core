# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import Any

import pytest
import torch
from _pytest.fixtures import SubRequest
from omegaconf import DictConfig
from torch_geometric.data import HeteroData

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.loss import get_metric_ranges
from anemoi.training.losses.scalers import create_scalers
from anemoi.training.losses.scalers.base_scaler import BaseUpdatingScaler
from anemoi.training.losses.scalers.spectral import SpectralDimensionScaler
from anemoi.training.losses.scalers.variable_tendency import BaseTendencyScaler
from anemoi.training.losses.scalers.variable_tendency import StdevTendencyScaler
from anemoi.training.losses.scalers.variable_tendency import VarTendencyScaler
from anemoi.training.utils.enums import TensorDim
from anemoi.training.utils.index_space import IndexSpace
from anemoi.training.utils.masks import NoOutputMask
from anemoi.training.utils.variables_metadata import ExtractVariableGroupAndLevel
from anemoi.transform.variables import Variable


@pytest.fixture
def fake_data(
    request: SubRequest,
) -> tuple[DictConfig, IndexCollection, dict[str, list[float]], dict[str, dict[str, list[float]] | list[str]]]:
    config = DictConfig(
        {
            "data": {
                "forcing": ["x"],
                "diagnostic": ["z", "q"],
            },
            "training": {
                "training_loss": {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "scalers": ["general_variable", "additional_scaler"],
                },
                "variable_groups": {
                    "default": "sfc",
                    "pl": ["y"],
                },
                "multistep_output": [0, 1, 3, 6, 12],
                "scalers": {
                    "builders": {
                        "additional_scaler": request.param,
                        "general_variable": {
                            "_target_": "anemoi.training.losses.scalers.GeneralVariableLossScaler",
                            "weights": {
                                "default": 1,
                                "z": 0.1,
                                "other": 100,
                                "y": 0.5,
                            },
                        },
                    },
                },
                "metrics": ["other", "y_850"],
            },
        },
    )
    name_to_index = {"x": 0, "y_50": 1, "y_500": 2, "y_850": 3, "z": 5, "q": 4, "other": 6, "d": 7}
    data_indices = IndexCollection(data_config=config.data, name_to_index=name_to_index)
    statistics = {"stdev": [0.0, 10.0, 10, 10, 7.0, 3.0, 1.0, 2.0, 3.5]}
    statistics_tendencies = {
        "lead_times": ["6h", "12h"],
        "6h": {"stdev": [0.0, 5, 5, 5, 4.0, 7.5, 8.6, 1, 10]},
        "12h": {"stdev": [0.0, 2, 2, 2, 8.0, 9.0, 4.0, 2, 10]},
    }
    return config, data_indices, statistics, statistics_tendencies


@pytest.fixture
def fake_data_no_param() -> tuple[
    DictConfig,
    IndexCollection,
    dict[str, list[float]],
    dict[str, dict[str, list[float]] | list[str]],
]:
    config = DictConfig(
        {
            "data": {
                "forcing": ["x"],
                "diagnostic": ["z", "q"],
            },
            "training": {
                "training_loss": {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "scalers": ["variable_masking"],
                },
                "variable_groups": {
                    "default": "sfc",
                    "pl": ["y"],
                },
                "scalers": {
                    "builders": {
                        "variable_masking": {
                            "_target_": "anemoi.training.losses.scalers.VariableMaskingLossScaler",
                            "variables": ["z", "other", "q"],
                        },
                    },
                },
            },
            "metrics": [],
        },
    )
    name_to_index = {"x": 0, "y_50": 1, "y_500": 2, "y_850": 3, "z": 5, "q": 4, "other": 6, "d": 7}
    data_indices = IndexCollection(data_config=config.data, name_to_index=name_to_index)
    statistics = {"stdev": [0.0, 10.0, 10, 10, 7.0, 3.0, 1.0, 2.0, 3.5]}
    statistics_tendencies = {
        "lead_times": ["6h"],
        "6h": {"stdev": [0.0, 5, 5, 5, 4.0, 7.5, 8.6, 1, 10]},
    }
    return config, data_indices, statistics, statistics_tendencies


@pytest.fixture
def fake_data_variable_groups() -> tuple[
    DictConfig,
    IndexCollection,
    dict[str, list[float]],
    dict[str, dict[str, list[float]] | list[str]],
    dict[str, dict[str, str | int]],
    torch.Tensor,
]:
    config = DictConfig(
        {
            "data": {
                "forcing": ["x"],
                "diagnostic": ["z", "q"],
            },
            "training": {
                "training_loss": {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "scalers": ["general_variable", "scaler_l50", "scaler_l"],
                },
                "variable_groups": {
                    "default": "sfc",
                    "l_50": {"param": ["y"], "level": [50]},
                    "l": {"param": ["y"], "level": [500, 850]},
                },
                "scalers": {
                    "builders": {
                        "scaler_l50": {
                            "_target_": "anemoi.training.losses.scalers.ReluVariableLevelScaler",
                            "group": "l_50",
                            "y_intercept": 0.0,
                            "slope": 0.0,
                        },
                        "scaler_l": {
                            "_target_": "anemoi.training.losses.scalers.ReluVariableLevelScaler",
                            "group": "l",
                            "y_intercept": 2.0,
                            "slope": 0.0,
                        },
                        "general_variable": {
                            "_target_": "anemoi.training.losses.scalers.GeneralVariableLossScaler",
                            "weights": {
                                "default": 1,
                                "z": 0.1,
                                "other": 100,
                                "y": 0.5,
                            },
                        },
                    },
                },
                "metrics": ["other", "y_850"],
            },
        },
    )
    name_to_index = {"x": 0, "y_50": 1, "y_500": 2, "y_850": 3, "z": 5, "q": 4, "other": 6, "d": 7}
    data_indices = IndexCollection(config.data, name_to_index=name_to_index)
    statistics = {"stdev": [0.0, 10.0, 10, 10, 7.0, 3.0, 1.0, 2.0, 3.5]}
    statistics_tendencies = {
        "lead_times": ["6h"],
        "6h": {"stdev": [0.0, 5, 5, 5, 4.0, 7.5, 8.6, 1, 10]},
    }
    metadata_variables = {
        "y_50": {"mars": {"param": "y", "levelist": 50}},
        "y_500": {"mars": {"param": "y", "levelist": 500}},
        "y_850": {"mars": {"param": "y", "levelist": 850}},
        "z": {"mars": {"param": "z"}},
        "q": {"mars": {"param": "q"}},
        "other": {"mars": {"param": "other"}},
        "d": {"mars": {"param": "d"}},
    }
    expected_scaling = torch.Tensor(
        [
            0 * 0.5,  # y_50
            2 * 0.5,  # y_500
            2 * 0.5,  # y_850
            1,  # q
            0.1,  # z
            100,  # other
            1,  # d
        ],
    )
    return config, data_indices, statistics, statistics_tendencies, metadata_variables, expected_scaling


linear_scaler = {
    "_target_": "anemoi.training.losses.scalers.LinearVariableLevelScaler",
    "group": "pl",
    "y_intercept": 0.0,
    "slope": 0.001,
}

relu_scaler = {
    "_target_": "anemoi.training.losses.scalers.ReluVariableLevelScaler",
    "group": "pl",
    "y_intercept": 0.2,
    "slope": 0.001,
}

constant_scaler = {
    "_target_": "anemoi.training.losses.scalers.NoVariableLevelScaler",
    "group": "pl",
}
polynomial_scaler = {
    "_target_": "anemoi.training.losses.scalers.PolynomialVariableLevelScaler",
    "group": "pl",
    "y_intercept": 0.2,
    "slope": 0.001,
}


std_dev_scaler = {"_target_": "anemoi.training.losses.scalers.StdevTendencyScaler", "timestep": "6h"}

var_scaler = {"_target_": "anemoi.training.losses.scalers.VarTendencyScaler", "timestep": "6h"}

std_dev_scaler_12h = {"_target_": "anemoi.training.losses.scalers.StdevTendencyScaler", "timestep": "12H"}

var_scaler_12h = {"_target_": "anemoi.training.losses.scalers.VarTendencyScaler", "timestep": "12H"}

no_tend_scaler = {"_target_": "anemoi.training.losses.scalers.NoTendencyScaler"}

graph_node_scaler = {
    "_target_": "anemoi.training.losses.scalers.GraphNodeAttributeScaler",
    "nodes_name": "test_nodes",
    "nodes_attribute_name": "test_attr",
    "norm": "unit-sum",
}

reweighted_graph_node_scaler = {
    "_target_": "anemoi.training.losses.scalers.ReweightedGraphNodeAttributeScaler",
    "nodes_name": "test_nodes",
    "nodes_attribute_name": "test_attr",
    "scaling_mask_attribute_name": "mask",
    "weight_frac_of_total": 0.4,
    "norm": "unit-sum",
}
lead_time_decay_scaler = {
    "_target_": "anemoi.training.losses.scalers.LeadTimeDecayScaler",
    "output_lead_times": [0, 1, 3, 6, 12],
    "decay_factor": 0.15,
    "method": "linear",
    "inverse": False,
    "max_lead_time": 12,
}
expected_lead_time_decay_scaling = 1 - 0.15 * (torch.tensor([0, 1, 3, 6, 12]) / 12)
expected_lead_time_decay_scaling = expected_lead_time_decay_scaling / torch.sum(expected_lead_time_decay_scaling)
expected_linear_scaling = torch.Tensor(
    [
        50 / 1000 * 0.5,  # y_50
        500 / 1000 * 0.5,  # y_500
        850 / 1000 * 0.5,  # y_850
        1,  # q
        0.1,  # z
        100,  # other
        1,  # d
    ],
)
expected_relu_scaling = torch.Tensor(
    [
        0.2 * 0.5,  # y_50
        500 / 1000 * 0.5,  # y_500
        850 / 1000 * 0.5,  # y_850
        1,  # q
        0.1,  # z
        100,  # other
        1,  # d
    ],
)
expected_constant_scaling = torch.Tensor(
    [
        1 * 0.5,  # y_50
        1 * 0.5,  # y_500
        1 * 0.5,  # y_850
        1,  # q
        0.1,  # z
        100,  # other
        1,  # d
    ],
)
expected_polynomial_scaling = torch.Tensor(
    [
        ((50 / 1000) ** 2 + 0.2) * 0.5,  # y_50
        ((500 / 1000) ** 2 + 0.2) * 0.5,  # y_500
        ((850 / 1000) ** 2 + 0.2) * 0.5,  # y_850
        1,  # q
        0.1,  # z
        100,  # other
        1,  # d
    ],
)
expected_no_tendency_scaling = torch.Tensor(
    [
        1 * 0.5,  # y_50
        1 * 0.5,  # y_500
        1 * 0.5,  # y_850
        1 * 1,  # q
        1 * 0.1,  # z
        1 * 100,  # other
        1 * 1,  # d
    ],
)

expected_stdev_tendency_scaling = torch.Tensor(
    [
        (10.0 / 5.0) * 0.5,  # y_50
        (10.0 / 5.0) * 0.5,  # y_500
        (10.0 / 5.0) * 0.5,  # y_850
        1 * 1,  # q (diagnostic)
        1 * 0.1,  # z (diagnostic)
        (1 / 8.6) * 100,  # other
        1 * 2.0,  # d
    ],
)

expected_var_tendency_scaling = torch.Tensor(
    [
        (10.0**2) / (5.0**2) * 0.5,  # y_50
        (10.0**2) / (5.0**2) * 0.5,  # y_500
        (10.0**2) / (5.0**2) * 0.5,  # y_850
        1,  # q (diagnostic)
        0.1,  # z (diagnostic)
        (1**2) / (8.6**2) * 100,  # other
        (2**2) / (1**2),  # d
    ],
)


@pytest.mark.parametrize("norm", [None, "unit-sum", "unit-mean"])
@pytest.mark.parametrize(
    ("scaler_config", "expected_weights"),
    [
        pytest.param(
            {
                "_target_": "anemoi.training.losses.scalers.GeneralVariableLossScaler",
                "weights": {"default": 1, "y": 4},
            },
            [4.0, 4.0, 1.0],
            id="general",
        ),
        pytest.param(std_dev_scaler, [2.0, 4.0, 1.0], id="tendency"),
        pytest.param(linear_scaler, [0.5, 0.85, 1.0], id="level"),
        pytest.param(
            {
                "_target_": "anemoi.training.losses.scalers.VariableMaskingLossScaler",
                "variables": ["diag"],
            },
            [1.0, 1.0, 0.0],
            id="masking",
        ),
    ],
)
def test_variable_scalers_with_interspersed_target(
    scaler_config: dict,
    expected_weights: list[float],
    norm: str | None,
) -> None:
    """Build data.output-ordered weights and apply them to predictions paired with target variables.

    This branch keeps the variable scalers in the data.output layout (loss-only targets included),
    so the loss-only ``truth`` column carries the neutral weight 1 and takes part in the norm.
    """
    data_indices = IndexCollection(
        DictConfig({"forcing": ["forcing"], "diagnostic": ["diag"], "target": ["truth"]}),
        {"forcing": 0, "y_500": 1, "truth": 2, "y_850": 3, "diag": 4},
    )
    scalers, _ = create_scalers(
        DictConfig({"variable": {**scaler_config, "norm": norm}}),
        data_indices=data_indices,
        metadata_extractor=ExtractVariableGroupAndLevel(DictConfig({"default": "sfc", "pl": ["y"]})),
        statistics={"stdev": [1.0, 4.0, 1.0, 8.0, 1.0]},
        statistics_tendencies={"lead_times": ["6h"], "6h": {"stdev": [1.0, 2.0, 1.0, 2.0, 1.0]}},
    )
    # data.output layout is [y_500, truth, y_850, diag]; the loss-only target keeps weight 1.
    data_output_weights = [expected_weights[0], 1.0, expected_weights[1], expected_weights[2]]
    divisor = 1.0
    if norm == "unit-sum":
        divisor = sum(data_output_weights)
    elif norm == "unit-mean":
        divisor = sum(data_output_weights) / len(data_output_weights)
    expected_scaling = torch.tensor(data_output_weights) / divisor
    torch.testing.assert_close(scalers["variable"][1], expected_scaling)

    scalers["grid"] = (TensorDim.GRID.value, torch.ones(1))
    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.MSELoss",
                "scalers": ["variable", "grid"],
                "predicted_variables": ["y_500", "y_850"],
                "target_variables": ["truth", "y_850"],
            },
        ),
        scalers=scalers,
        data_indices=data_indices,
    )
    pred = torch.tensor([3.0, 5.0, 0.0]).reshape(1, 1, 1, 1, 3)
    target = torch.tensor([0.0, -10.0, 2.0, 3.0, 0.0]).reshape(1, 1, 1, 1, 5)
    result = loss(pred, target, pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_FULL)

    # Squared errors are (3 - 2)^2 = 1 and (5 - 3)^2 = 4.
    expected_loss = (expected_weights[0] + 4 * expected_weights[1]) / (2 * divisor)
    torch.testing.assert_close(result, torch.tensor(expected_loss))


@pytest.mark.parametrize(
    ("fake_data", "expected_scaling"),
    [
        (linear_scaler, expected_linear_scaling),
        (relu_scaler, expected_relu_scaling),
        (constant_scaler, expected_constant_scaling),
        (polynomial_scaler, expected_polynomial_scaling),
        (no_tend_scaler, expected_no_tendency_scaling),
        (std_dev_scaler, expected_stdev_tendency_scaling),
        (var_scaler, expected_var_tendency_scaling),
    ],
    indirect=["fake_data"],
)
def test_variable_loss_scaling_vals(
    fake_data: tuple[DictConfig, IndexCollection, torch.Tensor, torch.Tensor],
    expected_scaling: torch.Tensor,
    graph_with_nodes: HeteroData,
) -> None:
    config, data_indices, statistics, statistics_tendencies = fake_data

    metadata_extractor = ExtractVariableGroupAndLevel(
        config.training.variable_groups,
    )

    scalers, _ = create_scalers(
        config.training.scalers.builders,
        data_indices=data_indices,
        graph_data=graph_with_nodes,
        statistics=statistics,
        statistics_tendencies=statistics_tendencies,
        metadata_extractor=metadata_extractor,
        output_mask=NoOutputMask(),
    )

    loss = get_loss_function(config.training.training_loss, scalers=scalers)

    final_variable_scaling = loss.scaler.subset_by_dim(TensorDim.VARIABLE.value).get_scaler(len(TensorDim))

    assert torch.allclose(final_variable_scaling, expected_scaling)


@pytest.mark.parametrize(
    ("fake_data", "expected_scaling"),
    [
        (std_dev_scaler_12h, 5.0),
        (var_scaler_12h, 25.0),
    ],
    indirect=["fake_data"],
)
def test_tendency_scaler_uses_configured_timestep(
    fake_data: tuple[DictConfig, IndexCollection, torch.Tensor, torch.Tensor],
    expected_scaling: float,
    graph_with_nodes: HeteroData,
) -> None:
    config, data_indices, statistics, statistics_tendencies = fake_data

    scalers, _ = create_scalers(
        config.training.scalers.builders,
        data_indices=data_indices,
        graph_data=graph_with_nodes,
        statistics=statistics,
        statistics_tendencies=statistics_tendencies,
        metadata_extractor=ExtractVariableGroupAndLevel(config.training.variable_groups),
        output_mask=NoOutputMask(),
    )

    variable_idx = data_indices.model.output.name_to_index["y_50"]

    assert scalers["additional_scaler"][1][variable_idx] == expected_scaling


@pytest.mark.parametrize("fake_data", [linear_scaler], indirect=["fake_data"])
def test_metric_range(fake_data: tuple[DictConfig, IndexCollection]) -> None:
    config, data_indices, _, _ = fake_data

    metadata_extractor = ExtractVariableGroupAndLevel(config.training.variable_groups)
    metrics_to_log = config.training.get("metrics", [])
    metric_range = get_metric_ranges(metadata_extractor, data_indices.model.output, metrics_to_log=metrics_to_log)

    del metric_range["all"]

    expected_metric_range = {
        "pl_y": [
            data_indices.model.output.name_to_index["y_50"],
            data_indices.model.output.name_to_index["y_500"],
            data_indices.model.output.name_to_index["y_850"],
        ],
        "sfc_other": [data_indices.model.output.name_to_index["other"]],
        "sfc_q": [data_indices.model.output.name_to_index["q"]],
        "sfc_z": [data_indices.model.output.name_to_index["z"]],
        "other": [data_indices.model.output.name_to_index["other"]],
        "sfc_d": [data_indices.model.output.name_to_index["d"]],
        "y_850": [data_indices.model.output.name_to_index["y_850"]],
    }

    assert metric_range == expected_metric_range


# Observation-style metadata: `param` is the full variable name and everything is declared
# surface, so the metadata is self-consistent (hence trusted) but useless for grouping.
OBS_STYLE_METADATA = {
    name: {"mars": {"param": name, "levtype": "sfc"}}
    for name in ("x", "y_50", "y_500", "y_850", "z", "q", "other", "d")
}


@pytest.mark.parametrize("fake_data", [linear_scaler], indirect=["fake_data"])
def test_metric_range_collapses_with_ignore_variables_metadata(
    fake_data: tuple[DictConfig, IndexCollection],
) -> None:
    """Obs-style metadata splits every level into its own block unless the flag is set."""
    config, data_indices, _, _ = fake_data
    metrics_to_log = config.training.get("metrics", [])
    y_indices = [data_indices.model.output.name_to_index[n] for n in ("y_50", "y_500", "y_850")]

    # Trusting the metadata, `param` is the un-cracked name: one block per level.
    split = get_metric_ranges(
        ExtractVariableGroupAndLevel(config.training.variable_groups, OBS_STYLE_METADATA),
        data_indices.model.output,
        metrics_to_log=metrics_to_log,
    )
    assert "pl_y" not in split
    assert [split["sfc_y_50"], split["sfc_y_500"], split["sfc_y_850"]] == [[i] for i in y_indices]

    # Ignoring it restores the single grouped block.
    collapsed = get_metric_ranges(
        ExtractVariableGroupAndLevel(
            config.training.variable_groups,
            OBS_STYLE_METADATA,
            ignore_variables_metadata=True,
        ),
        data_indices.model.output,
        metrics_to_log=metrics_to_log,
    )
    assert collapsed["pl_y"] == y_indices
    assert not [key for key in collapsed if key.startswith("sfc_y_")]

    # Explicit per-variable metrics are keyed by exact name and remain unaffected.
    assert collapsed["y_850"] == [data_indices.model.output.name_to_index["y_850"]]


@pytest.fixture
def mock_updating_scalar() -> type[BaseUpdatingScaler]:
    class UpdatingScalar(BaseUpdatingScaler):
        """Mock updating scalar for testing."""

        scale_dims = (TensorDim.VARIABLE,)

        def get_scaling_values(self) -> torch.Tensor:
            """Return initial scaling values."""
            return torch.Tensor([1.0])

        def on_training_start(self, model: Any) -> torch.Tensor:  # noqa: ARG002
            return torch.Tensor([2.0])

        def on_batch_start(self, model: Any) -> torch.Tensor:  # noqa: ARG002
            return torch.Tensor([3.0])

    return UpdatingScalar


def test_updating_scalars(mock_updating_scalar: type[BaseUpdatingScaler]) -> None:
    """Test that the updating scalar returns the correct values."""
    scalar = mock_updating_scalar()

    assert scalar.get_scaling_values() is not None
    assert isinstance(scalar.get_scaling_values(), torch.Tensor)

    assert scalar.get_scaling() is not None
    assert scalar.get_scaling()[1] == torch.Tensor([1.0]), "Scalar values should be from the initial scaling values."

    assert scalar.on_training_start(None) == torch.Tensor([2.0])
    updated_scaling = scalar.update_scaling_values(callback="on_training_start", model=None)
    assert updated_scaling is not None and updated_scaling[1] == torch.Tensor(
        [2.0],
    ), "Scalar values should be updated after on_training_start."

    assert scalar.on_batch_start(None) == torch.Tensor([3.0])
    updated_scaling = scalar.update_scaling_values(callback="on_batch_start", model=None)
    assert updated_scaling is not None and updated_scaling[1] == torch.Tensor(
        [3.0],
    ), "Scalar values should be updated after on_batch_start."


def test_variable_masking(
    fake_data_no_param: tuple[DictConfig, IndexCollection, torch.Tensor, torch.Tensor],
    graph_with_nodes: HeteroData,
) -> None:
    config, data_indices, statistics, statistics_tendencies = fake_data_no_param

    metadata_extractor = ExtractVariableGroupAndLevel(
        config.training.variable_groups,
    )

    scalers, _ = create_scalers(
        config.training.scalers.builders,
        data_indices=data_indices,
        graph_data=graph_with_nodes,
        statistics=statistics,
        statistics_tendencies=statistics_tendencies,
        metadata_extractor=metadata_extractor,
        output_mask=NoOutputMask(),
    )
    vars_to_mask = ["z", "other", "q"]
    indices_to_mask = [data_indices.model.output.name_to_index[v] for v in vars_to_mask]
    scaler = scalers["variable_masking"]
    assert scaler[0][0] == TensorDim.VARIABLE.value, "Expected scaler to be applied along variable dimension"
    # masked variables should have scaler of 0, unmasked 1
    assert int(scaler[1].sum().item()) == scaler[1].shape[0] - len(
        vars_to_mask,
    ), "Sum of scaler values should be equal to number of unmasked variables"
    assert not scalers["variable_masking"][1][indices_to_mask].any(), "Expected scalers for masked variables to be zero"

    config.training.scalers.builders["variable_masking"].update(invert=True)
    scalers, _ = create_scalers(
        config.training.scalers.builders,
        data_indices=data_indices,
        graph_data=graph_with_nodes,
        statistics=statistics,
        statistics_tendencies=statistics_tendencies,
        metadata_extractor=metadata_extractor,
        output_mask=NoOutputMask(),
    )
    inverted_scaler = scalers["variable_masking"]
    # dimension where scaler is applied is variable
    assert inverted_scaler[0][0] == TensorDim.VARIABLE.value
    # masked variables with inverted = True should have scaler of 1, unmasked 0
    assert int(inverted_scaler[1].sum().item()) == len(vars_to_mask)
    assert inverted_scaler[1][indices_to_mask].all(), "Expected scalers for unmasked variables to be one"


def test_variable_loss_scaling_val_complex_variable_groups(
    fake_data_variable_groups: tuple[
        DictConfig,
        IndexCollection,
        dict[str, list[float]],
        dict[str, list[float]],
        dict[str, dict | Variable],
        torch.Tensor,
    ],
    graph_with_nodes: HeteroData,
) -> None:
    config, data_indices, statistics, statistics_tendencies, metadata_variables, expected_scaling = (
        fake_data_variable_groups
    )

    metadata_extractor = ExtractVariableGroupAndLevel(
        config.training.variable_groups,
        metadata_variables,
    )

    scalers, _ = create_scalers(
        config.training.scalers.builders,
        data_indices=data_indices,
        graph_data=graph_with_nodes,
        statistics=statistics,
        statistics_tendencies=statistics_tendencies,
        metadata_extractor=metadata_extractor,
        output_mask=NoOutputMask(),
    )

    loss = get_loss_function(config.training.training_loss, scalers=scalers)

    final_variable_scaling = loss.scaler.subset_by_dim(TensorDim.VARIABLE.value).get_scaler(len(TensorDim))

    assert torch.allclose(final_variable_scaling, expected_scaling)


@pytest.mark.parametrize(
    ("fake_data", "expected_scaling"),
    [(lead_time_decay_scaler, expected_lead_time_decay_scaling)],
    indirect=["fake_data"],
)
def test_lead_time_decay_loss_scaling(
    fake_data: tuple[DictConfig, IndexCollection, torch.Tensor, torch.Tensor],
    expected_scaling: torch.Tensor,
) -> None:
    config, data_indices, _, _ = fake_data
    metadata_extractor = ExtractVariableGroupAndLevel(
        config.training.variable_groups,
    )
    scalers, _ = create_scalers(
        config.training.scalers.builders,
        data_indices=data_indices,
        group_config=config.training.variable_groups,
        metadata_extractor=metadata_extractor,
        output_mask=NoOutputMask(),
    )
    loss = get_loss_function(config.training.training_loss, scalers=scalers)

    final_variable_scaling = loss.scaler.subset_by_dim(TensorDim.TIME.value).get_scaler(len(TensorDim))
    assert torch.allclose(final_variable_scaling.flatten(), expected_scaling)


# ---------------------------------------------------------------------------
# Spectral dimension scaler tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_spectral_modes", "spectral_dims"),
    [(4, 4), (16, 16), (64, 64 * 64), (193, 193)],
)
def test_uniform_spectral_scaler(n_spectral_modes: int, spectral_dims: int) -> None:
    """SpectralDimensionScaler: scaler values should all be identical (uniform)."""
    scaler = SpectralDimensionScaler(n_spectral_modes=n_spectral_modes, spectral_dims=spectral_dims)
    values = scaler.get_scaling_values()

    assert values.shape == (spectral_dims,), f"Expected scaler to have shape ({spectral_dims},), got {values.shape}"
    assert torch.allclose(values, values[0].expand_as(values)), f"Values are not uniform: {values}"
    assert values[0].item() == pytest.approx(
        1.0 / n_spectral_modes,
    ), f"Expected values to be {1.0 / n_spectral_modes}, got {values[0]}"


@pytest.mark.parametrize(
    ("scaler_cls", "expected"),
    [
        (StdevTendencyScaler, [2.0, 10.0, 5.0]),
        (VarTendencyScaler, [4.0, 100.0, 25.0]),
    ],
)
def test_tendency_scaler_scales_every_prognostic_from_data_space_statistics(
    scaler_cls: type[BaseTendencyScaler],
    expected: list[float],
) -> None:
    """Each prognostic is scaled by its own statistics, including the one at data index 0."""
    config = DictConfig({"forcing": ["lsm"], "diagnostic": [], "target": []})
    name_to_index = {"a": 0, "lsm": 1, "b": 2, "c": 3}
    data_indices = IndexCollection(data_config=config, name_to_index=name_to_index)

    statistics = {"stdev": [10.0, 40.0, 20.0, 30.0]}
    statistics_tendencies = {"lead_times": ["6h"], "6h": {"stdev": [5.0, 10.0, 2.0, 6.0]}}

    scaler = scaler_cls(
        data_indices=data_indices,
        statistics=statistics,
        statistics_tendencies=statistics_tendencies,
        timestep="6h",
    )

    assert torch.allclose(scaler.get_scaling_values(), torch.tensor(expected))


def test_tendency_scaler_defaults_to_the_first_lead_time(caplog: pytest.LogCaptureFixture) -> None:
    """With no timestep configured the scaler falls back to the first lead time."""
    config = DictConfig({"forcing": ["lsm"], "diagnostic": [], "target": []})
    name_to_index = {"a": 0, "lsm": 1, "b": 2, "c": 3}
    data_indices = IndexCollection(data_config=config, name_to_index=name_to_index)

    with caplog.at_level(logging.WARNING):
        scaler = StdevTendencyScaler(
            data_indices=data_indices,
            statistics={"stdev": [10.0, 40.0, 20.0, 30.0]},
            statistics_tendencies={
                "lead_times": ["6h", "12h"],
                "6h": {"stdev": [5.0, 10.0, 2.0, 6.0]},
                "12h": {"stdev": [1.0, 1.0, 1.0, 1.0]},
            },
            nodes_name="era5",
        )

    assert scaler.timestep == "6h"
    assert "StdevTendencyScaler" in caplog.text
    assert "era5" in caplog.text
    assert torch.allclose(scaler.get_scaling_values(), torch.tensor([2.0, 10.0, 5.0]))


def test_tendency_scaler_without_tendency_statistics_leaves_scaling_at_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A dataset with no tendency statistics leaves every prognostic variable unscaled."""
    config = DictConfig({"forcing": ["lsm"], "diagnostic": [], "target": []})
    name_to_index = {"a": 0, "lsm": 1, "b": 2, "c": 3}
    data_indices = IndexCollection(data_config=config, name_to_index=name_to_index)

    with caplog.at_level(logging.WARNING):
        scaler = StdevTendencyScaler(
            data_indices=data_indices,
            statistics={"stdev": [10.0, 40.0, 20.0, 30.0]},
            statistics_tendencies=None,
            nodes_name="era5",
        )

    assert "StdevTendencyScaler" in caplog.text
    assert "era5" in caplog.text
    assert torch.allclose(scaler.get_scaling_values(), torch.ones(3))


_LAYOUT_STATISTICS = {"stdev": [4.0, 7.0, 20.0, 1.0, 3.0]}
_LAYOUT_TENDENCIES = {"lead_times": ["6h"], "6h": {"stdev": [2.0, 7.0, 2.0, 1.0, 3.0]}}
_LAYOUT_SCALERS = {
    "general": {
        "_target_": "anemoi.training.losses.scalers.GeneralVariableLossScaler",
        "weights": {"default": 1, "a": 3, "b": 5, "c": 7},
    },
    "tendency": {"_target_": "anemoi.training.losses.scalers.StdevTendencyScaler"},
    "level": {
        "_target_": "anemoi.training.losses.scalers.LinearVariableLevelScaler",
        "group": "pl",
        "slope": 0.001,
        "y_intercept": 0.0,
    },
}


def _scalings_by_name(data_indices: IndexCollection, graph: HeteroData) -> dict[str, dict[str, float]]:
    scalers, _ = create_scalers(
        DictConfig(_LAYOUT_SCALERS),
        data_indices=data_indices,
        graph_data=graph,
        statistics=_LAYOUT_STATISTICS,
        statistics_tendencies=_LAYOUT_TENDENCIES,
        metadata_extractor=ExtractVariableGroupAndLevel(DictConfig({"default": "sfc", "pl": ["a", "c"]})),
        output_mask=NoOutputMask(),
    )
    index_to_name = {idx: name for name, idx in data_indices.data.output.name_to_index.items()}
    names = [index_to_name[i] for i in data_indices.data.output.full.tolist()]
    return {key: dict(zip(names, scalers[key][1].tolist(), strict=True)) for key in _LAYOUT_SCALERS}


def test_variable_scalers_data_output_layout_with_interspersed_target(graph_with_nodes: HeteroData) -> None:
    """With a target between two prognostics, every scaling lands on its own variable's column."""
    name_to_index = {"a_500": 0, "b_target": 1, "c_850": 2, "d_forc": 3, "e_diag": 4}
    data_indices = IndexCollection(
        DictConfig({"forcing": ["d_forc"], "diagnostic": ["e_diag"], "target": ["b_target"]}),
        name_to_index,
    )
    scalings = _scalings_by_name(data_indices, graph_with_nodes)

    assert list(scalings["tendency"]) == ["a_500", "b_target", "c_850", "e_diag"]
    # Tendency: a at data index 0 is scaled (4/2); the target and the diagnostic keep 1.
    assert scalings["tendency"] == pytest.approx({"a_500": 2.0, "b_target": 1.0, "c_850": 10.0, "e_diag": 1.0})
    assert scalings["level"] == pytest.approx({"a_500": 0.5, "b_target": 1.0, "c_850": 0.85, "e_diag": 1.0})
    assert scalings["general"] == pytest.approx({"a_500": 3.0, "b_target": 1.0, "c_850": 7.0, "e_diag": 1.0})


def test_variable_scalers_by_name_do_not_depend_on_targets(graph_with_nodes: HeteroData) -> None:
    """Looked up by name, each variable scaling is the same whether or not a target variable exists."""
    name_to_index = {"a_500": 0, "b_target": 1, "c_850": 2, "d_forc": 3, "e_diag": 4}
    with_target = IndexCollection(
        DictConfig({"forcing": ["d_forc"], "diagnostic": ["e_diag"], "target": ["b_target"]}),
        name_to_index,
    )
    # Without the target, b_target is an ordinary forcing (not in the loss).
    without_target = IndexCollection(
        DictConfig({"forcing": ["d_forc", "b_target"], "diagnostic": ["e_diag"], "target": []}),
        name_to_index,
    )
    a = _scalings_by_name(with_target, graph_with_nodes)
    b = _scalings_by_name(without_target, graph_with_nodes)

    for key in _LAYOUT_SCALERS:
        common = {name: a[key][name] for name in b[key]}
        assert common == pytest.approx(b[key]), key
