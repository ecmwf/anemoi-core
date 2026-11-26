# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Regression tests for multi-dataset metadata preservation.

``hyper_parameters["data_indices"]`` is a ``dict[str, IndexCollection]`` keyed
by dataset name, and ``preserve_anemoi_metadata`` (shared by the loading
strategies and ``BaseTrainingModule.on_load_checkpoint``) must build
``model._ckpt_model_name_to_index`` as a dict keyed per dataset. The legacy
single-IndexCollection shape is rejected with a ``TypeError`` pointing at the
checkpoint migration path.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from anemoi.training.checkpoint.base import CheckpointContext
from anemoi.training.checkpoint.loading.strategies import WeightsOnlyLoader


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 5)


def _fake_index_collection(name_to_index: dict[str, int]) -> object:
    return type("IndexCollection", (), {"name_to_index": name_to_index})()


def test_multi_dataset_data_indices_builds_dataset_keyed_dict() -> None:
    """Dict-of-IndexCollections shape produces a dict-of-name_to_index attribute."""
    era5 = {"temperature": 0, "wind_u": 1}
    metno = {"temperature": 0, "humidity": 1, "pressure": 2}
    data_indices = {
        "era5": _fake_index_collection(era5),
        "metno": _fake_index_collection(metno),
    }
    checkpoint_data = {
        "state_dict": {"linear.weight": torch.randn(5, 10), "linear.bias": torch.randn(5)},
        "hyper_parameters": {"data_indices": data_indices},
    }
    model = _Model()

    context = CheckpointContext(model=model, checkpoint_data=checkpoint_data)
    WeightsOnlyLoader().process(context)

    assert model._ckpt_model_name_to_index == {"era5": era5, "metno": metno}


def test_single_dataset_legacy_shape_raises() -> None:
    """Legacy single-IndexCollection shape is rejected.

    The current loaders require the dataset-keyed dict, so an old single-dataset
    checkpoint raises ``TypeError`` pointing at the migration path; it must be
    upgraded before loading.
    """
    name_to_index = {"temperature": 0, "wind_u": 1, "wind_v": 2}
    checkpoint_data = {
        "state_dict": {"linear.weight": torch.randn(5, 10), "linear.bias": torch.randn(5)},
        "hyper_parameters": {"data_indices": _fake_index_collection(name_to_index)},
    }
    model = _Model()

    context = CheckpointContext(model=model, checkpoint_data=checkpoint_data)
    with pytest.raises(TypeError, match="migration sync"):
        WeightsOnlyLoader().process(context)


def test_empty_dict_data_indices_does_not_set_attribute() -> None:
    """An empty dict is not a usable multi-dataset payload; leave attribute unset."""
    checkpoint_data = {
        "state_dict": {"linear.weight": torch.randn(5, 10), "linear.bias": torch.randn(5)},
        "hyper_parameters": {"data_indices": {}},
    }
    model = _Model()

    context = CheckpointContext(model=model, checkpoint_data=checkpoint_data)
    WeightsOnlyLoader().process(context)

    assert not hasattr(model, "_ckpt_model_name_to_index")


def test_multi_dataset_dict_entries_missing_name_to_index_skips() -> None:
    """Dict whose values lack .name_to_index is unusable; leave attribute unset."""
    checkpoint_data = {
        "state_dict": {"linear.weight": torch.randn(5, 10), "linear.bias": torch.randn(5)},
        "hyper_parameters": {"data_indices": {"era5": object()}},
    }
    model = _Model()

    context = CheckpointContext(model=model, checkpoint_data=checkpoint_data)
    WeightsOnlyLoader().process(context)

    assert not hasattr(model, "_ckpt_model_name_to_index")


def test_checkpoint_target_variables_are_restored() -> None:
    """The checkpoint's loss-only (target) variables are kept for the variable-order check."""
    from omegaconf import DictConfig

    from anemoi.models.data_indices.collection import IndexCollection
    from anemoi.training.checkpoint.loading.base import preserve_anemoi_metadata

    with_targets = IndexCollection(DictConfig({"forcing": [], "diagnostic": [], "target": ["obs"]}), {"a": 0, "obs": 1})
    model = _Model()
    preserve_anemoi_metadata(
        model,
        {"hyper_parameters": {"data_indices": {"data": with_targets, "legacy": _fake_index_collection({"a": 0})}}},
    )
    assert model._ckpt_target_variables == {"data": ["obs"], "legacy": []}
    # the data drops the checkpoint's target variable: tolerated when named
    IndexCollection(DictConfig({"forcing": [], "diagnostic": []}), {"a": 0}).compare_variables(
        model._ckpt_model_name_to_index["data"],
        {"a": 0},
        ignore_variables=model._ckpt_target_variables["data"],
    )
