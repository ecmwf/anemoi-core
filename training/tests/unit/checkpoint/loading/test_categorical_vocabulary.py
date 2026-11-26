# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Loaders that skip shape-mismatched keys keep the trained rows of a grown categorical vocabulary."""

import pytest
import torch

from anemoi.models.layers.categorical import CategoricalEmbedding
from anemoi.training.checkpoint.base import CheckpointContext
from anemoi.training.checkpoint.loading.strategies import TransferLearningLoader
from anemoi.training.checkpoint.loading.strategies import WeightsOnlyLoader


class _CategoricalModule(torch.nn.Module):
    """Minimal stand-in for a training module holding a categorical embedding."""

    def __init__(self, codes: list[int]) -> None:
        super().__init__()
        self.model = torch.nn.ModuleDict({"rt": CategoricalEmbedding(codes, embedding_dim=3)})
        self.linear = torch.nn.Linear(2, 2)


@pytest.mark.parametrize("loader", [TransferLearningLoader(), WeightsOnlyLoader(skip_mismatched=True)])
def test_grown_vocabulary_keeps_its_trained_rows(loader: object) -> None:
    torch.manual_seed(0)
    old_module = _CategoricalModule([10, 20])
    new_module = _CategoricalModule([10, 20, 30])
    state_dict = old_module.state_dict()
    checkpoint = {"state_dict": state_dict}

    loader.process(CheckpointContext(model=new_module, checkpoint_data=checkpoint))

    old_weight = old_module.model["rt"].embedding.weight
    new_weight = new_module.model["rt"].embedding.weight
    # MISSING, UNKNOWN and both old codes keep their trained rows; the new code starts from UNKNOWN.
    torch.testing.assert_close(new_weight[:4], old_weight)
    torch.testing.assert_close(new_weight[4], old_weight[1])
    assert new_module.model["rt"].codes.tolist() == [10, 20, 30]
    # the checkpoint itself is untouched
    assert checkpoint["state_dict"] is state_dict
    assert state_dict["model.rt.embedding.weight"].shape[0] == 4
