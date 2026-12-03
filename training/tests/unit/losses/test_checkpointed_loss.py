# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for ``gradient_checkpointing: true`` on loss configs, which wraps a loss in ``CheckpointedLoss``."""

import pytest
import torch
from omegaconf import DictConfig
from torch.utils.checkpoint import checkpoint
from torch.utils.checkpoint import set_checkpoint_early_stop

from anemoi.models.data import Source
from anemoi.models.data import TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import MAELoss
from anemoi.training.losses import MSELoss
from anemoi.training.losses import get_loss_function
from anemoi.training.losses.base import CheckpointedLoss
from anemoi.training.losses.utils import check_loss_tree_variable_units
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.schemas.training import CombinedLossSchema
from anemoi.training.utils.enums import TensorDim

VARIABLE = (TensorDim.VARIABLE,)


def _view(data: torch.Tensor) -> Source:
    """Wrap a ``(bs, time, ens, grid, nvar)`` tensor in the source view the losses take."""
    return GriddedSource(
        name="data",
        values=data,
        variables=[f"variable_{index}" for index in range(data.shape[-1])],
        statistics={},
        coordinates=torch.zeros(data.shape[3], 2, device=data.device),
        layout=TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4),
    )


def _combined_config(checkpoint_children: bool, checkpoint_combined: bool = False) -> DictConfig:
    return DictConfig(
        {
            "_target_": "anemoi.training.losses.CombinedLoss",
            "gradient_checkpointing": checkpoint_combined,
            "losses": [
                {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "scalers": ["test"],
                    "gradient_checkpointing": checkpoint_children,
                },
                {
                    "_target_": "anemoi.training.losses.MAELoss",
                    "scalers": ["test"],
                    "gradient_checkpointing": checkpoint_children,
                },
            ],
            "loss_weights": [1.0, 0.5],
        },
    )


def _count_forward_calls(module: torch.nn.Module) -> list[int]:
    calls = [0]

    def hook(*_args) -> None:
        calls[0] += 1

    module.register_forward_hook(hook)
    return calls


def _value_and_grad(loss: torch.nn.Module, outer_checkpoint: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the loss on fixed data, optionally inside an outer checkpoint like the training module."""
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn(2, 1, 1, 6, 2, generator=generator).requires_grad_()
    target = torch.randn(2, 1, 1, 6, 2, generator=generator)

    def evaluate(prediction: torch.Tensor) -> torch.Tensor:
        return loss(_view(prediction), _view(target))

    value = checkpoint(evaluate, pred, use_reentrant=False) if outer_checkpoint else evaluate(pred)
    value.backward()
    return value.detach(), pred.grad


def _data_indices() -> IndexCollection:
    return IndexCollection(
        DictConfig({"forcing": ["forcing"], "diagnostic": [], "target": ["imerg"]}),
        {"tp": 0, "forcing": 1, "imerg": 2},
    )


def test_checkpoint_key_wraps_the_loss_and_its_variable_selection() -> None:
    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.MSELoss",
                "predicted_variables": ["tp"],
                "target_variables": ["imerg"],
                "scalers": ["dynamic"],
                "gradient_checkpointing": True,
            },
        ),
        scalers={"dynamic": (VARIABLE, torch.tensor([2.0, 7.0, 11.0]))},
        data_indices=_data_indices(),
    )

    # The selected copies of prediction and target are rebuilt in the backward pass instead of kept.
    assert isinstance(loss, CheckpointedLoss)
    assert isinstance(loss.loss, LossVariableMapper)
    assert isinstance(loss.loss.loss, MSELoss)
    assert loss.name == loss.loss.name
    # The scaler was filtered to the selected variable, attached to the leaf loss and shared with the wrappers.
    assert loss.scaler is loss.loss.loss.scaler
    torch.testing.assert_close(loss.loss.loss.scaler.tensors["dynamic"][1], torch.tensor([2.0]))


def test_checkpoint_inside_a_wrapper_keeps_the_variable_selection_outermost() -> None:
    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.aggregate.TimeAggregateLossWrapper",
                "time_aggregation_types": ["diff"],
                "loss_fn": {
                    "_target_": "anemoi.training.losses.MSELoss",
                    "predicted_variables": ["tp"],
                    "target_variables": ["imerg"],
                    "gradient_checkpointing": True,
                },
            },
        ),
        data_indices=_data_indices(),
    )

    # The wrapper aggregates only the selected variables, and the checkpoint covers the loss inside it.
    assert isinstance(loss, LossVariableMapper)
    assert isinstance(loss.loss.loss, CheckpointedLoss)
    assert isinstance(loss.loss.loss.loss, MSELoss)


def test_checkpoint_key_defaults_to_no_wrapper() -> None:
    loss = get_loss_function(_combined_config(checkpoint_children=False), scalers={"test": (VARIABLE, torch.ones(2))})
    assert isinstance(loss, CombinedLoss)
    assert isinstance(loss.losses[0], MSELoss)
    assert isinstance(loss.losses[1], MAELoss)


def test_checkpointed_combined_loss_passes_scalers_to_its_sub_losses() -> None:
    loss = get_loss_function(
        _combined_config(checkpoint_children=True, checkpoint_combined=True),
        scalers={"test": (VARIABLE, torch.ones(2))},
    )
    assert isinstance(loss, CheckpointedLoss)
    assert loss.name == loss.loss.name
    assert [type(sub_loss.loss) for sub_loss in loss.loss.losses] == [MSELoss, MAELoss]

    loss.update_scaler("test", torch.full((2,), 3.0), override=True)
    for sub_loss in loss.loss.losses:
        torch.testing.assert_close(sub_loss.loss.scaler.tensors["test"][1], torch.full((2,), 3.0))


@pytest.mark.parametrize("outer_checkpoint", [False, True])
@pytest.mark.parametrize("checkpoint_combined", [False, True])
def test_checkpointed_sub_losses_give_the_same_value_and_gradient(
    outer_checkpoint: bool,
    checkpoint_combined: bool,
) -> None:
    scalers = {"test": (VARIABLE, torch.tensor([1.0, 2.0]))}
    plain = get_loss_function(_combined_config(checkpoint_children=False), scalers=scalers)
    checkpointed = get_loss_function(
        _combined_config(checkpoint_children=True, checkpoint_combined=checkpoint_combined),
        scalers=scalers,
    )

    value, grad = _value_and_grad(plain, outer_checkpoint=False)
    checkpointed_value, checkpointed_grad = _value_and_grad(checkpointed, outer_checkpoint=outer_checkpoint)

    torch.testing.assert_close(checkpointed_value, value, rtol=0, atol=0)
    torch.testing.assert_close(checkpointed_grad, grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("checkpoint_children", "outer_checkpoint", "expected_calls"),
    [
        (False, False, 1),
        (True, False, 2),
        (False, True, 2),
        # The outer checkpoint has nothing of its own to rebuild, so only the sub-loss reruns.
        (True, True, 2),
    ],
)
def test_checkpointed_sub_losses_are_recomputed_in_the_backward_pass(
    checkpoint_children: bool,
    outer_checkpoint: bool,
    expected_calls: int,
) -> None:
    loss = get_loss_function(
        _combined_config(checkpoint_children=checkpoint_children),
        scalers={"test": (VARIABLE, torch.ones(2))},
    )
    leaves = list(loss.iter_leaf_losses())
    calls = [_count_forward_calls(leaf) for leaf in leaves]

    # A rerun normally stops as soon as the tensors the backward pass needs are rebuilt, which can be
    # before the loss's forward returns. Running every rerun to the end makes each one visible here.
    with set_checkpoint_early_stop(False):
        _value_and_grad(loss, outer_checkpoint=outer_checkpoint)

    assert [count[0] for count in calls] == [expected_calls] * len(leaves)


def test_check_loss_tree_finds_variable_selection_inside_checkpointed_combined_loss() -> None:
    loss = get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.combined.CombinedLoss",
                "gradient_checkpointing": True,
                "losses": [
                    {
                        "_target_": "anemoi.training.losses.MAELoss",
                        "predicted_variables": ["tp"],
                        "target_variables": ["imerg"],
                    },
                ],
            },
        ),
        data_indices=_data_indices(),
    )

    check_loss_tree_variable_units(loss, {"tp": {"units": "kg m**-2"}, "imerg": {"units": "kg m**-2"}})
    with pytest.raises(ValueError, match="Units are not compatible"):
        check_loss_tree_variable_units(loss, {"tp": {"units": "kg m**-2"}, "imerg": {"units": "mm"}})


def test_schema_accepts_checkpoint_on_combined_loss_and_its_sub_losses() -> None:
    schema = CombinedLossSchema.model_validate(
        {
            "_target_": "anemoi.training.losses.combined.CombinedLoss",
            "gradient_checkpointing": True,
            "scalers": ["general_variable"],
            "losses": [
                {"_target_": "anemoi.training.losses.MSELoss", "gradient_checkpointing": True},
                {"_target_": "anemoi.training.losses.EnergyScoreLoss", "gradient_checkpointing": True},
                {
                    "_target_": "anemoi.training.losses.aggregate.TimeAggregateLossWrapper",
                    "time_aggregation_types": ["diff"],
                    "gradient_checkpointing": True,
                    "loss_fn": {"_target_": "anemoi.training.losses.MSELoss", "gradient_checkpointing": True},
                },
            ],
        },
    )
    assert schema.gradient_checkpointing
    assert all(sub_loss.gradient_checkpointing for sub_loss in schema.losses)
    assert schema.losses[2].loss_fn.gradient_checkpointing
