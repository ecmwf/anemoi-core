# (C) Copyright 2025- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""CombinedLoss evaluates each term under activation checkpointing while training (memory), with identical results."""

import torch
from omegaconf import DictConfig

from anemoi.training.losses import CombinedLoss
from anemoi.training.losses import get_loss_function

WEIGHTS = [1.0, 0.5, 0.25]


def _loss() -> CombinedLoss:
    return get_loss_function(
        DictConfig(
            {
                "_target_": "anemoi.training.losses.CombinedLoss",
                "losses": [
                    {"_target_": "anemoi.training.losses.MSELoss", "scalers": ["test", "grid"]},
                    {"_target_": "anemoi.training.losses.MAELoss", "scalers": ["test", "grid"]},
                    {"_target_": "anemoi.training.losses.MSELoss", "scalers": ["test", "grid"]},
                ],
                "loss_weights": WEIGHTS,
            },
        ),
        scalers={"test": (-1, torch.ones(3, dtype=torch.float64)), "grid": (3, torch.ones(5, dtype=torch.float64))},
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn((1, 2, 1, 5, 3), generator=generator, dtype=torch.float64).requires_grad_(True)
    target = torch.randn((1, 2, 1, 5, 3), generator=generator, dtype=torch.float64)
    return pred, target


def _count_term_calls(loss: CombinedLoss) -> list[int]:
    counts = [0] * len(loss.losses)
    for i, term in enumerate(loss.losses):
        original = term.forward

        def counted(*args: object, _i: int = i, _original: object = original, **kwargs: object) -> torch.Tensor:
            counts[_i] += 1
            return _original(*args, **kwargs)

        term.forward = counted
    return counts


def test_values_and_gradients_equal_plain_evaluation() -> None:
    loss = _loss()
    pred, target = _inputs()
    value = loss(pred, target)
    value.backward()
    gradient, pred.grad = pred.grad.clone(), None

    plain = sum(w * term(pred, target) for w, term in zip(loss.loss_weights, loss.losses, strict=True))
    plain.backward()

    torch.testing.assert_close(value, plain, rtol=0, atol=0)
    torch.testing.assert_close(gradient, pred.grad, rtol=0, atol=0)


def test_term_graphs_are_recomputed_in_the_backward_pass() -> None:
    loss = _loss()
    counts = _count_term_calls(loss)
    pred, target = _inputs()
    value = loss(pred, target)
    assert counts == [1, 1, 1]
    value.backward()
    assert counts == [2, 2, 2], "every term is evaluated again when the backward pass reaches it"


def test_no_checkpointing_without_gradients() -> None:
    loss = _loss()
    counts = _count_term_calls(loss)
    pred, target = _inputs()
    with torch.no_grad():
        value = loss(pred, target)
    assert counts == [1, 1, 1]
    expected = sum(w * term(pred.detach(), target) for w, term in zip(loss.loss_weights, loss.losses, strict=True))
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
