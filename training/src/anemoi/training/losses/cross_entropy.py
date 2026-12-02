# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import TYPE_CHECKING

import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch.nn import functional

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode

if TYPE_CHECKING:
    from anemoi.models.data import Source
    from anemoi.models.data import TensorLayout

LOG = logging.getLogger(__name__)


class CrossEntropyLoss(BaseLoss):
    """Cross-entropy loss for a categorical variable.

    The variables passed to the loss are the classes of one categorical variable: the predictions
    are unnormalised logits, one per class, and the target is a one-hot or soft class distribution.
    With an ensemble, each member is scored on its own and the members' losses are averaged.

    The loss is returned per class, ``-q(c) log p(c)``, so that scalers and the reduction work as for
    any other loss. With the default ``squash_mode="avg"`` the variable dimension is averaged, so the
    reported loss is the cross-entropy divided by the number of classes.
    """

    name: str = "cross_entropy"

    def __init__(self, ignore_nans: bool = False, **kwargs) -> None:
        """Cross-entropy loss for a categorical variable.

        The softmax and the cross-entropy are computed in float32 with autocast disabled.

        Parameters
        ----------
        ignore_nans : bool, optional
            Ignore grid points where the target (any class) or the prediction (any class or member) is NaN,
            by default False.
        """
        super().__init__(ignore_nans=ignore_nans, **kwargs)

    def forward(
        self,
        pred: "Source",
        target: "Source",
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        **kwargs,
    ) -> torch.Tensor:
        return self._apply_pairwise(
            pred,
            target,
            self._evaluate_loss_tensor,
            squash=squash,
            scaler_indices=scaler_indices,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
            group=group,
            squash_mode=squash_mode,
            **kwargs,
        )

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: "TensorLayout",
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        valid_counts: torch.Tensor | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        """Per-class term ``-q(c) log p(c)``, averaged over any ensemble members, then scaled and reduced.

        ``pred`` holds the logits (of every member, with an ensemble) and ``target`` the class distribution, with the
        classes along the variables axis of ``layout``.
        """
        is_sharded = grid_shard_slice is not None
        variables = layout.axis("variables", ndim=pred.ndim)
        ensemble = layout.axis("ensemble", ndim=pred.ndim) if layout.has_axis("ensemble") else None

        if pred.shape[variables] != target.shape[variables]:
            msg = (
                f"pred has {pred.shape[variables]} classes but target has {target.shape[variables]}; "
                "the loss must see exactly the class variables, in the same order."
            )
            raise ValueError(msg)

        if self.ignore_nans:
            # A grid point with a NaN in any class of the target, or of any member's logits, does not
            # contribute: its target is set to zero for all classes.
            nan_dims = (variables,) if ensemble is None else (variables, ensemble)
            nan_point = torch.isnan(target).any(dim=nan_dims, keepdim=True) | torch.isnan(pred).any(
                dim=nan_dims,
                keepdim=True,
            )
            target = target.masked_fill(nan_point, 0.0)
            pred = pred.masked_fill(nan_point, 0.0)

        log_probs = functional.log_softmax(pred, dim=variables)
        if ensemble is not None:
            # Mean of the members' own cross-entropies (the cross-entropy is linear in log p)
            log_probs = log_probs.mean(dim=ensemble, keepdim=True)
        ce = -(target * log_probs)

        ce = self.scale(
            ce,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
        )

        return self.reduce(
            ce,
            layout=layout,
            squash=squash,
            squash_mode=squash_mode,
            group=group if is_sharded else None,
            valid_counts=self._counts_like(valid_counts, ce, layout, scaler_indices),
        )
