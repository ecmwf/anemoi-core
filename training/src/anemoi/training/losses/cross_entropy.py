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

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode

if TYPE_CHECKING:
    from anemoi.models.data import Source
    from anemoi.models.data import TensorLayout

LOG = logging.getLogger(__name__)

# Largest deviation from a probability distribution accepted by the first-call check.
PROBABILITY_TOLERANCE = 1e-2


class CrossEntropyLoss(BaseLoss):
    """Cross-entropy loss for a categorical variable.

    The variables passed to the loss are the classes of one categorical variable: the predictions
    are class probabilities, for example from a ``SoftmaxBounding`` on the class variables, and the
    target is a one-hot or soft class distribution. With an ensemble, each member is scored on its
    own and the members' losses are averaged. A member's loss does not depend on the other members,
    so the loss does not reward the members for having spread: each member is trained towards the same
    calibrated probabilities, and each member's output is a probability on its own.

    The loss is returned per class, ``-q(c) log p(c)``, so that scalers and the reduction work as for
    any other loss. With the default ``squash_mode="avg"`` the variable dimension is averaged, so the
    reported loss is the cross-entropy divided by the number of classes.
    """

    name: str = "cross_entropy"

    def __init__(self, eps: float = 1e-6, ensemble_mean: bool = False, ignore_nans: bool = False, **kwargs) -> None:
        r"""Cross-entropy loss for a categorical variable.

        The prediction holds class probabilities, not logits: configure a ``SoftmaxBounding``
        (``anemoi.models.layers.bounding``) on the class variables, so that the model itself outputs
        probabilities. On its first forward call only, the loss checks that the predicted probabilities
        are non-negative and sum to one over the classes, and raises a ``ValueError`` otherwise, for
        example when the bounding is missing. Later batches are not checked.

        The cross-entropy is computed in float32 with autocast disabled. As in ``BinaryCrossEntropyLoss``,
        the loss value uses the probabilities clamped to at least :math:`\epsilon`, so a probability of
        exactly 0 gives a finite loss, and below :math:`\epsilon` the gradient is the one at :math:`\epsilon`
        (a straight-through clamp). With a softmax output the gradient is exact for probabilities above
        :math:`\epsilon`; below it, it keeps the right sign and shrinks roughly as :math:`p / \epsilon`.

        By default each ensemble member is scored on its own. With ``ensemble_mean=True`` the mean of the members'
        probabilities is scored instead (see the loss documentation for more information). With a single member,
        or a source without an ensemble axis, both are the same.

        Parameters
        ----------
        eps : float, optional
            Lower clamp of the predicted probabilities, by default 1e-6.
        ensemble_mean : bool, optional
            Score the mean of the ensemble members' probabilities instead of each member on its own,
            by default False.
        ignore_nans : bool, optional
            Ignore grid points where the target (any class) or the prediction (any class or member) is NaN,
            by default False.
        """
        super().__init__(ignore_nans=ignore_nans, **kwargs)
        if not 0.0 < eps < 1.0:
            msg = f"eps must be in (0, 1), got {eps}."
            raise ValueError(msg)
        self.eps = float(eps)
        self.ensemble_mean = bool(ensemble_mean)
        # Plain attributes, not buffers: they must not appear in the state_dict.
        self._probabilities_checked = False
        self._probability_error: torch.Tensor | None = None

    def _accumulate_probability_error(self, pred: torch.Tensor, variables: int) -> None:
        """Accumulate, without a host sync, the largest deviation of ``pred`` from a probability distribution.

        Points with a NaN prediction are left out. Called by ``_forward_impl`` for every tensor evaluated
        (a tabular source has one per sample) until ``forward`` has checked the result. Empty samples are safe.
        """
        with torch.no_grad():
            sum_error = (pred.sum(dim=variables) - 1.0).abs()
            negative = pred.clamp_max(0.0).neg().sum(dim=variables)
            error = (sum_error + negative).nan_to_num(nan=0.0)
            error = torch.cat([error.reshape(-1), error.new_zeros(1)]).amax()
            if self._probability_error is not None:
                error = torch.maximum(self._probability_error, error)
            self._probability_error = error

    def _raise_if_not_probabilities(self) -> None:
        """Check the accumulated deviation with one host sync, then mark the check as done."""
        error, self._probability_error = self._probability_error, None
        if error is None:
            return
        if not error.item() <= PROBABILITY_TOLERANCE:
            msg = (
                "CrossEntropyLoss predictions must be class probabilities that sum to one, but in the first batch "
                f"they deviate from a probability distribution by up to {error.item():.4g}. "
                "Configure a SoftmaxBounding on the class variables in model.bounding."
            )
            raise ValueError(msg)
        self._probabilities_checked = True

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
        def apply() -> torch.Tensor:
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

        if self._probabilities_checked:
            return apply()
        # First call: every tensor of the call (one per sample for tabular sources) is accumulated, then checked.
        self._probability_error = None
        try:
            loss = apply()
            self._raise_if_not_probabilities()
        finally:
            self._probability_error = None
        return loss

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
        """Per-class term ``-q(c) log p(c)``, over any ensemble members, then scaled and reduced.

        With an ensemble, the term is averaged over the members, or with ``ensemble_mean`` computed from the
        members' mean probability.

        ``pred`` holds the probabilities (of every member, with an ensemble) and ``target`` the class distribution,
        with the classes along the variables axis of ``layout``.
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

        if not self._probabilities_checked:
            self._accumulate_probability_error(pred, variables)

        if self.ignore_nans:
            # A grid point with a NaN in any class of the target, or of any member's prediction, does not
            # contribute: its target is set to zero for all classes.
            nan_dims = (variables,) if ensemble is None else (variables, ensemble)
            nan_point = torch.isnan(target).any(dim=nan_dims, keepdim=True) | torch.isnan(pred).any(
                dim=nan_dims,
                keepdim=True,
            )
            target = target.masked_fill(nan_point, 0.0)
            pred = pred.masked_fill(nan_point, 1.0)

        if ensemble is not None and self.ensemble_mean:
            # Score the ensemble-mean probability; the mean over members below is then over one member
            pred = pred.mean(dim=ensemble, keepdim=True)

        # Straight-through clamp: the forward value is clamped to [eps, inf), the gradient passes through unchanged.
        pred = pred + (pred.clamp_min(self.eps) - pred).detach()
        log_probs = torch.log(pred)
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
