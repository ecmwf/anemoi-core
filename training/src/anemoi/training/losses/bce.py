# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import TYPE_CHECKING
from typing import Any

import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.data import TensorLayout
from anemoi.training.losses.base import FunctionalLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.losses.base import _tabular_shard_group

if TYPE_CHECKING:
    from anemoi.models.data import Source

LOGGER = logging.getLogger(__name__)


class BinaryCrossEntropyLoss(FunctionalLoss):
    """Binary cross-entropy with an optional focal term, for predicted probabilities."""

    name: str = "bce"

    def __init__(
        self,
        focal_gamma: float = 0.0,
        alpha: float | None = None,
        pos_weight: float = 1.0,
        eps: float = 1e-6,
        ensemble_mean: bool = False,
        ignore_nans: bool = False,
        **kwargs,
    ) -> None:
        r"""Binary cross-entropy (BCE) loss with an optional focal term.

        The prediction is a probability in [0, 1], for example the output of a sigmoid bounding,
        not a logit. With target :math:`y` and clamped prediction :math:`p`, the pointwise loss is

        .. math::

            L = -w_+ \, y \, (1 - p)^\gamma \log p - w_- \, (1 - y) \, p^\gamma \log (1 - p)

        with :math:`w_+ = \alpha \cdot \mathrm{pos\_weight}` and :math:`w_- = 1 - \alpha`
        (both :math:`1` apart from ``pos_weight`` when ``alpha`` is not set).
        With the defaults (``focal_gamma=0``, ``alpha=None``, ``pos_weight=1``) this is the plain BCE,
        equal to ``torch.nn.functional.binary_cross_entropy`` for predictions in :math:`[\epsilon, 1 - \epsilon]`.

        Warnings
        --------
        Only the plain BCE (``focal_gamma=0``, ``alpha=None``, ``pos_weight=1``) is a proper scoring rule,
        whose minimiser is the calibrated probability. With ``focal_gamma > 0``, ``alpha`` or
        ``pos_weight != 1`` the trained output is a score that ranks points, not a calibrated probability:
        choose a decision threshold on validation data and do not read the output as a probability.

        The loss is computed in float32 with autocast disabled, using explicit logarithms (the fused
        ``torch.nn.functional.binary_cross_entropy`` is not allowed under CUDA autocast).
        The loss value uses the prediction clamped to :math:`[\epsilon, 1 - \epsilon]`, so saturated predictions
        (exactly 0 or 1) give a finite loss. Outside that range the gradient is the one at the nearest bound
        (a straight-through clamp), so it stays non-zero and points the right way: confidently wrong points,
        including values outside [0, 1] from leaky bounds, keep learning.

        Use a bounding that keeps a gradient, such as ``SigmoidBounding`` or a leaky bounding
        (``LeakyHardtanhBounding``), both in ``anemoi.models.layers.bounding``. A plain ``HardtanhBounding``
        has zero gradient outside its range, which the loss cannot recover. Likewise, once a sigmoid output
        rounds to exactly 0 or 1 its own derivative is zero, so no loss can recover those points
        (in float32 this happens for logits above about 17).

        Gradients near saturation are as large as about :math:`1 / \epsilon` (times the weights). In float16
        they can exceed the maximum representable value (65504) and overflow, so float16 is not supported
        near saturation: train with bfloat16 or float32 mixed precision.

        With an ensemble, each member is scored on its own by default and the members' losses are averaged, so
        the loss does not reward the members for spread. With ``ensemble_mean=True`` the mean of the members'
        probabilities is scored instead. This scores the ensemble as a whole, and only the mean over the members
        is then a calibrated probability, not each member on its own. With a single member, both are the same.

        Points where the target is NaN are always excluded, whatever ``ignore_nans``, because the BCE of a
        zero-filled point is not zero. Excluded points contribute nothing to the loss and are also removed from
        its normalisation: the scaled loss is divided by the fraction of scaler weight that belongs to valid
        points, so the result is the weighted mean over the valid points only.
        With ``ignore_nans=True``, points where the prediction is NaN are excluded as well, otherwise a NaN
        prediction propagates to the loss. With ``ensemble_mean=True`` a point is excluded if the prediction of
        any member is NaN.

        The targets must be in [0, 1] in normalised space, which the loss cannot guarantee as it does not see the
        normaliser. On its first forward call only (all its samples), the loss checks the valid targets and raises
        a ``ValueError`` if any lie outside [0, 1], for example because the variable is standardised with
        ``mean-std``. Later batches are not checked, so the normaliser config remains the user's responsibility.

        Parameters
        ----------
        focal_gamma : float, optional
            Focusing parameter :math:`\gamma \ge 0` of the focal loss, by default 0.0 (plain BCE).
        alpha : float | None, optional
            Class balance in [0, 1]: weight :math:`\alpha` for positives and :math:`1 - \alpha` for negatives.
            By default None (no class balancing).
        pos_weight : float, optional
            Extra factor > 0 on the positive term, by default 1.0.
        eps : float, optional
            Clamp of the prediction to [eps, 1 - eps], by default 1e-6. With a sigmoid output the gradient is
            exact for logits within about :math:`\pm\log(1/\epsilon)` (about :math:`\pm 13.8` at the default).
            Beyond that it keeps the right sign but shrinks roughly as :math:`p / \epsilon` in the lower tail
            and :math:`(1 - p) / \epsilon` in the upper tail, until the sigmoid itself saturates (see above).
        ensemble_mean : bool, optional
            Score the mean of the ensemble members' probabilities instead of each member on its own,
            by default False.
        ignore_nans : bool, optional
            Also exclude points where the prediction is NaN, by default False.
        """
        super().__init__(ignore_nans=ignore_nans, **kwargs)
        if focal_gamma < 0:
            msg = f"focal_gamma must be >= 0, got {focal_gamma}."
            raise ValueError(msg)
        if alpha is not None and not 0.0 <= alpha <= 1.0:
            msg = f"alpha must be in [0, 1], got {alpha}."
            raise ValueError(msg)
        if pos_weight <= 0:
            msg = f"pos_weight must be > 0, got {pos_weight}."
            raise ValueError(msg)
        if not 0.0 < eps < 0.5:
            msg = f"eps must be in (0, 0.5), got {eps}."
            raise ValueError(msg)
        self.focal_gamma = float(focal_gamma)
        self.alpha = None if alpha is None else float(alpha)
        self.pos_weight = float(pos_weight)
        self.eps = float(eps)
        self.ensemble_mean = bool(ensemble_mean)
        # Plain attributes, not buffers: they must not appear in the state_dict.
        self._target_range_checked = False
        self._target_range_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _accumulate_target_range(self, target: torch.Tensor, valid: torch.Tensor) -> None:
        """Accumulate, without a host sync, whether any valid target is outside [0, 1] and their min and max.

        Called by ``_forward_impl`` for every tensor evaluated (a tabular source has one per sample) until
        ``_apply_pairwise`` has checked the accumulated result. Empty samples are safe.
        """
        t = target.float()
        bad = (((t < 0) | (t > 1)) & valid).any()
        inf = torch.full((1,), torch.inf, dtype=t.dtype, device=t.device)
        low = torch.cat([torch.where(valid, t, inf).reshape(-1), inf]).amin()
        high = torch.cat([torch.where(valid, t, -inf).reshape(-1), -inf]).amax()
        if self._target_range_stats is not None:
            old_bad, old_low, old_high = self._target_range_stats
            bad, low, high = old_bad | bad, torch.minimum(old_low, low), torch.maximum(old_high, high)
        self._target_range_stats = (bad, low, high)

    def _raise_if_target_out_of_range(self) -> None:
        """Check the accumulated target range with one host sync, then mark the check as done."""
        stats, self._target_range_stats = self._target_range_stats, None
        if stats is None:
            return
        bad, low, high = stats
        if bad.item():
            msg = (
                "BinaryCrossEntropyLoss targets must be in [0, 1], in normalised space, but the first batch has "
                f"valid targets from {low.item():.4g} to {high.item():.4g}. "
                "The variable is probably normalised with 'mean-std' or 'std' (variables not listed in the "
                "normaliser config get its 'default' method, often 'mean-std'). List it under 'none' (or use "
                "'min-max' or 'max') in data.datasets.<dataset>.processors.normalizer.config."
            )
            raise ValueError(msg)
        self._target_range_checked = True

    def calculate_difference(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate the pointwise BCE or focal loss.

        NaN values are not handled here, see ``_forward_impl``.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted probabilities, shape (bs, time, ensemble, lat*lon, n_outputs)
        target : torch.Tensor
            Target in [0, 1], shape (bs, time, ensemble, lat*lon, n_outputs)

        Returns
        -------
        torch.Tensor
            Pointwise loss in float32
        """
        with torch.autocast(device_type=pred.device.type, enabled=False):
            # Straight-through clamp in float32: the forward value is clamped to [eps, 1 - eps], the gradient
            # passes through unchanged. In float16 or bfloat16, 1 - eps would round to 1 and log1p(-p) to -inf.
            pf = pred.float()
            p = pf + (pf.clamp(self.eps, 1.0 - self.eps) - pf).detach()
            y = target.float()

            pos = -torch.log(p)
            neg = -torch.log1p(-p)
            if self.focal_gamma != 0.0:
                pos = pos * (1.0 - p) ** self.focal_gamma
                neg = neg * p**self.focal_gamma

            w_pos = self.pos_weight if self.alpha is None else self.pos_weight * self.alpha
            w_neg = 1.0 if self.alpha is None else 1.0 - self.alpha
            return w_pos * y * pos + w_neg * (1.0 - y) * neg

    def _apply_pairwise(
        self,
        pred: "Source",
        target: "Source",
        func: Any,
        *,
        group: ProcessGroup | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Apply the loss to aligned sources, refusing tabular targets split across ``group``."""
        if target.is_tabular and _tabular_shard_group(target, group) is not None:
            msg = "BinaryCrossEntropyLoss does not support tabular targets that are split across ranks."
            raise NotImplementedError(msg)
        if self._target_range_checked:
            return super()._apply_pairwise(pred, target, func, group=group, **kwargs)
        # First call: every sample of the call (one per sample for tabular sources) is accumulated, then checked.
        self._target_range_stats = None
        try:
            loss = super()._apply_pairwise(pred, target, func, group=group, **kwargs)
            self._raise_if_target_out_of_range()
        finally:
            self._target_range_stats = None
        return loss

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        weights: torch.Tensor | None = None,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        valid_counts: torch.Tensor | None = None,  # noqa: ARG002
        **_kwargs,
    ) -> torch.Tensor:
        """Calculates the area-weighted scaled loss over the valid (non-NaN) points.

        Unlike the inherited implementation, the NaN mask is taken from ``pred`` and ``target`` before
        any value is replaced, and the loss is renormalised over the valid points. The renormalisation
        replaces the tabular ``valid_counts`` of the base class, so these are not used.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted probabilities, laid out as ``layout``.
        target : torch.Tensor
            Target tensor, laid out as ``layout``.
        layout : TensorLayout
            Layout describing the logical axes of ``pred`` and ``target``.
        weights : torch.Tensor | None, optional
            Weights multiplying the pointwise loss before the scalers, by default None.
        squash : bool, optional
            Reduce the variable dimension, by default True.
        scaler_indices : tuple[int, ...], optional
            Indices to subset the calculated scaler with, by default None.
        without_scalers : list[str] | list[int] | None, optional
            List of scalers to exclude from scaling. Can be list of names or dimensions to exclude.
            By default None.
        grid_shard_slice : slice, optional
            Slice of the grid if x comes sharded, by default None.
        group : ProcessGroup, optional
            Distributed group, by default None.
        squash_mode : {"avg", "sum"}, optional
            Reduction mode for the variable dimension, by default ``"avg"``.
        valid_counts : torch.Tensor | None, optional
            Unused, see above.
        **_kwargs
            Additional keyword arguments.

        Returns
        -------
        torch.Tensor
            Weighted loss.
        """
        if squash_mode not in ("avg", "sum"):
            msg = f"Invalid squash_mode '{squash_mode}'. Supported modes are: 'avg', 'sum'"
            raise ValueError(msg)

        group = group if grid_shard_slice is not None else None
        ensemble = layout.axis("ensemble", ndim=pred.ndim) if layout.has_axis("ensemble") else None

        with torch.autocast(device_type=pred.device.type, enabled=False):
            # The mask must be taken before values are replaced: a zero-filled point is not neutral for BCE.
            valid = ~torch.isnan(target)
            if self.ignore_nans:
                # Not in place: with an ensemble the prediction has more members than the target.
                valid = valid & ~torch.isnan(pred)
            if not self._target_range_checked:
                self._accumulate_target_range(target, valid)
            if ensemble is not None and self.ensemble_mean:
                # Score the members' mean probability; a point is valid only if it is valid for every member.
                valid = valid.all(dim=ensemble, keepdim=True)
                pred = pred.mean(dim=ensemble, keepdim=True)
            pred = pred.float().masked_fill(~valid, 0.5)
            target = target.float().masked_fill(~valid, 0.0)

            out = torch.where(valid, self.calculate_difference(pred, target), 0.0)
            if weights is not None:
                out = out * weights

            def scaled_reduce(x: torch.Tensor) -> torch.Tensor:
                x = self.scale(
                    x,
                    scaler_indices,
                    layout=layout,
                    without_scalers=without_scalers,
                    grid_shard_slice=grid_shard_slice,
                )
                return self.reduce(x, layout=layout, squash=False, group=group)

            loss = scaled_reduce(out)
            with torch.no_grad():
                valid_weight = scaled_reduce(valid.to(out.dtype))
                total_weight = scaled_reduce(torch.ones_like(out))
                # Weighted mean over the valid points only; a variable without valid points gives 0.
                norm = torch.where(
                    valid_weight > 0,
                    total_weight / valid_weight.clamp_min(torch.finfo(out.dtype).tiny),
                    0,
                )
            loss = loss * norm

            if not squash:
                return loss
            return loss.mean() if squash_mode == "avg" else loss.sum()
