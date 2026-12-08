# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING
from typing import Literal

import einops
import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.utils.enums import TensorDim

if TYPE_CHECKING:
    from anemoi.models.data import Source
    from anemoi.models.data import TensorLayout

LOGGER = logging.getLogger(__name__)


CRPSBackend = Literal["naive", "stable"]


class CRPS(BaseLoss):
    """Kernel CRPS loss for ensemble predictions."""

    def __init__(
        self,
        alpha: float = 0.95,
        backend: CRPSBackend = "stable",
        no_autocast: bool = True,
        ignore_nans: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Latitude- and (inverse-)variance-weighted kernel CRPS loss.

        ``alpha`` controls the interpolation between standard CRPS and fair CRPS. ``alpha=0`` gives standard
        CRPS, ``alpha=1`` gives fair CRPS, and values between 0 and 1 give the almost fair CRPS formulation.

        Parameters
        ----------
        alpha : float
            Factor for linear combination of fair (unbiased, ensemble variance component weighted by (ens-size-1)^-1)
            and standard CRPS (1.0 = fully fair, 0.0 = fully unfair)
        backend : {"naive", "stable"}
            Backend used for the point-wise CRPS calculation. The naive backend uses a simple loop over unordered
            ensemble-member pairs and avoids materializing the full pairwise tensor. The stable backend materializes
            pairwise tensors and uses the numerically stable all-pairs formulation.
        no_autocast : bool, optional
            Deactivate autocast for the kernel CRPS calculation
        ignore_nans : bool, optional
            Allow nans in the loss and apply methods ignoring nans for measuring the loss, by default False
        """
        super().__init__(ignore_nans=ignore_nans)

        self._validate_arguments(alpha, backend)

        self.alpha = alpha
        self.backend = backend
        self.no_autocast = no_autocast

    @staticmethod
    def _validate_arguments(alpha: float, backend: CRPSBackend) -> None:
        """Validate CRPS constructor arguments."""
        if not 0.0 <= alpha <= 1.0:
            msg = f"alpha must be in the range [0, 1], got {alpha}"
            raise ValueError(msg)
        if backend not in ("naive", "stable"):
            msg = f"Unknown CRPS backend {backend!r}. Expected one of: 'naive', 'stable'."
            raise ValueError(msg)

    def mask_nans(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: "TensorLayout",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask CRPS inputs while preserving each tensor's ensemble size."""
        ensemble_dim = layout.axis(TensorDim.ENSEMBLE_DIM)
        target_nan_mask = torch.isnan(target).any(dim=ensemble_dim, keepdim=True)
        pred_nan_mask = torch.isnan(pred).any(dim=ensemble_dim, keepdim=True)
        nan_mask = target_nan_mask | pred_nan_mask
        target = target.masked_fill(nan_mask, 0.0)
        pred = pred.masked_fill(nan_mask, 0.0)
        return pred, target

    def _kernel_crps(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        alpha: float | None = None,
        backend: CRPSBackend | None = None,
    ) -> torch.Tensor:
        """Kernel (ensemble) CRPS.

        Parameters
        ----------
        preds : torch.Tensor
            Predicted ensemble, shape (batch_size, n_out_steps, n_vars, latlon, ens_size).
        targets : torch.Tensor
            Ground truth, shape (batch_size, n_out_steps, n_vars, latlon, 1).
        alpha : float
            Factor for linear combination of fair (unbiased, ensemble variance component weighted by (ens-size-1)^-1)
            and standard CRPS (1.0 = fully fair, 0.0 = fully unfair).
        backend : {"naive", "stable"}
            Backend used for the point-wise CRPS calculation.

        Returns
        -------
        CRPS : torch.Tensor
            The point-wise kernel CRPS, shape (batch_size, n_out_steps, n_vars, latlon).
        """
        # Remove ensemble dim for ground truth.
        targets = targets.squeeze(-1)
        alpha = self.alpha if alpha is None else alpha
        backend = self.backend if backend is None else backend
        ens_size = preds.shape[-1]
        assert ens_size > 1, "Ensemble size must be greater than 1."

        if backend not in ("naive", "stable"):
            msg = f"Unknown CRPS backend {backend!r}. Expected one of: 'naive', 'stable'."
            raise ValueError(msg)
        kernel = self._kernel_crps_naive if backend == "naive" else self._kernel_crps_stable

        if not torch.is_grad_enabled():
            return self._kernel_crps_in_chunks(kernel, preds, targets, alpha)
        return kernel(preds, targets, alpha)

    # Max elements of a pairwise tensor built at once when no gradients are needed (2**28 = 1 GiB in float32).
    MAX_PAIRWISE_ELEMENTS = 2**28

    def _kernel_crps_in_chunks(
        self,
        kernel: Callable,
        preds: torch.Tensor,
        targets: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        """Run the kernel on chunks of its largest axis to bound memory; the kernel is pointwise there."""
        axis = max(range(preds.ndim - 1), key=lambda i: preds.shape[i])
        n = preds.shape[axis]
        chunk = max(1, self.MAX_PAIRWISE_ELEMENTS // (preds.numel() // n * preds.shape[-1]))
        if chunk >= n:
            return kernel(preds, targets, alpha)
        parts = [(i, min(chunk, n - i)) for i in range(0, n, chunk)]
        return torch.cat(
            [kernel(preds.narrow(axis, i, size), targets.narrow(axis, i, size), alpha) for i, size in parts],
            dim=axis,
        )

    @staticmethod
    def _kernel_crps_naive(preds: torch.Tensor, targets: torch.Tensor, alpha: float) -> torch.Tensor:
        """CRPS formulation using a simple loop over unordered ensemble-member pairs."""
        ens_size = preds.shape[-1]

        mae = torch.mean(torch.abs(targets[..., None] - preds), dim=-1)
        coef = -(alpha / (ens_size * (ens_size - 1)) + (1.0 - alpha) / (ens_size**2))

        ens_var = torch.zeros_like(mae)
        for i in range(ens_size - 1):
            ens_var += torch.sum(torch.abs(preds[..., i].unsqueeze(-1) - preds[..., i + 1 :]), dim=-1)

        return mae + coef * ens_var

    @staticmethod
    def _kernel_crps_stable(preds: torch.Tensor, targets: torch.Tensor, alpha: float) -> torch.Tensor:
        """CRPS formulation materializing pairwise tensors for the all-pairs formulation."""
        ens_size = preds.shape[-1]

        epsilon = (1.0 - alpha) / ens_size

        var = torch.abs(preds.unsqueeze(dim=-1) - preds.unsqueeze(dim=-2))
        diag = torch.eye(ens_size, dtype=torch.bool, device=preds.device)
        err_r = einops.repeat(
            torch.abs(preds - targets.unsqueeze(dim=-1)),
            "... ens -> ... n ens",
            n=ens_size,
        )

        mem_err = err_r * ~diag
        mem_err_transpose = mem_err.transpose(-1, -2)

        coef = 1.0 / (2.0 * ens_size * (ens_size - 1))
        return coef * torch.sum(mem_err + mem_err_transpose - (1 - epsilon) * var, dim=(-1, -2))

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
        y_pred: torch.Tensor,
        y_target: torch.Tensor,
        layout: "TensorLayout",
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "sum",
        valid_counts: torch.Tensor | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        is_sharded = grid_shard_slice is not None
        ensemble_axis = layout.axis(TensorDim.ENSEMBLE_DIM, ndim=y_pred.ndim)

        if self.ignore_nans:
            y_pred, y_target = self.mask_nans(y_pred, y_target, layout)

        context = (
            torch.amp.autocast(device_type=y_pred.device.type, enabled=False) if self.no_autocast else nullcontext()
        )
        with context:
            # `_kernel_crps` requires the ensemble axis to be last
            crps = self._kernel_crps(y_pred.movedim(ensemble_axis, -1), y_target.movedim(ensemble_axis, -1))

        crps = crps.unsqueeze(ensemble_axis)
        crps = self.scale(
            crps,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
        )

        return self.reduce(
            crps,
            layout=layout,
            squash=squash,
            squash_mode=squash_mode,
            group=group if is_sharded else None,
            valid_counts=self._counts_like(valid_counts, crps, layout, scaler_indices),
        )

    @property
    def name(self) -> str:
        return f"crps{self.alpha:.2f}"
