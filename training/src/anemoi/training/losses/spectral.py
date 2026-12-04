# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Spectral-domain losses.

This module consolidates spectral losses that were historically split across
`spatial.py` and `spectral.py`.

Notes
-----
* These losses operate on tensors whose *spatial* dimension is flattened
  (i.e. `(..., grid, variables)`), and internally reshape to 2D grids for FFT2D.
* For backwards compatibility, legacy class names (e.g. ``LogFFT2Distance``)
  are kept.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING
from typing import Literal

import einops
import torch

from anemoi.graphs.projection_helpers import DEFAULT_DATASET_NAME
from anemoi.models.data.utils import apply_pairwise
from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.graph_provider import ProjectionGraphProvider
from anemoi.models.layers.sparse_projector import SparseProjector
from anemoi.models.layers.spectral_transforms import DCT2D
from anemoi.models.layers.spectral_transforms import FFT2D
from anemoi.models.layers.spectral_transforms import Cartesian2DTransform
from anemoi.models.layers.spectral_transforms import OctahedralSHT
from anemoi.models.layers.spectral_transforms import ReducedSHT
from anemoi.models.layers.spectral_transforms import RegularSHT
from anemoi.models.layers.spectral_transforms import SpectralTransform
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import Squash_mode
from anemoi.training.losses.kcrps import CRPS
from anemoi.training.losses.kcrps import CRPSBackend
from anemoi.training.utils.enums import TensorDim

if TYPE_CHECKING:
    from torch.distributed.distributed_c10d import ProcessGroup
    from torch_geometric.data import HeteroData

    from anemoi.models.data import TensorLayout
    from anemoi.models.data.sources import Source
    from anemoi.models.distributed.shapes import ShardSizes
    from anemoi.models.layers.projection_backend import ProjectionBackend
    from anemoi.training.losses.scaler_tensor import ScaleTensor

LOGGER = logging.getLogger(__name__)


def _assert_spectral_scalers_compatible(scaler_tensor: ScaleTensor, n_spectral: int) -> None:
    """Assert that all grid-dimension scalers are spectral-compatible.

    In spectral losses the grid dimension holds spectral modes, not grid
    points.  Any scaler registered on ``TensorDim.GRID`` must therefore
    originate from a :class:`SpectralDimensionScaler` (i.e. be sized to the
    flattened spectral dimension) rather than from a spatial scaler (e.g. area
    weights sized to the number of grid points).

    Parameters
    ----------
    scaler_tensor : ScaleTensor
        The ``ScaleTensor`` attached to the loss.
    n_spectral : int
        Size of the flattened spectral dimension in the loss tensor.
    """
    for name, (dims, tensor) in scaler_tensor.tensors.items():
        if TensorDim.GRID not in dims:
            continue
        grid_idx = list(dims).index(TensorDim.GRID)
        scaler_grid_size = tensor.shape[grid_idx]
        assert scaler_grid_size == n_spectral or scaler_grid_size == 1, (
            f"Scaler '{name}' is registered on the grid dimension with size "
            f"{scaler_grid_size}, but the spectral loss has a target with spectral "
            f"dimension of size {n_spectral}. Grid-dimension scalers in "
            f"spectral losses must be SpectralDimensionScalers with matching size."
        )


class SpectralLoss(BaseLoss):
    """Base class for spectral losses."""

    transform: SpectralTransform
    needs_graph_data: bool = True
    needs_data_node_name: bool = True

    def __init__(
        self,
        transform: Literal[
            "fft2d",
            "regular_sht",
            "reduced_sht",
            "octahedral_sht",
            "dct2d",
        ] = "fft2d",
        *,
        subgrid: tuple[int, int | None] | None = None,
        projection_config: object | None = None,
        graph_data: HeteroData | None = None,
        data_node_name: str = DEFAULT_DATASET_NAME,
        sparse_projector_backend: ProjectionBackend = "triton",
        ignore_nans: bool = False,
        scalers: list | None = None,
        **kwargs,
    ) -> None:
        """Create a spectral loss.

        Parameters
        ----------
        transform
            Spectral transform type.
        subgrid
            Optional ``(start, end)`` slice applied to the grid before the transform;
            ``end=None`` runs to the last gridpoint.
        projection_config
            Optional sparse-projection config applied after the slice and before the
            transform. See
            :meth:`~anemoi.models.layers.graph_provider.ProjectionGraphProvider.from_config`
            for the supported modes.
        graph_data
            Model graph; required when *projection_config* uses edge or target-grid mode.
        data_node_name
            Node type in *graph_data* holding the data-grid coordinates.
        sparse_projector_backend
            ``"triton"`` (default) or ``"torch"``, see :class:`~anemoi.models.layers.sparse_projector.SparseProjector`.
        ignore_nans
            Must be False; spectral losses cannot handle missing values.
        scalers
            Accepted for config backwards-compatibility; scaling is handled by BaseLoss.
        kwargs
            Forwarded to the spectral transform.
        """
        assert not ignore_nans, "Spectral losses cannot handle missing values; ignore_nans must be False"
        BaseLoss.__init__(self, ignore_nans=ignore_nans)

        # Backwards-compatibility: older configs pass scalers to the loss ctor.
        _ = scalers  # intentionally unused
        kwargs.pop("scalers", None)

        # Spectral transforms still need complete spatial grids. For sharded
        # batches we temporarily transpose from grid-sharded to channel-sharded
        # layout, run the projection/transform on the full grid, then go back
        # to per-mode sharding before scaling/reduction.
        self.supports_sharding = True

        # subgrid selects a contiguous block of the grid before the transform. This only makes
        # sense for the Cartesian transforms (FFT2D/DCT2D); spherical harmonic transforms need the
        # whole domain to compute the spectra, so reject an explicit subgrid for them.
        if subgrid is not None and transform in ("regular_sht", "reduced_sht", "octahedral_sht"):
            msg = (
                f"subgrid is not supported for the '{transform}' transform: "
                "spherical harmonic transforms require the full grid"
            )
            raise ValueError(msg)
        self.subgrid = slice(*(subgrid or (0, None)))
        self.projection_provider = ProjectionGraphProvider.from_config(
            projection_config,
            graph_data=graph_data,
            data_node_name=data_node_name,
            backend=sparse_projector_backend,
        )
        if self.projection_provider is not None:
            self.projector = SparseProjector()

        if transform == "fft2d":
            LOGGER.info("Using FFT2D spectral transform in spectral loss.")
            self.transform = FFT2D(**kwargs)
        elif transform == "dct2d":
            LOGGER.info("Using DCT2D spectral transform in spectral loss.")
            self.transform = DCT2D(**kwargs)
        elif transform == "regular_sht":
            LOGGER.info("Using regular-grid SHT spectral transform in spectral loss.")
            self.transform = RegularSHT(**kwargs)
        elif transform == "reduced_sht":
            # expected additional args: grid
            # optional args: truncation, use_graphed_rfft
            LOGGER.info("Using ReducedSHT spectral transform in spectral loss.")
            self.transform = ReducedSHT(**kwargs)
        elif transform == "octahedral_sht":
            # expected additional args: nlat
            # optional args: truncation, use_graphed_rfft
            LOGGER.info("Using Octahedral SHT spectral transform in spectral loss.")
            self.transform = OctahedralSHT(**kwargs)
        else:
            msg = f"Unknown transform type: {transform}"
            raise ValueError(msg)

    @property
    def needs_shard_layout_info(self) -> bool:
        return True

    @staticmethod
    def _resolve_dims(layout: TensorLayout, ndim: int, grid_dim: int | None) -> tuple[int, int]:
        """Return the (grid, variables) tensor axes as ints, taken from ``layout`` unless ``grid_dim`` is given."""
        grid_dim = layout.axis(TensorDim.GRID, ndim=ndim) if grid_dim is None else grid_dim % ndim
        return grid_dim, layout.axis(TensorDim.VARIABLE, ndim=ndim)

    def _select_subgrid(self, x: torch.Tensor, grid_dim: int = -2) -> torch.Tensor:
        # Obtain a subgrid by slicing the grid dim as a view, avoiding an explicit index-tensor allocation.
        index = [slice(None)] * x.ndim
        index[grid_dim] = self.subgrid
        return x[tuple(index)]

    def _select_and_project(self, x: torch.Tensor) -> torch.Tensor:
        # the spectral transforms expect (..., grid, variables)
        x = self._select_subgrid(x, grid_dim=-2)
        LOGGER.debug("Spectral loss: shape after subgrid selection: %s", tuple(x.shape))
        if self.projection_provider is not None:
            x = self.projector(x, self.projection_provider)
            LOGGER.debug("Spectral loss: shape after projection: %s", tuple(x.shape))
        return x

    def _to_spectral(self, x: torch.Tensor) -> torch.Tensor:
        """Select the node subset and optionally project to the target grid, then transform to the spectral domain."""
        return self.transform.forward(self._select_and_project(x))

    def _to_spectral_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Transform to spectral domain and flatten the transformed dims into one "mode" axis."""
        x_spec = self._to_spectral(x)
        # the transform splits the single grid dim into two spectral dims; flatten them back to one
        return x_spec.flatten(start_dim=x_spec.ndim - 3, end_dim=-2)

    def _prepare_for_spectral_transform(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        group: ProcessGroup | None,
        grid_shard_slice: slice | None,
        grid_shard_sizes: ShardSizes,
        grid_dim: int,
        variable_dim: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int] | None]:
        """Move grid-sharded tensors to full-grid, channel-sharded layout."""
        is_grid_sharded = grid_shard_slice is not None
        has_shard_sizes = grid_shard_sizes is not None
        if is_grid_sharded != has_shard_sizes:
            msg = "Spectral losses require grid_shard_slice and grid_shard_sizes to be provided."
            raise ValueError(msg)

        if not is_grid_sharded:
            return pred, target, None

        if group is None:
            msg = "Spectral losses require a process group for sharded inputs."
            raise ValueError(msg)

        channel_shard_sizes_pred = get_shard_sizes(pred, variable_dim, group)
        channel_shard_sizes_target = get_shard_sizes(target, variable_dim, group)
        if channel_shard_sizes_pred != channel_shard_sizes_target:
            msg = (
                "Prediction and target variable shard sizes must match for spectral losses: "
                f"{channel_shard_sizes_pred} != {channel_shard_sizes_target}"
            )
            raise ValueError(msg)

        pred = all_to_all_transpose(
            pred,
            variable_dim,
            channel_shard_sizes_pred,
            grid_dim,
            grid_shard_sizes,
            group,
        )
        target = all_to_all_transpose(
            target,
            variable_dim,
            channel_shard_sizes_target,
            grid_dim,
            grid_shard_sizes,
            group,
        )

        return pred, target, channel_shard_sizes_pred

    def _reshard_spectral_loss(
        self,
        loss_tensor: torch.Tensor,
        group: ProcessGroup | None,
        channel_shard_sizes: list[int] | None,
        spectral_grid_dim: int,
        variable_dim: int = -1,
    ) -> tuple[torch.Tensor, slice | None, int]:
        """Move a full-mode, channel-sharded loss back to mode-sharded layout and report its global slice.

        When the input is unsharded, return it unchanged with no global slice.
        """
        if channel_shard_sizes is None:
            return loss_tensor, None, loss_tensor.size(spectral_grid_dim)

        if group is None:
            msg = "Spectral losses require a process group when channel_shard_sizes is provided."
            raise ValueError(msg)

        spectral_shard_sizes = get_shard_sizes(loss_tensor, spectral_grid_dim, group)
        rank = torch.distributed.get_rank(group)
        spectral_shard_start = sum(spectral_shard_sizes[:rank])
        spectral_shard_slice = slice(
            spectral_shard_start,
            spectral_shard_start + spectral_shard_sizes[rank],
        )
        global_spectral_size = sum(spectral_shard_sizes)
        loss_tensor = all_to_all_transpose(
            loss_tensor,
            spectral_grid_dim,
            spectral_shard_sizes,
            variable_dim,
            channel_shard_sizes,
            group,
        )
        return loss_tensor, spectral_shard_slice, global_spectral_size

    def forward(
        self,
        pred: Source,
        target: Source,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        squash_mode: Squash_mode = "avg",
        **kwargs,
    ) -> torch.Tensor:
        """Dispatch to the tensor-level _forward_impl via the source view's layout."""
        return apply_pairwise(
            pred,
            target,
            self._forward_impl,
            squash=squash,
            scaler_indices=scaler_indices,
            without_scalers=without_scalers,
            grid_shard_slice=grid_shard_slice,
            group=group,
            squash_mode=squash_mode,
            **kwargs,
        )


class SpectralAMSELoss(SpectralLoss):
    r"""Adjusted Mean Squared Error (AMSE) loss in spectral domain.

    Implements the AMSE formula from Subich et al. (arXiv:2501.19374, 2025):

    .. math::

        \text{AMSE} = \sum_L \left[
            \left( \sqrt{S^\text{pred}_L} - \sqrt{S^\text{target}_L} \right)^2
            + 2 \max\!\left(S^\text{pred}_L,\, S^\text{target}_L\right)
              \left(1 - \gamma_L \right)
        \right]

    where

    .. math::

        S_L = \sum_{M=-L}^{L} \left| c_{L,M} \right|^2, \qquad
        \gamma_L = \frac{
            \operatorname{Re}\!\left[\sum_{M=-L}^{L} c^\text{pred}_{L,M}
                \overline{c^\text{target}_{L,M}}\right]
        }{
            \sqrt{S^\text{pred}_L}\,\sqrt{S^\text{target}_L} + \varepsilon
        }.

    The sum over :math:`M` is performed before the nonlinear AMSE computation.

    The physical interpretation of :math:`L` and :math:`M` depends on the
    spectral transform:

    - ``regular_sht`` / ``octahedral_sht`` / ``reduced_sht``: :math:`L` is the total wavenumber
      and :math:`M` is the zonal wavenumber, consistent with the original paper.
      The sum over :math:`M` gives per-total-wavenumber power spectra.
      Only :math:`M \ge 0` is stored. For a real field the :math:`M < 0` terms equal
      those at :math:`M > 0`, so the latter are counted twice.
      With the transform's coefficients, :math:`\sum_L S_L` is :math:`(4\pi)^2` times the
      area-weighted mean square of the field.
    - ``fft2d`` / ``dct2d``: the ``(ky, kx)`` spectral plane is binned into integer
      radial-wavenumber bands :math:`L = \mathrm{round}(\sqrt{k_y^2 + k_x^2})`, and the
      sum is taken over each band. :math:`L` is then the radial wavenumber; the per-band
      terms have a slightly different physical meaning than under the SHT but the
      formulation is unchanged. Patch-wise FFT2D (``patch_size`` set) is not supported.

    The loss uses the transform's coefficients as they are and sums over :math:`L`. Like
    the other spectral losses, it leaves the normalisation over the spectral dimension to
    the spectral scalers (see ``SpectralDimensionScaler``).
    """

    def __init__(self, *args, eps: float = 1e-8, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # assert if PSD is defined for the transform, since AMSE relies on it
        assert hasattr(self.transform, "power_spectral_density") and callable(
            self.transform.power_spectral_density,
        ), "spectral transform used in SpectralAdjustedMeanSquaredError must contain a PSD method"
        assert hasattr(self.transform, "cross_spectral_density") and callable(
            self.transform.cross_spectral_density,
        ), "spectral transform used in SpectralAdjustedMeanSquaredError must contain a cross-spectrum method"
        # Patch-wise FFT2D yields a per-patch (ky, kx) plane that breaks the per-L contract.
        assert getattr(self.transform, "patch_size", None) is None, (
            "SpectralAMSELoss does not support patch-wise FFT2D; set patch_size=None"
        )
        # AMSE uses the Cartesian PSD/CSD path, which needs the radial-band index.
        if isinstance(self.transform, Cartesian2DTransform):
            self.transform.register_radial_bands()
        self.eps = eps

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        squash_mode: str = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        grid_dim, variable_dim = self._resolve_dims(layout, pred.ndim, grid_dim)
        pred, target, channel_shard_sizes = self._prepare_for_spectral_transform(
            pred,
            target,
            group,
            grid_shard_slice,
            grid_shard_sizes,
            grid_dim,
            variable_dim,
        )
        is_sharded = channel_shard_sizes is not None
        group = group if is_sharded else None

        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            # transform to spectral domain: [B, T, E, grid, vars] -> [B, T, E, L, M, vars]
            # don't flatten to modes here since we need to calculate PSD and coherence per-L
            pred_spec = self._to_spectral(pred)
            target_spec = self._to_spectral(target)

            # per-L PSD: [B, T, E, L, vars]
            psd_pred = self.transform.power_spectral_density(pred_spec)
            psd_target = self.transform.power_spectral_density(target_spec)
            # cross-spectrum summed over M: [B, T, E, L, vars]
            cross = self.transform.cross_spectral_density(pred_spec, target_spec)

            amp_pred = torch.sqrt(psd_pred + self.eps)
            amp_target = torch.sqrt(psd_target + self.eps)
            coherence = cross / (amp_pred * amp_target + self.eps)

            # per-L AMSE: [B, T, E, L, vars]
            amse_per_l = (amp_pred - amp_target) ** 2 + 2 * torch.maximum(psd_pred, psd_target) * (1 - coherence)

        amse_per_l, spectral_shard_slice, global_spectral_size = self._reshard_spectral_loss(
            amse_per_l,
            group,
            channel_shard_sizes,
            grid_dim,
            variable_dim,
        )
        _assert_spectral_scalers_compatible(self.scaler, global_spectral_size)
        result = self.scale(
            amse_per_l,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=spectral_shard_slice,
        )
        return self.reduce(result, layout=layout, squash=squash, group=group, squash_mode=squash_mode)


class PowerSpectrumLoss(SpectralLoss):
    r"""PSL: L2 loss on power-per-wavenumber in spectral domain.

    This loss compares the power spectrum
    (energy per total wavenumber) of prediction and target.

    **Steps:**

    1. Apply the spectral transform to ``pred`` and ``target``.
       The result has shape ``(..., L, M, variables)`` where ``L`` is the total
       wavenumber and ``M`` is the zonal wavenumber.
    2. Compute the power per total wavenumber by summing ``|coeff|²`` over
       ``m = -l..l``. Only ``m >= 0`` is stored, and for a real field
       ``|X(l, -m)| = |X(l, m)|``, so terms with ``m > 0`` are counted twice::

           amp(x) = |X(l, 0)|² + 2 * sum_{m>0} |X(l, m)|²      shape: (..., L, variables)

    3. Compute the squared difference of the power spectra::

           diff = (amp(pred) - amp(target))²

    4. Apply scalers and reduce to produce the final scalar loss.

    .. math::
        \mathcal{L} = \sum_l \bigl( \sum_{m=-l}^{l} |\hat{F}_{lm}|^2
                                   - \sum_{m=-l}^{l} |F_{lm}|^2 \bigr)^2 .

    With the 2D Cartesian transforms (``fft2d``, ``dct2d``), the ``(ky, kx)`` plane is
    binned into radial-wavenumber bands :math:`l = \mathrm{round}(\sqrt{k_y^2 + k_x^2})`
    and the power is summed per band. Patch-wise FFT2D (``patch_size`` set) is not
    supported.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert hasattr(self.transform, "power_spectral_density") and callable(
            self.transform.power_spectral_density,
        ), "spectral transform used in PowerSpectrumLoss must contain a power_spectral_density method"
        # Patch-wise FFT2D yields a per-patch (ky, kx) plane that breaks the per-L contract.
        assert getattr(self.transform, "patch_size", None) is None, (
            "PowerSpectrumLoss does not support patch-wise FFT2D; set patch_size=None"
        )
        # The Cartesian PSD sums |coeff|^2 per radial band, which needs the band index.
        if isinstance(self.transform, Cartesian2DTransform):
            self.transform.register_radial_bands()

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        grid_dim, variable_dim = self._resolve_dims(layout, pred.ndim, grid_dim)
        pred, target, channel_shard_sizes = self._prepare_for_spectral_transform(
            pred,
            target,
            group,
            grid_shard_slice,
            grid_shard_sizes,
            grid_dim,
            variable_dim,
        )
        is_sharded = channel_shard_sizes is not None
        group = group if is_sharded else None

        sc_pred = self._to_spectral(pred)
        sc_target = self._to_spectral(target)
        pred_amp = self.transform.power_spectral_density(sc_pred)
        target_amp = self.transform.power_spectral_density(sc_target)
        diff = (pred_amp - target_amp) ** 2

        diff, spectral_shard_slice, global_spectral_size = self._reshard_spectral_loss(
            diff,
            group,
            channel_shard_sizes,
            grid_dim,
            variable_dim,
        )
        _assert_spectral_scalers_compatible(self.scaler, global_spectral_size)
        result = self.scale(
            diff,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=spectral_shard_slice,
        )
        return self.reduce(result, layout=layout, squash=squash, group=group, squash_mode=squash_mode)


class LogSpectralDistance(SpectralLoss):
    r"""Log Spectral Distance (LSD).

    For spherical harmonic transforms, modes with ``m > 0`` are counted twice to account for
    ``-m``, and the unused entries with ``m > l`` are ignored.
    """

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        grid_dim, variable_dim = self._resolve_dims(layout, pred.ndim, grid_dim)
        pred, target, channel_shard_sizes = self._prepare_for_spectral_transform(
            pred,
            target,
            group,
            grid_shard_slice,
            grid_shard_sizes,
            grid_dim,
            variable_dim,
        )
        is_sharded = channel_shard_sizes is not None
        group = group if is_sharded else None
        eps = torch.finfo(pred.dtype).eps

        pred_spectral = self._to_spectral_flat(pred)
        target_spectral = self._to_spectral_flat(target)

        power_pred = torch.abs(pred_spectral) ** 2
        power_tgt = torch.abs(target_spectral) ** 2

        log_diff = torch.log(power_tgt + eps) - torch.log(power_pred + eps)
        sq_log_diff = self.transform.weight_modes(log_diff**2, mode_dim=-2)
        sq_log_diff, spectral_shard_slice, global_spectral_size = self._reshard_spectral_loss(
            sq_log_diff,
            group,
            channel_shard_sizes,
            grid_dim,
            variable_dim,
        )

        _assert_spectral_scalers_compatible(self.scaler, global_spectral_size)
        result = self.scale(
            sq_log_diff,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=spectral_shard_slice,
        )
        return torch.sqrt(self.reduce(result, layout=layout, squash=squash, group=group, squash_mode=squash_mode) + eps)


class FourierCorrelationLoss(SpectralLoss):
    r"""Fourier Correlation Loss (FCL).

    For spherical harmonic transforms, modes with ``m > 0`` are counted twice to account for
    ``-m``, and the unused entries with ``m > l`` are ignored.
    """

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        grid_dim, variable_dim = self._resolve_dims(layout, pred.ndim, grid_dim)
        pred, target, channel_shard_sizes = self._prepare_for_spectral_transform(
            pred,
            target,
            group,
            grid_shard_slice,
            grid_shard_sizes,
            grid_dim,
            variable_dim,
        )
        is_sharded = channel_shard_sizes is not None
        group = group if is_sharded else None
        eps = torch.finfo(pred.dtype).eps

        pred_spectral = self._to_spectral_flat(pred)
        target_spectral = self._to_spectral_flat(target)

        # compute correlation per mode before applying any external weighting
        # keeps the ratio bounded by Cauchy-Schwarz (up to numerical error)
        cross = torch.real(pred_spectral * torch.conj(target_spectral))
        denom = torch.sqrt(torch.abs(pred_spectral) ** 2 * torch.abs(target_spectral) ** 2 + eps)
        correlation = torch.clamp(cross / denom, min=-1.0, max=1.0)

        result = self.transform.weight_modes(1 - correlation, mode_dim=-2)

        result, spectral_shard_slice, global_spectral_size = self._reshard_spectral_loss(
            result,
            group,
            channel_shard_sizes,
            grid_dim,
            variable_dim,
        )
        _assert_spectral_scalers_compatible(self.scaler, global_spectral_size)
        result = self.scale(
            result,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=spectral_shard_slice,
        )
        return self.reduce(result, layout=layout, squash=squash, group=group, squash_mode=squash_mode)


class LogFFT2Distance(LogSpectralDistance):
    """Backwards compatible alias for log spectral distance on FFT2D grids."""

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        ignore_nans: bool = False,
        scalers: list | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            transform="fft2d",
            x_dim=x_dim,
            y_dim=y_dim,
            ignore_nans=ignore_nans,
            scalers=scalers,
            **kwargs,
        )


class SpectralCRPSLoss(SpectralLoss, CRPS):
    """CRPS computed in spectral space using arbitrary spectral transforms.

    Works with:
      - FFT2D
      - DCT2D
      - Regular SHT (Gaussian or equiangular latitudes)
      - Reduced SHT
      - Octahedral SHT

    For spherical harmonic transforms, coefficients with ``m > 0`` are counted twice to account
    for ``-m``, and the unused entries with ``m > l`` are ignored.
    """

    def __init__(
        self,
        transform: Literal[
            "fft2d",
            "dct2d",
            "regular_sht",
            "reduced_sht",
            "octahedral_sht",
        ] = "fft2d",
        *,
        x_dim: int | None = None,
        y_dim: int | None = None,
        alpha: float = 1.0,
        backend: CRPSBackend = "stable",
        no_autocast: bool = True,
        coefficient_magnitude: bool = False,
        ignore_nans: bool = False,
        scalers: list | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            transform=transform,
            x_dim=x_dim,
            y_dim=y_dim,
            ignore_nans=ignore_nans,
            scalers=scalers,
            **kwargs,
        )
        self._validate_arguments(alpha, backend)
        self.alpha = alpha
        self.backend = backend
        self.no_autocast = no_autocast
        self.coefficient_magnitude = coefficient_magnitude

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        squash: bool = True,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        squash_mode: Squash_mode = "avg",
        **_kwargs,
    ) -> torch.Tensor:
        grid_dim, variable_dim = self._resolve_dims(layout, pred.ndim, grid_dim)
        pred, target, channel_shard_sizes = self._prepare_for_spectral_transform(
            pred,
            target,
            group,
            grid_shard_slice,
            grid_shard_sizes,
            grid_dim,
            variable_dim,
        )
        is_sharded = channel_shard_sizes is not None
        group = group if is_sharded else None

        context = torch.amp.autocast(device_type=pred.device.type, enabled=False) if self.no_autocast else nullcontext()
        with context:
            # -> [..., modes, vars]
            pred_spec = self._to_spectral_flat(pred)
            tgt_spec = self._to_spectral_flat(target)

            if self.coefficient_magnitude:
                # The modulus compares coefficient amplitudes and discards phase.
                pred_spec = torch.abs(pred_spec)
                tgt_spec = torch.abs(tgt_spec)

            pred_spec = einops.rearrange(pred_spec, "b t e m v -> b t v m e")  # ensemble dim last for preds
            tgt_spec = einops.rearrange(tgt_spec, "b t 1 m v -> b t v m 1")
            crps = self._kernel_crps(pred_spec, tgt_spec, alpha=self.alpha)
            crps = self.transform.weight_modes(crps, mode_dim=-1)

        crps = einops.rearrange(crps, "b t v m -> b t 1 m v")  # consistent with tensordim
        crps, spectral_shard_slice, global_spectral_size = self._reshard_spectral_loss(
            crps,
            group,
            channel_shard_sizes,
            grid_dim,
            variable_dim,
        )

        _assert_spectral_scalers_compatible(self.scaler, global_spectral_size)
        scaled = self.scale(
            crps,
            scaler_indices,
            layout=layout,
            without_scalers=without_scalers,
            grid_shard_slice=spectral_shard_slice,
        )
        return self.reduce(scaled, layout=layout, squash=squash, group=group, squash_mode=squash_mode)

    @property
    def name(self) -> str:
        return "CRPS-Spectral"
