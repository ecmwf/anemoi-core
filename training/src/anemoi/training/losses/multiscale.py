# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from collections.abc import Iterator
from pathlib import Path

import einops
import torch
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.graphs.builders import _expand_smoother_config
from anemoi.graphs.builders import build_smoother_subgraph
from anemoi.graphs.projection_helpers import DEFAULT_DATASET_NAME
from anemoi.graphs.projection_helpers import DEFAULT_EDGE_WEIGHT_ATTRIBUTE
from anemoi.models.distributed.graph import all_to_all_transpose
from anemoi.models.distributed.shapes import ShardSizes
from anemoi.models.distributed.shapes import get_shard_sizes
from anemoi.models.layers.graph_provider import ProjectionGraphProvider
from anemoi.models.layers.sparse_projector import SparseProjector
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import BaseLossWrapper
from anemoi.training.losses.variable_mapper import LossVariableMapper
from anemoi.training.utils.enums import TensorDim

LOGGER = logging.getLogger(__name__)

# One scale of the multiscale loss: no smoothing (None), one smoothing matrix,
# or a chain of matrices applied in order (e.g. fine grid -> coarse grid -> fine grid).
SmoothingOperator = ProjectionGraphProvider | list[ProjectionGraphProvider] | None

_MASK_SCALER_DIMS = (TensorDim.BATCH_SIZE, TensorDim.GRID, TensorDim.VARIABLE)


class MultiscaleLossWrapper(BaseLossWrapper):

    name: str = "MultiscaleLossWrapper"
    needs_graph_data: bool = True
    needs_data_node_name: bool = True

    def __init__(
        self,
        per_scale_loss: BaseLoss,
        weights: list[float],
        multiscale_config: object | None = None,
        graph_data: HeteroData | None = None,
        data_node_name: str = DEFAULT_DATASET_NAME,
        autocast: bool = False,
        sparse_projector_num_chunks: int = 1,
        ignore_nans: bool = False,
        masked_smoothing: bool = False,
        mask_scaler_name: str = "nan_mask_weights",
        mask_min_weight: float = 1.0e-6,
        # Deprecated: pass loss_matrices_path / loss_matrices inside multiscale_config instead.
        loss_matrices_path: Path | str | None = None,
        loss_matrices: list[Path | str] | None = None,
    ) -> None:
        """Wrapper for multi-scale loss computation.

        Parameters
        ----------
        per_scale_loss : BaseLoss
            Loss to be used at each scale
        weights : list[float]
            Per-scale loss weights
        multiscale_config : object | None
            Configuration for the smoothing matrices.  Accepts two forms:

            - **File mode** provide ``loss_matrices`` (list of filenames) and
              optionally ``loss_matrices_path`` (directory prefix)::

                multiscale_config:
                  loss_matrices_path: /path/to/dir
                  loss_matrices:
                    - filter_8x.npz   # coarsest
                    - filter_4x.npz
                    - null            # full resolution

              An entry may also be a list of filenames. The matrices are then
              applied in order, as a chain. This gives coarse scales cheaply,
              for example by going to a coarse grid and back::

                  loss_matrices:
                    - [filter_n320_8x.npz, N320-O32.npz, filter_o32_2x.npz, O32-N320.npz]
                    - filter_n320_8x.npz
                    - null

            - **On-the-fly mode** provide a compact geometric-progression spec
              or an explicit ``smoothers`` mapping (passed to
              ``_expand_smoother_config``)::

                multiscale_config:
                  num_scales: 3
                  base_num_nearest_neighbours: 4
                  base_sigma: 0.1
                  scale_factor: 2

        graph_data : HeteroData | None
            Main graph; required for on-the-fly mode to copy data-node positions.
        data_node_name : str
            Node type in *graph_data* that holds the data-grid coordinates.
        autocast : bool
            Whether to use automatic mixed precision for the projections.
        sparse_projector_num_chunks : int
            Default number of chunks for multiscale smoothing.
            ``1`` means processing all fields in one go.
        ignore_nans : bool
            Passed to :class:`BaseLoss`; ignored by the wrapper itself.
        masked_smoothing : bool
            If True, smooth with normalised convolution, ``m * S(m * x) / S(m)``,
            where ``m`` is the mask scaler named by ``mask_scaler_name``. This
            is applied identically to the prediction and the target. Masked
            points (e.g. land, seafloor) then never enter the smoothed fields,
            so no gradient reaches them, and kernels near the mask edge are
            renormalised over unmasked neighbours. The mask scaler must be
            listed in the ``scalers`` of ``per_scale_loss``. Default False.
        mask_scaler_name : str
            Name of the (BATCH, GRID, VARIABLE) scaler used as the mask ``m``.
            Default ``nan_mask_weights``.
        mask_min_weight : float
            With masked smoothing, points where ``S(m)`` is at or below this
            value have no unmasked neighbours and are set to zero.
        loss_matrices_path : Path | str | None
            Deprecated.  Pass inside *multiscale_config* instead.
        loss_matrices : list[Path | str] | None
            Deprecated.  Pass inside *multiscale_config* instead.
        """
        super().__init__(loss=per_scale_loss, ignore_nans=ignore_nans)

        _has_matrices = bool(loss_matrices)  # [None] still signals file mode (identity scale)
        if _has_matrices or loss_matrices_path is not None:
            LOGGER.warning(
                "Passing 'loss_matrices' / 'loss_matrices_path' as top-level kwargs is deprecated. "
                "Move them inside 'multiscale_config' instead.",
            )
            cfg = dict(multiscale_config) if multiscale_config is not None else {}
            if _has_matrices:
                cfg.setdefault("loss_matrices", loss_matrices)
            if loss_matrices_path is not None:
                cfg.setdefault("loss_matrices_path", loss_matrices_path)
            multiscale_config = cfg

        self.smoothing_matrices = self._load_smoothing_matrices(
            multiscale_config,
            graph_data,
            data_node_name,
        )
        self.num_scales = len(self.smoothing_matrices)
        assert (
            len(weights) == self.num_scales
        ), f"Number of weights ({len(weights)}) must match number of scales ({self.num_scales})"
        self.weights = weights
        self.supports_sharding = True
        self.mloss = None
        self.projector = SparseProjector(autocast=autocast)
        self.sparse_projector_num_chunks = sparse_projector_num_chunks
        self.masked_smoothing = masked_smoothing
        self.mask_scaler_name = mask_scaler_name
        self.mask_min_weight = mask_min_weight
        # Unweighted loss of each scale (band) from the last forward call, detached.
        # Read by the validation-metric code to log one value per band.
        self.last_scale_losses: list[torch.Tensor] | None = None
        if masked_smoothing:
            LOGGER.info(
                "Multiscale loss: masked (normalised-convolution) smoothing using scaler '%s'.",
                mask_scaler_name,
            )

    @property
    def needs_shard_layout_info(self) -> bool:
        return True

    def iter_leaf_losses(self) -> Iterator["BaseLoss"]:
        """MultiscaleLossWrapper is a leaf: it performs substantive computation."""
        yield self

    def _load_smoothing_matrices(
        self,
        multiscale_config: object | None,
        graph_data: HeteroData | None,
        data_node_name: str,
    ) -> list[SmoothingOperator]:
        """Load smoothing matrices for multi-scale loss computation.

        Dispatches to file mode when *multiscale_config* contains a
        ``loss_matrices`` key, otherwise to on-the-fly graph mode.
        """
        if multiscale_config is None:
            LOGGER.info("No multiscale_config specified, using single scale without smoothing")
            return [None]

        from omegaconf import OmegaConf

        cfg = (
            OmegaConf.to_container(multiscale_config, resolve=True)
            if OmegaConf.is_config(multiscale_config)
            else dict(multiscale_config)
        )

        if "loss_matrices" in cfg:
            from anemoi.training.schemas.training import MultiscaleConfigOnTheFlySchema

            onthefly_keys = set(MultiscaleConfigOnTheFlySchema.model_fields)
            if cfg.keys() & onthefly_keys:
                msg = (
                    "multiscale_config mixes file-based ('loss_matrices') and on-the-fly "
                    f"keys ({cfg.keys() & onthefly_keys}). Use one mode only."
                )
                raise ValueError(msg)
            return self._load_file_smoothing_matrices(
                cfg.get("loss_matrices_path"),
                cfg["loss_matrices"],
            )

        assert graph_data is not None, "graph_data must be provided for on-the-fly multiscale_config."
        return self._build_graph_smoothing_matrices(cfg, graph_data, data_node_name)

    def _build_graph_smoothing_matrices(
        self,
        multiscale_config: object,
        graph_data: HeteroData,
        data_node_name: str,
    ) -> list[ProjectionGraphProvider | None]:
        """Build one projection provider per smoother scale from config."""
        smoothers = _expand_smoother_config(multiscale_config)
        assert smoothers, "multiscale_config must define smoothers (explicit or via num_scales)."

        smoothing_matrices: list[ProjectionGraphProvider | None] = []
        edge_name = (data_node_name, "to", data_node_name)

        # Reverse order: coarsest scale first (highest smoothing)
        for smoother_name, smoother_cfg in reversed(list(smoothers.items())):
            subgraph = build_smoother_subgraph(graph_data, data_node_name, smoother_cfg)
            src_node_weight_attribute = (
                smoother_cfg.get("src_node_weight_attribute") if isinstance(smoother_cfg, dict) else None
            )
            row_normalize = bool(smoother_cfg.get("row_normalize", False)) if isinstance(smoother_cfg, dict) else False
            provider = ProjectionGraphProvider(
                graph=subgraph,
                edges_name=edge_name,
                edge_weight_attribute=DEFAULT_EDGE_WEIGHT_ATTRIBUTE,
                src_node_weight_attribute=src_node_weight_attribute,
                row_normalize=row_normalize,
            )
            smoothing_matrices.append(provider)
            LOGGER.info(
                "Loss smoothing (graph, %s): %s",
                smoother_name,
                provider.get_edges().shape,
            )

        smoothing_matrices.append(None)  # full-resolution scale — no smoothing
        return smoothing_matrices

    def _load_file_smoothing_matrices(
        self,
        loss_matrices_path: Path | str | None,
        loss_matrices: list[Path | str | list[Path | str] | None] | None,
    ) -> list[SmoothingOperator]:
        """Create file-backed projection providers from serialized sparse matrices.

        Each entry is a filename, ``None`` (no smoothing), or a list of
        filenames applied in order as a chain.
        """
        if not loss_matrices:
            LOGGER.info("No smoothing files specified, using single scale without smoothing")
            return [None]

        smoothing_matrices: list[SmoothingOperator] = []
        for entry in loss_matrices:
            # Skip None, False, or the string "None"
            if entry is None or entry is False or entry == "None":
                smoothing_matrices.append(None)
                LOGGER.info("Loss smoothing: %s", None)
                continue

            if isinstance(entry, list | tuple):
                chain = [self._load_file_provider(loss_matrices_path, filename) for filename in entry]
                self._check_chain(chain, entry)
                smoothing_matrices.append(chain)
                LOGGER.info(
                    "Loss smoothing (chain of %d): %s",
                    len(chain),
                    " -> ".join(str(tuple(p.projection_matrix.shape)) for p in chain),
                )
                continue

            provider = self._load_file_provider(loss_matrices_path, entry)
            smoothing_matrices.append(provider)
            LOGGER.info("Loss smoothing: %s", provider.get_edges().shape)

        return smoothing_matrices

    @staticmethod
    def _load_file_provider(loss_matrices_path: Path | str | None, filename: Path | str) -> ProjectionGraphProvider:
        file_path = Path(filename) if loss_matrices_path is None else Path(loss_matrices_path, filename)
        return ProjectionGraphProvider(file_path=file_path, row_normalize=False)

    @staticmethod
    def _check_chain(chain: list[ProjectionGraphProvider], filenames: list) -> None:
        """A chain must map the grid back onto itself, with matching inner sizes."""
        if not chain:
            msg = "An empty list is not a valid loss_matrices entry; use null for no smoothing."
            raise ValueError(msg)
        shapes = [tuple(p.projection_matrix.shape) for p in chain]
        for k in range(1, len(shapes)):
            if shapes[k][1] != shapes[k - 1][0]:
                msg = (
                    f"Loss matrix chain {filenames}: matrix {k} has {shapes[k][1]} input nodes but "
                    f"matrix {k - 1} outputs {shapes[k - 1][0]} nodes. Shapes (out, in): {shapes}."
                )
                raise ValueError(msg)
        if shapes[-1][0] != shapes[0][1]:
            msg = (
                f"Loss matrix chain {filenames} must map the grid back onto itself, "
                f"but goes from {shapes[0][1]} to {shapes[-1][0]} nodes. Shapes (out, in): {shapes}."
            )
            raise ValueError(msg)

    def _prepare_for_smoothing(
        self,
        y_pred_ens: torch.Tensor,
        y: torch.Tensor,
        group: ProcessGroup | None,
        grid_shard_sizes: ShardSizes,
    ) -> tuple[torch.Tensor, torch.Tensor, list, list]:
        """Prepare tensors for smoothing.

        Transitions from grid-sharded to channel-sharded layout via all-to-all
        so that smoothing (which needs the full grid) can run locally.

        Returns
        -------
            y_pred_ens_interp, y_interp, channel_shard_sizes_pred, channel_shard_sizes_y
        """
        batch_size, out_times, ensemble_size = (
            y_pred_ens.shape[0],
            y_pred_ens.shape[1],
            y_pred_ens.shape[2],
        )
        y_pred_ens_interp = einops.rearrange(y_pred_ens, "b t e g c -> (b e) t g c")

        # grid-sharded -> channel-sharded: split along channels (dim_split=-1), concat along grid (dim_concat=-2)
        channel_shard_sizes_pred = get_shard_sizes(y_pred_ens_interp, -1, group)
        y_pred_ens_interp = all_to_all_transpose(
            y_pred_ens_interp,
            -1,
            channel_shard_sizes_pred,
            -2,
            grid_shard_sizes,
            group,
        )
        y_pred_ens_interp = einops.rearrange(
            y_pred_ens_interp,
            "(b e) t g c -> b t e g c",
            b=batch_size,
            e=ensemble_size,
            t=out_times,
        )

        channel_shard_sizes_y = get_shard_sizes(y, -1, group)
        y_interp = all_to_all_transpose(
            y,
            -1,
            channel_shard_sizes_y,
            -2,
            grid_shard_sizes,
            group,
        )

        return (
            y_pred_ens_interp,
            y_interp,
            channel_shard_sizes_pred,
            channel_shard_sizes_y,
        )

    def _project(self, x: torch.Tensor, operator: SmoothingOperator) -> torch.Tensor:
        """Apply one smoothing operator (None, a matrix, or a chain of matrices)."""
        if operator is None:
            return x
        chain = operator if isinstance(operator, list) else [operator]
        for provider in chain:
            x = self.projector(
                x,
                provider.get_edges(device=x.device),
                num_chunks=self.sparse_projector_num_chunks,
            )
        return x

    def _masked_project(self, x_masked: torch.Tensor, mask: torch.Tensor, operator: SmoothingOperator) -> torch.Tensor:
        """Normalised convolution ``m * S(m * x) / S(m)``; ``x_masked`` is already ``m * x``."""
        if operator is None:
            return x_masked
        numerator = self._project(x_masked, operator)
        denominator = self._project(mask, operator)
        valid = denominator > self.mask_min_weight
        smoothed = numerator / denominator.clamp_min(self.mask_min_weight)
        return torch.where(valid, smoothed, torch.zeros_like(smoothed)) * mask

    def _smooth_for_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        i: int,
        x_mask: torch.Tensor | None = None,
        y_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply smoothing matrix to predictions and targets for loss computation.

        With masks given, ``x`` and ``y`` must already be multiplied by them,
        and the normalised convolution is used.
        """
        operator = self.smoothing_matrices[i]
        if x_mask is None:
            return self._project(x, operator), self._project(y, operator)
        return self._masked_project(x, x_mask, operator), self._masked_project(y, y_mask, operator)

    def _align_mask_variables(
        self,
        mask: torch.Tensor,
        n_vars: int,
        layout: object | None,
        role: str,
    ) -> torch.Tensor:
        """Return the mask with one column per variable of a tensor in the given layout.

        The mask scaler stores one column per variable of the loss (after the
        LossVariableMapper's selection). Predictions and targets carry other
        layouts (e.g. MODEL_OUTPUT and DATA_FULL), so the columns are placed at
        the matching positions. Variables outside the loss get a mask of 1;
        the mapper drops them before the loss is computed.
        """
        n_mask = mask.shape[-1]
        if n_mask == 1:
            return mask.expand(*mask.shape[:-1], n_vars)

        if isinstance(self.loss, LossVariableMapper) and layout is not None:
            mapper = self.loss
            layout = mapper._to_layout(layout, layout_name=f"{role}_layout")
            lookup = mapper.predicted_indices_by_layout if role == "pred" else mapper.target_indices_by_layout
            indices = lookup[layout]
            if len(indices) == n_mask:
                aligned = torch.ones(*mask.shape[:-1], n_vars, dtype=mask.dtype, device=mask.device)
                aligned[..., torch.as_tensor(indices, device=mask.device, dtype=torch.long)] = mask
                return aligned

        if n_mask == n_vars:
            return mask

        msg = (
            f"Cannot align mask scaler '{self.mask_scaler_name}' with {n_mask} variables to the {role} "
            f"tensor with {n_vars} variables (layout {layout})."
        )
        raise ValueError(msg)

    def _get_masks(
        self,
        y_pred_ens: torch.Tensor,
        y: torch.Tensor,
        grid_shard_slice: slice | None,
        pred_layout: object | None,
        target_layout: object | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (batch, grid, variable) masks for the prediction and target, in their layouts.

        The grid dimension matches the input tensors: the local shard if the
        model is grid-sharded, otherwise the full grid.
        """
        if self.mask_scaler_name not in self.scaler:
            msg = (
                f"masked_smoothing is on, but the loss has no '{self.mask_scaler_name}' scaler. "
                f"Add '{self.mask_scaler_name}' to the scalers of per_scale_loss."
            )
            raise ValueError(msg)
        dims = tuple(int(d) for d in self.scaler.tensors[self.mask_scaler_name][0])
        if dims != tuple(int(d) for d in _MASK_SCALER_DIMS):
            msg = f"Mask scaler '{self.mask_scaler_name}' must act on (BATCH, GRID, VARIABLE), got dims {dims}."
            raise ValueError(msg)

        mask = self.scaler.get_scaler_tensor(self.mask_scaler_name).to(device=y.device)
        n_grid = y.shape[-2]
        if mask.shape[1] not in (1, n_grid):
            if grid_shard_slice is not None and mask.shape[1] >= grid_shard_slice.stop:
                mask = mask[:, grid_shard_slice]
            else:
                msg = (
                    f"Mask scaler '{self.mask_scaler_name}' has {mask.shape[1]} grid points, "
                    f"but the tensors have {n_grid}."
                )
                raise ValueError(msg)

        batch_size = y.shape[0]
        pred_mask = self._align_mask_variables(mask, y_pred_ens.shape[-1], pred_layout, "pred")
        target_mask = self._align_mask_variables(mask, y.shape[-1], target_layout, "target")
        pred_mask = pred_mask.expand(batch_size, n_grid, y_pred_ens.shape[-1]).to(y_pred_ens.dtype).contiguous()
        target_mask = target_mask.expand(batch_size, n_grid, y.shape[-1]).to(y.dtype).contiguous()
        return pred_mask, target_mask

    def forward(
        self,
        y_pred_ens: torch.Tensor,
        y: torch.Tensor,
        squash: bool = True,
        *,
        scaler_indices: tuple[int, ...] | None = None,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        group: ProcessGroup | None = None,
        grid_shard_sizes: ShardSizes = None,
        grid_dim: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        channel_shard_sizes_pred = None
        channel_shard_sizes_y = None
        is_model_sharded = grid_shard_sizes is not None

        pred_mask = target_mask = None
        if self.masked_smoothing:
            pred_mask, target_mask = self._get_masks(
                y_pred_ens,
                y,
                grid_shard_slice,
                kwargs.get("pred_layout"),
                kwargs.get("target_layout"),
            )
        if is_model_sharded:
            # go to full sequence dimension for smoothing
            (
                y_pred_ens_for_smooth,
                y_for_smooth,
                channel_shard_sizes_pred,
                channel_shard_sizes_y,
            ) = self._prepare_for_smoothing(
                y_pred_ens,
                y,
                group,
                grid_shard_sizes,
            )
            if self.masked_smoothing:
                # Same grid-sharded -> channel-sharded transpose as the data. The masks
                # have the same number of channels, so the channel split matches.
                pred_mask = all_to_all_transpose(pred_mask, -1, channel_shard_sizes_pred, -2, grid_shard_sizes, group)
                target_mask = all_to_all_transpose(target_mask, -1, channel_shard_sizes_y, -2, grid_shard_sizes, group)
        else:
            y_pred_ens_for_smooth = y_pred_ens
            y_for_smooth = y

        if self.masked_smoothing:
            # (b, g, v) -> (b, 1, 1, g, v) to broadcast over time and ensemble.
            pred_mask = pred_mask[:, None, None]
            target_mask = target_mask[:, None, None]
            # m * x. Non-finite values (e.g. NaNs restored by post-processing in
            # validation) are zeroed first, so they cannot spread through S.
            y_pred_ens_for_smooth = torch.nan_to_num(y_pred_ens_for_smooth, nan=0.0, posinf=0.0, neginf=0.0) * pred_mask
            y_for_smooth = torch.nan_to_num(y_for_smooth, nan=0.0, posinf=0.0, neginf=0.0) * target_mask

        weighted_losses = []
        scale_losses = []
        prev_y_pred_ens = None
        prev_y = None
        for i, (weight, provider) in enumerate(zip(self.weights, self.smoothing_matrices, strict=True)):
            if LOGGER.isEnabledFor(logging.DEBUG):
                chain = provider if isinstance(provider, list) else [provider]
                LOGGER.debug(
                    "Loss: %s %s",
                    i,
                    [p.projection_matrix.shape if p is not None else None for p in chain],
                )

            # smooth the predictions and the truth for loss computation
            y_pred_ens_tmp, y_tmp = self._smooth_for_loss(
                y_pred_ens_for_smooth,
                y_for_smooth,
                i,
                pred_mask,
                target_mask,
            )

            if is_model_sharded:
                # channel-sharded -> grid-sharded: reverse the all-to-all
                y_pred_ens_tmp = all_to_all_transpose(
                    y_pred_ens_tmp,
                    -2,
                    grid_shard_sizes,
                    -1,
                    channel_shard_sizes_pred,
                    group,
                )
                y_tmp = all_to_all_transpose(
                    y_tmp,
                    -2,
                    grid_shard_sizes,
                    -1,
                    channel_shard_sizes_y,
                    group,
                )

            current_y_pred_ens = y_pred_ens_tmp
            current_y = y_tmp

            if prev_y_pred_ens is not None:  # assumption, resol 0 < 1 < 2 < ... < n
                y_pred_ens_tmp = y_pred_ens_tmp - prev_y_pred_ens
                y_tmp = y_tmp - prev_y

            prev_y_pred_ens = current_y_pred_ens
            prev_y = current_y

            # sharding kwargs - only pass if the loss needs them
            sharding_kwargs = (
                {"grid_shard_sizes": grid_shard_sizes, "grid_dim": grid_dim}
                if self.loss.needs_shard_layout_info
                else {}
            )
            # compute the loss
            scale_loss = self.loss(
                y_pred_ens_tmp,
                y_tmp,
                squash=squash,
                scaler_indices=scaler_indices,
                without_scalers=without_scalers,
                grid_shard_slice=grid_shard_slice,
                group=group,
                **sharding_kwargs,
                **kwargs,
            )
            scale_losses.append(scale_loss.detach())
            weighted_losses.append(weight * scale_loss)

        self.last_scale_losses = scale_losses

        # The scale dimension is internal to this wrapper. Return the same
        # scalar or per-variable shape as the wrapped loss.
        return torch.stack(weighted_losses).sum(dim=0)
