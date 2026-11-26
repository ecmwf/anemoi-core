# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Identity observation loss: a target variable that lands directly on a model variable."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Literal

import torch

from anemoi.models.distributed.graph import reduce_tensor
from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import LossFactoryContextKey
from anemoi.training.losses.base import Squash_mode
from anemoi.training.losses.base import _tabular_shard_group
from anemoi.training.utils.index_space import IndexSpace

if TYPE_CHECKING:
    from torch.distributed.distributed_c10d import ProcessGroup

    from anemoi.models.data import Source
    from anemoi.models.data import TensorLayout
    from anemoi.models.data_indices.collection import IndexCollection

LOGGER = logging.getLogger(__name__)

Reduction = Literal["sonde", "per_obs"]


def _to_index_space(layout: IndexSpace | str | None) -> IndexSpace | None:
    if layout is None:
        return None
    return layout if isinstance(layout, IndexSpace) else IndexSpace(str(layout))


class TargetIdentityLoss(BaseLoss):
    """Masked squared (or Huber) error between ``target`` variables and the model variables they observe.

    For each configured pair the physical target column (declared under ``data.<dataset>.target``,
    normaliser ``none``) is normalised with the **model variable's** normalisation, so the residual is
    expressed in the same normalised units as the main MSE term on that variable and the pair ``weight``
    is directly comparable to ``general_variable`` weights. Optionally ``sigma`` (physical units) turns
    the residual into observation-error units instead. The model variable's normalisation comes from the
    dataset normaliser applied to the target's statistics, so it follows any statistics remap.

    Use cases: GNSS-RO dry retrievals of ``t``/``z`` at stratospheric pressure levels
    (``gpt_100 -> t_100``, sparse, NaN where absent) or reanalysis fields as dense targets
    (``era_z_500 -> z_500``) to stabilise rollouts.

    ``reduction: sonde`` reproduces the zero-fill semantics of the sonde MSE (masked points
    contribute zero but stay in the grid sum, so sparse sources are implicitly down-weighted by
    coverage, consistently with the existing observation terms); ``per_obs`` divides by the
    (node-weighted) valid count instead. On a tabular dataset each sample is scored separately and
    ``per_obs`` is the natural choice.

    Example config (inside a ``CombinedLoss``):

    .. code-block:: yaml

        - _target_: anemoi.training.losses.TargetIdentityLoss
          scalers: [node_weights]
          reduction: sonde
          pairs:
            - {target: era_z_500, model: z_500, weight: 800}
            - {target: era_t_500, model: t_500, weight: 40}
    """

    name: str = "target_identity"
    factory_context_keys = frozenset({LossFactoryContextKey.DATA_INDICES, LossFactoryContextKey.NORMALIZER})

    def __init__(
        self,
        *,
        pairs: list[dict],
        data_indices: IndexCollection,
        normalizer: object | None = None,
        reduction: Reduction = "sonde",
        huber_delta: float | None = None,
        penalty_weight: float = 1.0,
        ignore_nans: bool = True,
    ) -> None:
        """Initialise the identity loss.

        Parameters
        ----------
        pairs : list[dict]
            One entry per observed variable: ``target`` (target variable name), ``model``
            (model-output variable name), optional ``weight`` (default 1) and ``sigma``
            (physical observation error; when given the residual is divided by it instead of
            being expressed in normalised units).
        data_indices : IndexCollection
            Dataset index collection (injected by the loss factory).
        normalizer : InputNormalizer, optional
            Dataset input normaliser (injected by the loss factory).
        reduction : {"sonde", "per_obs"}
            Grid reduction, see class docstring.
        huber_delta : float, optional
            Huber transition (in the residual's units); ``None`` for a pure quadratic.
        penalty_weight : float
            Multiplier on the final loss.
        ignore_nans : bool
            Kept for interface compatibility; NaN targets are always masked.
        """
        super().__init__(ignore_nans=ignore_nans)
        self.supports_sharding = reduction == "sonde"  # per_obs needs full-grid counts
        if normalizer is None or not (hasattr(normalizer, "get_norm_parameters") and hasattr(normalizer, "methods")):
            msg = (
                "TargetIdentityLoss needs the dataset normaliser; it is injected by get_loss_function via "
                "LossFactoryContextKey.NORMALIZER."
            )
            raise ValueError(msg)
        object.__setattr__(self, "_normalizer", normalizer)
        if reduction not in ("sonde", "per_obs"):
            msg = f"reduction must be 'sonde' or 'per_obs', got {reduction!r}"
            raise ValueError(msg)
        if not pairs:
            msg = "TargetIdentityLoss needs at least one pair"
            raise ValueError(msg)
        self.reduction: Reduction = reduction
        self.huber_delta = None if huber_delta is None else float(huber_delta)
        self.penalty_weight = float(penalty_weight)

        model_pos = data_indices.model.output.name_to_position
        out_pos = data_indices.data.output.name_to_position
        full_pos = data_indices.data_full_name_to_position
        self._output_width = len(model_pos)
        self.observation_variables = [str(p["target"]) for p in pairs]
        self.state_variables = [str(p["model"]) for p in pairs]
        missing = [n for n in self.state_variables if n not in model_pos]
        if missing:
            msg = f"TargetIdentityLoss: model variables missing from the model output: {missing}"
            raise ValueError(msg)
        missing = [n for n in self.observation_variables if n not in out_pos]
        if missing:
            msg = (
                f"TargetIdentityLoss: target variables {missing} are not in data.output; "
                "declare them under data.<dataset>.target."
            )
            raise ValueError(msg)
        normalised = {
            name: method
            for name in self.observation_variables
            if (method := normalizer.methods.get(name, normalizer.default)) != "none"
        }
        if normalised:
            msg = (
                "TargetIdentityLoss expects the target columns in physical units: "
                f"set normaliser method 'none' for {sorted(normalised)} (now {normalised})."
            )
            raise ValueError(msg)

        self.register_buffer(
            "model_pos",
            torch.tensor([model_pos[n] for n in self.state_variables], dtype=torch.long),
            persistent=False,
        )
        # Column positions of the observations and of the observed model variables, per target layout.
        self._target_positions = {
            IndexSpace.DATA_OUTPUT: out_pos,
            IndexSpace.DATA_FULL: full_pos,
        }
        self._layout_sizes = {
            IndexSpace.DATA_OUTPUT: len(data_indices.data.output.full),
            IndexSpace.DATA_FULL: len(data_indices.name_to_index),
        }
        self.register_buffer(
            "pair_weight",
            torch.tensor([float(p.get("weight", 1.0)) for p in pairs], dtype=torch.float32),
            persistent=False,
        )
        sigma = [p.get("sigma") for p in pairs]
        self.use_sigma = any(s is not None for s in sigma)
        if self.use_sigma and any(s is None or float(s) <= 0 for s in sigma):
            msg = "TargetIdentityLoss: when sigma is used it must be given (> 0) for every pair"
            raise ValueError(msg)
        self.register_buffer(
            "sigma",
            torch.tensor([float(s) if s is not None else 1.0 for s in sigma], dtype=torch.float32),
            persistent=False,
        )
        self.last_pair_losses: torch.Tensor | None = None
        self.last_pair_counts: torch.Tensor | None = None
        self.last_pair_bias: torch.Tensor | None = None
        LOGGER.info(
            "TargetIdentityLoss: %s, reduction=%s, sigma=%s",
            dict(zip(self.observation_variables, self.state_variables, strict=False)),
            reduction,
            self.use_sigma,
        )

    # ------------------------------------------------------------------ helpers
    def _resolve_layout(self, width: int, target_layout: IndexSpace | str | None) -> IndexSpace:
        layout = _to_index_space(target_layout)
        if layout is None:
            matches = [space for space, size in self._layout_sizes.items() if size == width]
            if not matches:
                msg = (
                    f"TargetIdentityLoss: cannot infer the target layout from width {width}; "
                    f"known {self._layout_sizes}."
                )
                raise ValueError(msg)
            # data.output is a sorted subset of the full data: equal widths mean identical spaces.
            return matches[0]
        if layout not in self._target_positions:
            msg = f"TargetIdentityLoss: target layout {layout.value!r} does not carry observation columns"
            raise ValueError(msg)
        return layout

    def _affine(self, target: Source) -> tuple[torch.Tensor, torch.Tensor]:
        """The model variables' normalisation (mul, add), from the target's statistics."""
        device = self.model_pos.device
        name_to_index = target.name_to_index
        mul, add = self._normalizer.get_norm_parameters(target.statistics, name_to_index, device=device)
        state = torch.tensor([name_to_index[n] for n in self.state_variables], dtype=torch.long, device=device)
        return mul[state].to(torch.float32), add[state].to(torch.float32)

    def residual(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        obs_pos: torch.Tensor,
        mul: torch.Tensor,
        add: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the per-pair residual ``(..., P)`` (normalised or sigma units) and the validity mask.

        ``pred`` and ``target`` have their variables on the last axis.
        """
        obs = target.index_select(-1, obs_pos).to(torch.float32)
        mask = torch.isfinite(obs)
        obs = torch.where(mask, obs, torch.zeros_like(obs))
        pred_n = pred.index_select(-1, self.model_pos).to(torch.float32)
        # Either the physical difference in sigma units, or the difference in the model variable's
        # normalised units (target normalised with the model variable's affine).
        r = ((pred_n - add) / mul - obs) / self.sigma if self.use_sigma else pred_n - (obs * mul + add)
        mask = mask & torch.isfinite(pred_n)
        return torch.where(mask, r, torch.zeros_like(r)), mask

    def _rho(self, r: torch.Tensor) -> torch.Tensor:
        if self.huber_delta is None:
            return r * r
        k = self.huber_delta
        ar = r.abs()
        return torch.where(ar <= k, r * r, 2.0 * k * ar - k * k)

    # ------------------------------------------------------------------ forward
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
        pred_layout: IndexSpace | str | None = None,
        target_layout: IndexSpace | str | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        """Compute the identity loss.

        Parameters
        ----------
        pred : Source
            Normalised prediction in MODEL_OUTPUT layout.
        target : Source
            Normalised target in DATA_OUTPUT or DATA_FULL layout (target columns physical).
        squash : bool
            If False, return a MODEL_OUTPUT-width vector with each pair deposited on its model variable.
        scaler_indices, squash_mode
            Accepted for interface compatibility; unused.
        without_scalers : list[str] | list[int] | None
            Scalers to leave out of the node weights.
        grid_shard_slice : slice, optional
            Slice of the grid if the gridded data comes sharded.
        group : ProcessGroup, optional
            Model group to sum the grid partial sums over when sharded.
        pred_layout, target_layout : IndexSpace | str | None
            Variable layouts of ``pred`` (must be MODEL_OUTPUT) and ``target``.

        Returns
        -------
        torch.Tensor
            Scalar loss, or per-model-output vector when ``squash`` is False.
        """
        del scaler_indices, squash_mode
        layout_pred = _to_index_space(pred_layout)
        if (layout_pred is not None and layout_pred != IndexSpace.MODEL_OUTPUT) or (
            pred.n_variables != self._output_width
        ):
            msg = f"TargetIdentityLoss expects pred in MODEL_OUTPUT layout (width {self._output_width})."
            raise ValueError(msg)
        layout = self._resolve_layout(target.n_variables, target_layout)
        positions = self._target_positions[layout]
        obs_pos = torch.tensor([positions[n] for n in self.observation_variables], dtype=torch.long)
        mul, add = self._affine(target)
        kwargs = {
            "obs_pos": obs_pos.to(self.model_pos.device),
            "mul": mul,
            "add": add,
            "squash": squash,
            "without_scalers": without_scalers,
        }
        if not target.is_tabular:
            shard_group = group if grid_shard_slice is not None else None
            return self._forward_impl(
                pred.values,
                target.values,
                pred.layout,
                grid_shard_slice=grid_shard_slice,
                shard_group=shard_group,
                **kwargs,
            )
        # Tabular: each sample on its own (the target is wider than the prediction, so the pairwise
        # helpers, which align equal shapes, do not apply), averaged over the samples with rows.
        shard_group = _tabular_shard_group(target, group)
        losses = [
            self._forward_impl(p, t, pred.layout, shard_group=shard_group, **kwargs)
            for p, t in zip(pred.values, target.values, strict=True)
            if t.shape[pred.layout.axis("grid", ndim=t.ndim)] > 0 or shard_group is not None
        ]
        if not losses:
            device = self.model_pos.device
            return torch.zeros((), device=device) if squash else torch.zeros(self._output_width, device=device)
        return torch.stack(losses).mean(dim=0)

    def _forward_impl(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        layout: TensorLayout,
        obs_pos: torch.Tensor,
        mul: torch.Tensor,
        add: torch.Tensor,
        squash: bool = True,
        without_scalers: list[str] | list[int] | None = None,
        grid_shard_slice: slice | None = None,
        shard_group: ProcessGroup | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        """Identity loss of one gridded tensor or tabular sample (see :meth:`forward`).

        With ``shard_group`` the grid (rows) is split across it, and the partial sums are summed over it.
        """
        var_axis = layout.axis("variables", ndim=pred.ndim)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            r, mask = self.residual(
                pred.movedim(var_axis, -1),
                target.movedim(var_axis, -1),
                obs_pos.to(pred.device),
                mul.to(pred.device),
                add.to(pred.device),
            )
            u = torch.where(mask, self._rho(r), torch.zeros_like(r))  # (..., G, P)
            # The node weights (grid scalers), shaped like one variable of the target.
            ones = torch.ones_like(target.narrow(var_axis, 0, 1), dtype=u.dtype)
            weights = self.scale(
                ones,
                layout=layout,
                without_scalers=without_scalers,
                grid_shard_slice=grid_shard_slice,
            ).movedim(var_axis, -1)
            weights = weights.expand(*u.shape[:-1], 1) if weights.shape[:-1] != u.shape[:-1] else weights
            reduce_dims = tuple(range(u.dim() - 1))
            w_mask = weights * mask.to(u.dtype)
            sums = torch.stack(
                [
                    (weights * u).sum(dim=reduce_dims),
                    w_mask.sum(dim=reduce_dims),
                    (w_mask * r).sum(dim=reduce_dims),
                    mask.sum(dim=reduce_dims).to(u.dtype),
                ],
            )
            if shard_group is not None:
                # partial sums over this rank's grid shard
                sums = reduce_tensor(sums, shard_group)
            weighted_sum, den, bias_sum, count = sums.unbind(0)
            if self.reduction == "sonde":
                # zero-fill semantics: node-weighted sum over the grid, mean over the leading dims
                n_lead = 1
                for size in u.shape[:-2]:
                    n_lead *= size
                pair_loss = weighted_sum / n_lead
            else:
                pair_loss = torch.where(
                    den > 0,
                    weighted_sum / den.clamp_min(torch.finfo(u.dtype).tiny),
                    torch.zeros_like(den),
                )
            weighted = self.penalty_weight * self.pair_weight.to(u.device) * pair_loss

            self.last_pair_losses = pair_loss.detach()
            self.last_pair_counts = count.detach()
            self.last_pair_bias = torch.where(
                den > 0,
                bias_sum / den.clamp_min(torch.finfo(u.dtype).tiny),
                torch.zeros_like(den),
            ).detach()
        if squash:
            return weighted.sum().to(pred.dtype)
        out = torch.zeros(self._output_width, dtype=pred.dtype, device=pred.device)
        return out.index_add(0, self.model_pos.to(pred.device), weighted.to(pred.dtype))
