# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Score an ensemble against observations that carry their own error.

A proper score such as the CRPS, computed against observations y = x + e with an observation
(and representativeness) error e, is optimised by an ensemble that spreads like x + e, not like
the truth x. Point and representativeness errors of conventional observations are close to
white in space, so a CRPS-trained ensemble learns to add grid-scale noise. Ferro (2017, QJRMS,
"Measuring forecast performance in the presence of observation error") scores the forecast
convolved with the error distribution instead: here each member gets independent Gaussian noise
of the observation-error standard deviation before the inner loss, so the members themselves no
longer need to carry the observation error.
"""

from __future__ import annotations

import fnmatch
import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import torch

from anemoi.training.losses.base import BaseLoss
from anemoi.training.losses.base import BaseLossWrapper
from anemoi.training.losses.base import LossFactoryContextKey

if TYPE_CHECKING:
    from anemoi.models.data_indices.collection import IndexCollection

LOGGER = logging.getLogger(__name__)


def resolve_obs_error_std(names: list[str], obs_error_std: dict[str, float]) -> dict[str, float]:
    """Observation-error standard deviation per variable name: an exact key wins, else the first matching pattern.

    Parameters
    ----------
    names : list[str]
        Variable names.
    obs_error_std : dict[str, float]
        Standard deviations in physical units, keyed by variable name or ``fnmatch`` pattern (e.g. ``t_*``).

    Returns
    -------
    dict[str, float]
        The variables that get a standard deviation (> 0).
    """
    out = {}
    for name in names:
        if name in obs_error_std:
            std = obs_error_std[name]
        else:
            std = next((value for key, value in obs_error_std.items() if fnmatch.fnmatchcase(name, key)), 0.0)
        if std and std > 0:
            out[name] = float(std)
    return out


class ObsErrorPerturbedLoss(BaseLossWrapper):
    """Add observation-error noise to every ensemble member before the inner loss (training only).

    Each prediction element of a configured variable gets independent Gaussian noise of standard
    deviation ``scale * obs_error_std[var]`` (physical units, converted with the dataset normaliser's
    stdev), independently per member, grid point and time. Wrap the whole loss (outside
    ``ObsSourceWeightedLoss`` and the multiscale wrappers), so the noise is smoothed in the coarse
    bands like the observation error in the smoothed targets. In evaluation mode (validation) the
    inner loss sees the unperturbed prediction, unless ``training_only`` is False.

    Example
    -------
    .. code-block:: yaml

        _target_: anemoi.training.losses.ObsErrorPerturbedLoss
        obs_error_std: {t_*: 1.0, u_*: 2.0, v_*: 2.0, 2t: 1.5}   # physical units; exact name > pattern
        scale: 1.0
        loss_fn:
          _target_: anemoi.training.losses.ObsSourceWeightedLoss
          ...
    """

    name: str = "obs_error_perturbed"
    factory_context_keys: ClassVar = frozenset({LossFactoryContextKey.DATA_INDICES, LossFactoryContextKey.NORMALIZER})

    def __init__(
        self,
        loss_fn: BaseLoss,
        *,
        data_indices: IndexCollection,
        obs_error_std: dict[str, float],
        scale: float = 1.0,
        training_only: bool = True,
        normalizer: object | None = None,
    ) -> None:
        super().__init__(loss_fn)
        if normalizer is None or not hasattr(normalizer, "_norm_mul"):
            msg = "ObsErrorPerturbedLoss needs the dataset normaliser to convert obs_error_std to normalised units."
            raise ValueError(msg)
        out_index = data_indices.model.output.name_to_index
        resolved = resolve_obs_error_std(list(out_index), dict(obs_error_std))
        if not resolved:
            msg = f"ObsErrorPerturbedLoss: obs_error_std {dict(obs_error_std)} matches no model output."
            raise ValueError(msg)
        std = torch.zeros(len(out_index))
        for name, value in resolved.items():
            norm_mul = float(normalizer._norm_mul[int(data_indices.name_to_index[name])])
            std[out_index[name]] = scale * value * abs(norm_mul)
        self.register_buffer("_std", std, persistent=False)
        self.training_only = training_only
        self.resolved = {name: scale * value for name, value in resolved.items()}
        LOGGER.info(
            "ObsErrorPerturbedLoss: obs-error noise on %d outputs (physical std, x scale %.3g): %s",
            len(resolved),
            scale,
            ", ".join(f"{k} {v:.3g}" for k, v in self.resolved.items()),
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor, squash: bool = True, **kwargs: Any) -> torch.Tensor:
        """Perturb ``pred`` ``(bs, time, ens, grid, n_model_outputs)`` and call the inner loss.

        Parameters
        ----------
        pred : torch.Tensor
            Ensemble prediction in the model-output layout.
        target : torch.Tensor
            Target; passed through unchanged.
        squash : bool
            Passed to the inner loss.
        kwargs : Any
            Passed to the inner loss.

        Returns
        -------
        torch.Tensor
            The inner loss.
        """
        if self.training or not self.training_only:
            if pred.shape[-1] != self._std.numel():
                msg = f"ObsErrorPerturbedLoss: prediction has {pred.shape[-1]} variables, expected {self._std.numel()}."
                raise ValueError(msg)
            std = self._std.to(device=pred.device, dtype=pred.dtype)
            with torch.no_grad():
                noise = torch.randn_like(pred) * std
            pred = pred + noise
        return self.loss(pred, target, squash=squash, **kwargs)
