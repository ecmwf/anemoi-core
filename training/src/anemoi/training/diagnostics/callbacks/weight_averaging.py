# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import itertools
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from hydra.utils import instantiate
from omegaconf import DictConfig
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.callbacks import EMAWeightAveraging as _PLEMAWeightAveraging
from pytorch_lightning.callbacks import WeightAveraging as _PLWeightAveraging

if TYPE_CHECKING:
    import pytorch_lightning as pl

LOGGER = logging.getLogger(__name__)


def _average_is_ready(callback: _PLWeightAveraging) -> bool:
    """Whether the average has had an update and Lightning has not yet moved it into the model when training ended."""
    if callback._average_model is None or getattr(callback, "_weights_finalized", False):
        return False
    return int(callback._average_model.n_averaged) > 0


class _LightningAveragingFixes:
    """Two corrections to the weight averaging callback of Lightning 2.6.

    Each one can be deleted once the oldest supported Lightning version handles its case itself.

    - Until the first averaging update, the averaged model is kept equal to the training model.
      Lightning reads the averaged model in validation and in checkpoints whether or not it has had
      an update. Delete this once Lightning leaves a never-updated average out of both.
    - When training ends, the model keeps its training weights. Lightning copies the average into
      the model at that point, and a checkpoint written afterwards loses the training weights.
      Delete this once Lightning keeps the training weights for such a checkpoint.
    """

    def on_train_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if self._average_model is None or int(self._average_model.n_averaged) > 0:
            return
        # No averaging update yet: copy the training model over, parameters first, then buffers.
        averaged = self._average_model.module
        averaged_tensors = itertools.chain(averaged.parameters(), averaged.buffers())
        training_tensors = itertools.chain(pl_module.parameters(), pl_module.buffers())
        for averaged_tensor, training_tensor in zip(averaged_tensors, training_tensors, strict=True):
            averaged_tensor.data.copy_(training_tensor.data)

    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        """Leave the training weights in the model; the average stays in the averaged model."""


class EMAWeightAveraging(_LightningAveragingFixes, _PLEMAWeightAveraging):
    """Maintain an exponential moving average of the model weights.

    With the default ``use_buffers=False``, each update copies buffers from the live model.
    This works with integer buffers too.
    """

    def __init__(self, *, use_buffers: bool = False, **kwargs: Any) -> None:
        super().__init__(use_buffers=use_buffers, **kwargs)


class SWAWeightAveraging(_LightningAveragingFixes, _PLWeightAveraging):
    """Keep a running mean of the model weights, giving each update equal weight.

    Use the same update schedule as :class:`EMAWeightAveraging`. By default, each update
    copies buffers from the live model.
    """

    def __init__(
        self,
        *,
        use_buffers: bool = False,
        update_every_n_steps: int = 1,
        update_starting_at_step: int | None = None,
        update_starting_at_epoch: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(use_buffers=use_buffers, **kwargs)
        self.update_every_n_steps = update_every_n_steps
        self.update_starting_at_step = update_starting_at_step
        self.update_starting_at_epoch = update_starting_at_epoch

    # Lightning's EMA schedule depends only on the step and epoch settings above.
    should_update = _PLEMAWeightAveraging.should_update


@contextmanager
def averaged_weights(trainer: "pl.Trainer") -> Iterator[None]:
    """Temporarily swap the averaged weights into the model; does nothing while the average is not ready."""
    callback = next(
        (cb for cb in trainer.callbacks if isinstance(cb, _PLWeightAveraging) and _average_is_ready(cb)),
        None,
    )
    if callback is None:
        yield
        return

    callback._swap_models(trainer.lightning_module)
    try:
        yield
    finally:
        callback._swap_models(trainer.lightning_module)


def _get_weight_averaging_callback(weight_averaging_config: DictConfig | None) -> list[Callback]:
    """Get weight averaging callback from the config.

    Example config (recommended):
        weight_averaging:
            _target_: anemoi.training.diagnostics.callbacks.weight_averaging.EMAWeightAveraging
            decay: 0.999

    Stock ``pytorch_lightning.callbacks.*WeightAveraging`` classes can also be used.
    Set ``use_buffers=False`` when the model contains non-floating-point buffers.

    Parameters
    ----------
    weight_averaging_config : DictConfig | None
        Weight averaging configuration (``config.training.weight_averaging``),
        or ``None`` if not configured.

    Returns
    -------
    list[Callback]
        List containing the weight averaging callback, or empty list if not configured.
    """
    if weight_averaging_config is None:
        LOGGER.debug("No weight averaging configured. Skipping.")
        return []
    if not isinstance(weight_averaging_config, dict | DictConfig):
        LOGGER.warning(
            "training.weight_averaging has unexpected type %s; expected a dict with '_target_'. Skipping.",
            type(weight_averaging_config).__name__,
        )
        return []
    if "_target_" not in weight_averaging_config:
        LOGGER.warning("training.weight_averaging is set but has no '_target_' field. Skipping.")
        return []

    callback = instantiate(weight_averaging_config)
    LOGGER.info("Loaded weight averaging callback: %s", weight_averaging_config["_target_"])

    return [callback]
