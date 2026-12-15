# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
import math
from abc import ABC, abstractmethod

from hydra.utils import instantiate
from omegaconf import DictConfig
from typing import ClassVar

LOGGER = logging.getLogger(__name__)


class LRScaling(ABC):
    """Maps a per-replica base LR to the effective LR given the replica count."""

    @abstractmethod
    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float: ...


class LinearLRScaling(LRScaling):
    """Current behaviour: lr * num_replicas (linear scaling rule)."""

    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:  # noqa: ARG002
        return lr * num_replicas


class SqrtLRScaling(LRScaling):
    """lr * sqrt(num_replicas) — better suited to Adam-family optimizers."""

    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:  # noqa: ARG002
        return lr * math.sqrt(num_replicas)


class ConstantLRScaling(LRScaling):
    """No rescaling: the configured lr is used as-is."""

    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:  # noqa: ARG002
        return lr


class AutoLRScaling(LRScaling):
    """Pick a scaling rule based on the optimizer class name."""

    _SQRT_OPTIMIZERS: ClassVar[frozenset[str]] = frozenset({"Adam", "AdamW", "AdEMAMix"})  # Adam-family
    _LINEAR_OPTIMIZERS: ClassVar[frozenset[str]] = frozenset({"SGD"})  # momentum SGD

    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:
        name = optimizer_name.rsplit(".", 1)[-1]
        if name in self._SQRT_OPTIMIZERS:
            rule, factor = "sqrt", math.sqrt(num_replicas)
        elif name in self._LINEAR_OPTIMIZERS:
            rule, factor = "linear", float(num_replicas)
        else:
            rule, factor = "linear (fallback)", float(num_replicas)
            LOGGER.warning(
                "AutoLRScaling: no known scaling rule for optimizer %r; falling back to linear scaling.",
                optimizer_name,
            )
        LOGGER.info(
            "AutoLRScaling selected %r scaling for optimizer %r (lr=%e, num_replicas=%d -> effective_lr=%e)",
            rule,
            optimizer_name,
            lr,
            num_replicas,
            lr * factor,
        )
        return lr * factor


def _optimizer_target_name(config: DictConfig) -> str:
    opt = config.training.optimization.optimizer
    if opt._target_.endswith("ZeroRedundancyOptimizer") and "optimizer_class" in opt:
        return opt.optimizer_class._target_
    return opt._target_


def compute_effective_lr(config: DictConfig, num_gpus_per_group: int) -> float:
    """Compute the effective LR from the base LR and the model replica count."""
    hw = config.system.hardware
    num_replicas = hw.num_nodes * hw.num_gpus_per_node // num_gpus_per_group
    scaling = instantiate(config.training.optimization.lr_scaling)
    optimizer_name = _optimizer_target_name(config)
    effective_lr = scaling(config.training.optimization.lr, num_replicas, optimizer_name)
    LOGGER.info(
        "LR scaling: base_lr=%e, num_replicas=%d, scaler=%s -> effective_lr=%e",
        config.training.optimization.lr,
        num_replicas,
        type(scaling).__name__,
        effective_lr,
    )
    return effective_lr
