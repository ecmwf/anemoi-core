import math
from abc import ABC, abstractmethod
from hydra.utils import instantiate
import logging
from omegaconf import DictConfig

LOGGER = logging.getLogger(__name__)

class LRScaling(ABC):
    """Maps a per-replica base LR to the effective LR given the replica count."""
    @abstractmethod
    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float: ...

class LinearLRScaling(LRScaling):
    """Current behaviour: lr * num_replicas (linear scaling rule)."""
    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:
        return lr * num_replicas

class SqrtLRScaling(LRScaling):
    """lr * sqrt(num_replicas) — better suited to Adam-family optimizers."""
    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:
        return lr * math.sqrt(num_replicas)

class ConstantLRScaling(LRScaling):
    """No rescaling: the configured lr is used as-is."""
    def __call__(self, lr: float, num_replicas: int, optimizer_name: str) -> float:
        return lr

def _optimizer_target_name(config) -> str:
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
        config.training.optimization.lr, num_replicas,
        type(scaling).__name__, effective_lr,
    )
    return effective_lr