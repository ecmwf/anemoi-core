import math
from abc import ABC, abstractmethod

class LRScaling(ABC):
    """Maps a per-replica base LR to the effective LR given the replica count."""
    @abstractmethod
    def __call__(self, lr: float, num_replicas: int) -> float: ...

class LinearLRScaling(LRScaling):
    """Current behaviour: lr * num_replicas (linear scaling rule)."""
    def __call__(self, lr: float, num_replicas: int) -> float:
        return lr * num_replicas

class SqrtLRScaling(LRScaling):
    """lr * sqrt(num_replicas) — better suited to Adam-family optimizers."""
    def __call__(self, lr: float, num_replicas: int) -> float:
        return lr * math.sqrt(num_replicas)

class ConstantLRScaling(LRScaling):
    """No rescaling: the configured lr is used as-is."""
    def __call__(self, lr: float, num_replicas: int) -> float:
        return lr