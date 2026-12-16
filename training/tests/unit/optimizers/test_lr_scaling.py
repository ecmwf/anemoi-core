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

import pytest
from omegaconf import DictConfig, OmegaConf

from anemoi.training.optimizers.lr_scaling import (
    AutoLRScaling,
    ConstantLRScaling,
    LinearLRScaling,
    LRScaling,
    SqrtLRScaling,
    compute_effective_lr,
)


def _config(
    lr: float = 1e-3,
    num_nodes: int = 2,
    gpus_per_node: int = 4,
    gpus_per_model: int = 2,
    scaling_target: str = "anemoi.training.optimizers.lr_scaling.LinearLRScaling",
    optimizer_target: str = "torch.optim.AdamW",
) -> DictConfig:
    return OmegaConf.create(
        {
            "system": {
                "hardware": {
                    "num_nodes": num_nodes,
                    "num_gpus_per_node": gpus_per_node,
                    "num_gpus_per_model": gpus_per_model,
                },
            },
            "training": {
                "optimization": {
                    "lr": lr,
                    "lr_scaling": {"_target_": scaling_target},
                    "optimizer": {"_target_": optimizer_target},
                },
            },
        },
    )


# ---- Individual scaling rules ----


@pytest.mark.parametrize(
    ("scaler", "expected"),
    [
        (LinearLRScaling(), 1e-3 * 8),
        (SqrtLRScaling(), 1e-3 * math.sqrt(8)),
        (ConstantLRScaling(), 1e-3),
    ],
)
def test_scaling_rules(scaler: LRScaling, expected: float) -> None:
    assert scaler(1e-3, 8, "torch.optim.AdamW") == pytest.approx(expected)


def test_constant_scaling_ignores_replicas() -> None:
    assert ConstantLRScaling()(1e-3, 1, "torch.optim.SGD") == ConstantLRScaling()(1e-3, 128, "torch.optim.SGD")


# ---- AutoLRScaling ----


@pytest.mark.parametrize(
    ("optimizer", "expected_factor"),
    [
        ("torch.optim.AdamW", math.sqrt(4)),
        ("torch.optim.Adam", math.sqrt(4)),
        ("anemoi.training.optimizers.AdEMAMix.AdEMAMix", math.sqrt(4)),
        ("torch.optim.SGD", 4),
    ],
)
def test_auto_scaling_selects_rule(optimizer: str, expected_factor: float, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        result = AutoLRScaling()(1e-3, 4, optimizer)
    assert result == pytest.approx(1e-3 * expected_factor)
    assert "AutoLRScaling" in caplog.text  # info log records the choice


def test_auto_scaling_unknown_optimizer_warns_and_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        result = AutoLRScaling()(1e-3, 4, "some.custom.Lion")
    assert result == pytest.approx(1e-3 * 4)  # linear fallback
    assert "no known scaling rule" in caplog.text.lower()


# ---- compute_effective_lr helper ----


def test_compute_effective_lr_linear() -> None:
    # 2 nodes * 4 gpus / 2 per model = 4 replicas
    assert compute_effective_lr(_config(), num_gpus_per_group=2) == pytest.approx(4e-3)


def test_compute_effective_lr_sqrt() -> None:
    cfg = _config(scaling_target="anemoi.training.optimizers.lr_scaling.SqrtLRScaling")
    assert compute_effective_lr(cfg, num_gpus_per_group=2) == pytest.approx(1e-3 * 2)


def test_compute_effective_lr_none() -> None:
    cfg = _config(scaling_target="anemoi.training.optimizers.lr_scaling.ConstantLRScaling")
    assert compute_effective_lr(cfg, num_gpus_per_group=2) == pytest.approx(1e-3)


def test_compute_effective_lr_ensemble_group() -> None:
    # ensemble divides by a larger group -> fewer replicas
    cfg = _config()
    assert compute_effective_lr(cfg, num_gpus_per_group=4) == pytest.approx(2e-3)


def test_compute_effective_lr_auto_zero_unwraps_inner() -> None:
    cfg = _config(
        scaling_target="anemoi.training.optimizers.lr_scaling.AutoLRScaling",
        optimizer_target="torch.distributed.optim.ZeroRedundancyOptimizer",
    )
    cfg.training.optimization.optimizer.optimizer_class = {
        "_target_": "torch.optim.AdamW",
        "_partial_": True,
    }
    # inner AdamW -> sqrt(4) = 2
    assert compute_effective_lr(cfg, num_gpus_per_group=2) == pytest.approx(2e-3)
