# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import re
from types import SimpleNamespace

import pytest
import torch

from anemoi.training.diagnostics.callbacks.grad_norm import GradientNormLogger


class _Module(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(3))
        self.b = torch.nn.Parameter(torch.zeros(2, 2))
        self.unused = torch.nn.Parameter(torch.zeros(1))
        self.device = torch.device("cpu")


def test_gradient_norm_logger_prints_norms(capsys: pytest.CaptureFixture) -> None:
    module = _Module()
    module.a.grad = torch.tensor([3.0, 0.0, -4.0])
    module.b.grad = torch.full((2, 2), 0.5)
    callback = GradientNormLogger(max_steps=2)
    trainer = SimpleNamespace(global_rank=0, global_step=1)

    callback.on_before_backward(trainer, module, torch.tensor(0.25))
    callback.on_before_optimizer_step(trainer, module, None)

    line = capsys.readouterr().out.strip()
    values = dict(re.findall(r"(\w+)=([0-9.e+-]+)", line))
    assert line.startswith("[gradnorm] step=1 ")
    assert float(values["loss"]) == pytest.approx(0.25)
    assert float(values["grad_norm"]) == pytest.approx((25.0 + 1.0) ** 0.5)
    assert float(values["grad_abs_sum"]) == pytest.approx(9.0)


@pytest.mark.parametrize(("rank", "step"), [(1, 0), (0, 2)])
def test_gradient_norm_logger_is_silent_off_rank0_and_after_max_steps(
    capsys: pytest.CaptureFixture,
    rank: int,
    step: int,
) -> None:
    module = _Module()
    module.a.grad = torch.ones(3)
    callback = GradientNormLogger(max_steps=2)
    trainer = SimpleNamespace(global_rank=rank, global_step=step)

    callback.on_before_backward(trainer, module, torch.tensor(1.0))
    callback.on_before_optimizer_step(trainer, module, None)

    assert capsys.readouterr().out == ""
