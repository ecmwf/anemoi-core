# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The gradient hooks of the strategy must pass the signature check of DistributedDataParallel.register_comm_hook."""

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel

from anemoi.training.diagnostics.callbacks import ddp_probe
from anemoi.training.distributed.strategy import noop_comm_hook
from anemoi.training.precision.bf16_precision import BF16FP32OptPrecision


def _throw(err_type: type, msg: str) -> None:
    raise err_type(msg)


def _check(hook: object) -> None:
    """Run the check that register_comm_hook applies, without building a process group."""
    DistributedDataParallel._check_comm_hook(SimpleNamespace(_log_and_throw=_throw), hook)


def test_check_rejects_a_wrong_annotation() -> None:
    def hook(state: object, bucket: object) -> None:
        del state, bucket

    with pytest.raises(ValueError, match="bucket annotation"):
        _check(hook)


def test_noop_hook_is_accepted_and_returns_the_local_gradients() -> None:
    _check(noop_comm_hook)
    grads = torch.arange(4.0)
    fut = noop_comm_hook(None, SimpleNamespace(buffer=lambda: grads))
    assert fut.wait() is grads


@pytest.mark.parametrize("inner", ["allreduce", "fp32", "noop"])
def test_probed_hooks_are_accepted(monkeypatch: pytest.MonkeyPatch, inner: str) -> None:
    hooks = {
        "allreduce": allreduce_hook,
        "fp32": BF16FP32OptPrecision.get_ddp_communication_hook(None),
        "noop": noop_comm_hook,
    }
    monkeypatch.setattr(ddp_probe, "_DIR", "probe")
    probed = ddp_probe.wrap(hooks[inner])
    assert probed is not hooks[inner]
    assert probed.__name__.startswith("probed_")
    _check(probed)


def test_probe_leaves_the_hook_alone_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ddp_probe, "_DIR", "")
    assert ddp_probe.wrap(allreduce_hook) is allreduce_hook
