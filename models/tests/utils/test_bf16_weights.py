# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from anemoi.models.layers.block import MLP
from anemoi.models.layers.residual import ScalarOrnsteinConnection
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.utils.bf16_weights import cast_to_bf16_weights


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.lin = nn.Linear(16, 16)
        self.head = nn.Linear(16, 4)
        self.register_buffer("table", torch.randn(16))
        self.scale = nn.Parameter(torch.ones(16))  # a parameter that is not called ``weight``

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.lin(self.norm(x) * self.scale) + self.table)


def _ornstein_residual() -> ScalarOrnsteinConnection:
    data_indices = MagicMock()
    data_indices.model.input.prognostic = [0, 1, 2]
    data_indices.model.input.name_to_index = {"a": 0, "b": 1, "c": 2}
    return ScalarOrnsteinConnection(data_indices=data_indices)


def test_float32_parameters_become_bf16_and_buffers_do_not() -> None:
    net = _Net()
    report = cast_to_bf16_weights(net)
    assert all(p.dtype == torch.bfloat16 for p in net.parameters())
    assert net.table.dtype == torch.float32
    assert set(report.cast) == {
        "scale",
        "norm.weight",
        "norm.bias",
        "lin.weight",
        "lin.bias",
        "head.weight",
        "head.bias",
    }
    assert report.kept == ()


def test_no_hooks_are_registered_and_forward_is_not_replaced() -> None:
    net = _Net()
    forward = net.forward
    cast_to_bf16_weights(net)
    assert net.forward == forward
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in net.modules())


def test_calling_it_twice_changes_nothing_more() -> None:
    net = _Net()
    cast_to_bf16_weights(net)
    second = cast_to_bf16_weights(net)
    assert second.cast == () and second.kept == ()


def test_keep_fp32_keeps_a_module_and_its_children() -> None:
    net = nn.Sequential(_Net(), _Net())
    report = cast_to_bf16_weights(net, keep_fp32=["1"])
    assert all(p.dtype == torch.bfloat16 for p in net[0].parameters())
    assert all(p.dtype == torch.float32 for p in net[1].parameters())
    assert "1.lin.weight" in report.kept and "0.lin.weight" in report.cast


def test_keep_fp32_rejects_an_unknown_module_name() -> None:
    with pytest.raises(ValueError, match="no module"):
        cast_to_bf16_weights(_Net(), keep_fp32=["lin2"])


def test_a_shared_parameter_is_converted_once() -> None:
    net = _Net()
    net.head.weight = nn.Parameter(torch.randn(4, 16))
    net.tied = nn.Linear(16, 4)
    net.tied.weight = net.head.weight
    report = cast_to_bf16_weights(net)
    assert net.tied.weight.dtype == torch.bfloat16
    assert sum(name.endswith("head.weight") or name.endswith("tied.weight") for name in report.cast) == 1


def test_residual_connections_keep_their_parameters_in_float32() -> None:
    network = nn.ModuleDict({"residual": _ornstein_residual(), "lin": nn.Linear(3, 3)})
    report = cast_to_bf16_weights(network)
    assert network["residual"].weight.dtype == torch.float32
    assert network["lin"].weight.dtype == torch.bfloat16
    assert report.kept == ("residual.weight",)
    state = torch.randn(2, 4, 1, 10, 3)  # batch, time, ensemble, nodes, features
    assert network["residual"](state).dtype == torch.float32


def test_a_float32_stream_runs_through_an_mlp_and_matches_float32() -> None:
    torch.manual_seed(0)
    mlp = MLP(16, 32, 16, layer_kernels=load_layer_kernels()).eval()
    x = torch.randn(7, 16)
    with torch.no_grad():
        reference = mlp(x)
        cast_to_bf16_weights(mlp)
        out = mlp(x)
    assert (out.float() - reference).norm() / reference.norm() < 5e-2


def test_integer_buffers_and_parameters_are_untouched() -> None:
    net = nn.Sequential(nn.Embedding(8, 4))
    net.register_buffer("ids", torch.arange(8))
    cast_to_bf16_weights(net)
    assert net.ids.dtype == torch.int64
    assert net[0](torch.arange(8)).dtype == torch.bfloat16


def test_a_module_can_declare_children_that_stay_in_float32() -> None:
    class Model(nn.Module):
        keep_fp32_submodules = ("embedder",)

        def __init__(self) -> None:
            super().__init__()
            self.embedder = nn.Linear(4, 4)
            self.body = nn.Linear(4, 4)

    model = nn.ModuleDict({"inner": Model()})
    report = cast_to_bf16_weights(model)
    assert model["inner"].embedder.weight.dtype == torch.float32
    assert model["inner"].body.weight.dtype == torch.bfloat16
    assert set(report.kept) == {"inner.embedder.weight", "inner.embedder.bias"}
