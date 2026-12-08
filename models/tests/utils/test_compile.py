# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import importlib.util
import io
import logging
import os

import pytest
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf

from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.attention import MultiHeadSelfAttention
from anemoi.models.layers.graph_provider import NoOpGraphProvider
from anemoi.models.layers.normalization import ConditionalLayerNorm
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.utils.compile import CompiledCallPrepass
from anemoi.models.utils.compile import _get_compile_entry
from anemoi.models.utils.compile import _meets_library_versions_for_compile
from anemoi.models.utils.compile import mark_for_compilation

HAS_ANEMOI_TRAINING = False
if importlib.util.find_spec("anemoi.training") is not None:
    HAS_ANEMOI_TRAINING = True

LOGGER = logging.getLogger(__name__)


def graphtransformer_compile_config() -> None:
    return OmegaConf.create(
        {
            "compile": [
                {
                    "module": "anemoi.models.layers.conv.GraphTransformerConv",
                },
            ],
        }
    )


def layer_kernel_compile_config() -> None:
    return OmegaConf.create(
        {
            "compile": [
                {
                    "module": "torch.nn.Linear",
                },
            ],
        }
    )


def graphtransformer_ens_compile_config() -> None:
    modules_to_compile = [
        {
            "module": "anemoi.models.layers.conv.GraphTransformerConv",
        },
        {
            "module": "anemoi.models.layers.normalization.ConditionalLayerNorm",
            "options": {
                "dynamic": False,
            },
        },
    ]
    if HAS_ANEMOI_TRAINING:
        modules_to_compile.append(
            {
                "module": "anemoi.training.losses.CRPS",
                "options": {
                    "dynamic": False,
                    "fullgraph": True,
                    "mode": "max-autotune",
                },
            }
        )
    return OmegaConf.create({"compile": modules_to_compile})


def test_compile_config_no_match() -> None:
    """Tests that _get_compile_entry() returns None when no match is found."""
    cfg = graphtransformer_compile_config()

    num_channels = 64
    cond_shape = 16
    model = ConditionalLayerNorm(num_channels, condition_shape=cond_shape)
    result = _get_compile_entry(model, cfg.compile)

    assert result is None


def test_compile_config_match() -> None:
    """Tests that _get_compile_entry() returns a dict when a match is found."""
    cfg = graphtransformer_ens_compile_config()

    num_channels = 64
    cond_shape = 16
    model = ConditionalLayerNorm(num_channels, condition_shape=cond_shape)
    result = _get_compile_entry(model, cfg.compile)

    assert type(result) is DictConfig


def test_compile_uses_training_specific_hook(mocker) -> None:
    """Selected modules can control which part of their calculation is compiled."""
    mocker.patch(
        "anemoi.models.utils.compile._meets_library_versions_for_compile",
        return_value=True,
    )
    cfg = OmegaConf.create(
        {
            "compile": [
                {
                    "module": "torch.nn.Linear",
                    "options": {"dynamic": False},
                },
            ],
        },
    )
    layer = torch.nn.Linear(2, 2)
    unselected_layer = torch.nn.ReLU()
    model = torch.nn.Sequential(layer, unselected_layer)
    compile_for_training = mocker.Mock()
    unselected_compile_for_training = mocker.Mock()
    layer.compile_for_training = compile_for_training
    unselected_layer.compile_for_training = unselected_compile_for_training
    compile_forward = mocker.patch.object(layer, "compile")

    mark_for_compilation(model, cfg.compile)

    compile_for_training.assert_called_once_with(dynamic=False)
    unselected_compile_for_training.assert_not_called()
    compile_forward.assert_not_called()


def test_compile_uses_standard_module_compile_without_hook(mocker) -> None:
    """Selected modules without a specialised hook compile their forward call."""
    mocker.patch(
        "anemoi.models.utils.compile._meets_library_versions_for_compile",
        return_value=True,
    )
    cfg = layer_kernel_compile_config()
    layer = torch.nn.Linear(2, 2)
    model = torch.nn.Sequential(layer)
    compile_forward = mocker.patch.object(layer, "compile")

    mark_for_compilation(model, cfg.compile)

    compile_forward.assert_called_once_with()


def test_compile() -> None:

    # Skip this test if library versions aren't met
    if not _meets_library_versions_for_compile():
        LOGGER.warning("triton not installed. skipping 'test_compile.py::test_compile'")
        return

    num_channels = 64
    cond_shape = 16
    ln = ConditionalLayerNorm(num_channels, condition_shape=cond_shape)
    x_in = torch.randn(num_channels)
    cond = torch.randn(cond_shape)
    result = ln.forward(x_in, cond)

    cfg = graphtransformer_ens_compile_config()
    ln_compiled = mark_for_compilation(ln, cfg.compile)

    result_compiled = ln_compiled.forward(x_in, cond)

    # check the result of the compiled function matches the uncompiled result
    assert torch.allclose(result, result_compiled)


def test_compile_layer_kernel() -> None:

    # Skip this test if library versions aren't met
    if not _meets_library_versions_for_compile():
        LOGGER.warning("triton not installed. skipping 'test_compile.py::test_compile_layer_kernel'")
        return

    cfg = layer_kernel_compile_config()
    layer_kernels = load_layer_kernels(kernel_config={})

    num_heads = 1
    embed_dim = 64
    dropout_p = 0.0
    batch_size = 1
    mhsa = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )
    mhsa_compiled = mark_for_compilation(mhsa, cfg.compile)

    x = torch.randn(batch_size * 2, embed_dim, requires_grad=True)
    shard_info = GraphShardInfo(nodes=[2])

    result = mhsa.forward(x, shard_info, batch_size)
    result_compiled = mhsa_compiled.forward(x, shard_info, batch_size)

    # check the result of the compiled function matches the uncompiled result
    assert torch.allclose(result, result_compiled)


def test_compile_save_checkpoint() -> None:
    """Tests that a compiled module can be pickled and saved as a checkpoint"""
    # Skip this test if library versions aren't met
    if not _meets_library_versions_for_compile():
        LOGGER.warning("triton not installed. skipping 'test_compile.py::test_compile_save_checkpoint'")
        return

    num_channels = 64
    cond_shape = 16
    ln = ConditionalLayerNorm(num_channels, condition_shape=cond_shape)
    x_in = torch.randn(num_channels)
    cond = torch.randn(cond_shape)

    cfg = graphtransformer_ens_compile_config()
    ln_compiled = mark_for_compilation(ln, cfg.compile)

    # we dont care about the result, but we need to compute it to trigger compilation
    _ = ln_compiled.forward(x_in, cond)

    # try save checkpoint
    buffer = io.BytesIO()
    torch.save(ln_compiled, buffer)


def test_compile_load_checkpoint() -> None:
    """Tests that a compiled checkpoint can be loaded by a non-compiled model"""
    # Skip this test if library versions aren't met
    if not _meets_library_versions_for_compile():
        LOGGER.warning("triton not installed. skipping 'test_compile.py::test_compile_load_checkpoint'")
        return

    cfg = layer_kernel_compile_config()
    layer_kernels = load_layer_kernels(kernel_config={})

    num_heads = 1
    embed_dim = 64
    dropout_p = 0.0
    batch_size = 1
    mhsa = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )
    mhsa_compiled = mark_for_compilation(mhsa, cfg.compile)

    x = torch.randn(batch_size * 2, embed_dim, requires_grad=True)
    shard_info = GraphShardInfo(nodes=[2])

    result_compiled = mhsa_compiled.forward(x, shard_info, batch_size)

    torch.save(mhsa_compiled, "compiled.pt")

    checkpoint = torch.load("compiled.pt", weights_only=False)
    os.remove("compiled.pt")

    new_mhsa = MultiHeadSelfAttention(
        num_heads,
        embed_dim,
        layer_kernels,
        dropout_p=dropout_p,
        attention_implementation="scaled_dot_product_attention",
    )
    new_mhsa.load_state_dict(checkpoint.state_dict(), assign=False)

    result = new_mhsa.forward(x, shard_info, batch_size)
    assert torch.allclose(result, result_compiled)


class _PrepassModule(CompiledCallPrepass, torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.prepass_calls = []

    def compile_prepass(self, x: torch.Tensor, scale: float = 1.0) -> None:
        self.prepass_calls.append(scale)

    def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        return self.linear(x) * scale


def test_compiled_call_prepass_runs_before_compiled_forward() -> None:
    """Make sure that compile_for_training runs the pre-pass eagerly, and that pickling drops the compiled forward."""
    module = _PrepassModule()
    x = torch.randn(3, 4)
    expected = module(x, scale=2.0)
    assert module.prepass_calls == []  # no pre-pass without compilation

    module.compile_for_training(backend="eager")
    torch.testing.assert_close(module(x, scale=2.0), expected)
    assert module.prepass_calls == [2.0]

    restored = torch.load(io.BytesIO(_save_to_bytes(module)), weights_only=False)
    assert "forward" not in restored.__dict__
    restored.prepass_calls = []
    torch.testing.assert_close(restored(x, scale=2.0), expected)
    assert restored.prepass_calls == []


def _save_to_bytes(module: torch.nn.Module) -> bytes:
    buffer = io.BytesIO()
    torch.save(module, buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("static_edges", [True, False])
def test_compile_refuses_prepass_modules_with_dynamic_edges(mocker, static_edges: bool) -> None:
    """Make sure that modules which cache plans by graph size are not compiled when a graph can change."""
    mocker.patch("anemoi.models.utils.compile._meets_library_versions_for_compile", return_value=True)
    prepass_module = _PrepassModule()
    provider = NoOpGraphProvider()
    provider.has_static_edges = static_edges
    model = torch.nn.ModuleDict({"mapper": prepass_module, "provider": provider})
    mocker.patch(
        "anemoi.models.utils.compile._get_compile_entry",
        side_effect=lambda module, _: DictConfig({"module": "x"}) if module is prepass_module else None,
    )
    compile_for_training = mocker.patch.object(prepass_module, "compile_for_training")

    if static_edges:
        mark_for_compilation(model, OmegaConf.create([]))
        compile_for_training.assert_called_once_with()
    else:
        with pytest.raises(ValueError, match="do not give static edges: provider"):
            mark_for_compilation(model, OmegaConf.create([]))
        compile_for_training.assert_not_called()
