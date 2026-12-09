# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy

import pytest
import torch
import torch.nn as nn
from hydra.errors import InstantiationException
from hypothesis import given
from hypothesis import strategies as st
from omegaconf import OmegaConf

from anemoi.models.layers.utils import CheckpointWrapper
from anemoi.models.layers.utils import compute_mlp_hidden_dim
from anemoi.models.layers.utils import load_layer_kernels
from anemoi.models.layers.utils import run_in_precision


class TestLayerUtils:
    """Test the layer utility functions."""

    @pytest.fixture(scope="class")
    def default_layer_kernels(self):
        return load_layer_kernels(None)

    @given(in_features=st.integers(min_value=1, max_value=100), out_features=st.integers(min_value=1, max_value=100))
    def test_default_kernels_init(self, default_layer_kernels, in_features, out_features):
        linear_layer = default_layer_kernels.Linear(in_features=in_features, out_features=out_features)
        layer_norm = default_layer_kernels.LayerNorm(normalized_shape=out_features)
        activation = default_layer_kernels.Activation()

        assert isinstance(linear_layer, nn.Linear)
        assert isinstance(layer_norm, nn.LayerNorm)
        assert isinstance(activation, nn.GELU)

        assert linear_layer.in_features == in_features
        assert linear_layer.out_features == out_features
        assert linear_layer.bias.shape == torch.Size([out_features])
        assert layer_norm.normalized_shape == (out_features,)

    @given(eps=st.floats(min_value=1e-6, max_value=1e-3), elementwise_affine=st.booleans(), bias=st.booleans())
    def test_custom_kernels(self, eps, elementwise_affine, bias):
        kernels_config = OmegaConf.create(
            {
                "LayerNorm": {
                    "_target_": "torch.nn.LayerNorm",
                    "eps": eps,
                    "elementwise_affine": elementwise_affine,
                },
                "Linear": {"_target_": "torch.nn.Linear", "bias": bias},
                "Activation": {"_target_": "torch.nn.ReLU"},
            }
        )

        custom_kernels = load_layer_kernels(kernels_config)

        linear_layer = custom_kernels.Linear(in_features=10, out_features=10)
        layer_norm = custom_kernels.LayerNorm(normalized_shape=10)
        activation = custom_kernels.Activation()

        assert isinstance(linear_layer, nn.Linear)
        assert isinstance(layer_norm, nn.LayerNorm)
        assert isinstance(activation, nn.ReLU)

        if bias:
            assert linear_layer.bias is not None
        else:
            assert linear_layer.bias is None

        assert abs(layer_norm.eps - eps) < 1e-10
        assert layer_norm.elementwise_affine == elementwise_affine

    def test_unavailable_kernel(self):
        kernels_config = OmegaConf.create(
            {
                "LayerNorm": {"_target_": "nonexistent_package.LayerNorm"},
            }
        )

        with pytest.raises(InstantiationException):
            load_layer_kernels(kernels_config)

    @given(input_shape=st.lists(st.integers(1, 20), min_size=2, max_size=4))
    def test_kernel_forward_pass(self, default_layer_kernels, input_shape):
        # Create random input
        hidden_dim = input_shape[-1]
        x = torch.rand(*input_shape)

        # Initialize layers
        linear = default_layer_kernels.Linear(hidden_dim, hidden_dim)
        layer_norm = default_layer_kernels.LayerNorm(hidden_dim)
        activation = default_layer_kernels.Activation()

        # Forward pass
        output = activation(layer_norm(linear(x)))

        # Check output shape
        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    @pytest.mark.parametrize(
        ("num_channels", "mlp_hidden_ratio", "expected"),
        [
            (128, 2.67, 342),
            (1024, 2.67, 2734),
            (64, 4.0, 256),
        ],
    )
    def test_compute_mlp_hidden_dim(self, num_channels, mlp_hidden_ratio, expected):
        assert compute_mlp_hidden_dim(num_channels, mlp_hidden_ratio) == expected

    @pytest.mark.parametrize("mlp_hidden_ratio", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_compute_mlp_hidden_dim_invalid_ratio(self, mlp_hidden_ratio):
        with pytest.raises(ValueError):
            compute_mlp_hidden_dim(128, mlp_hidden_ratio)


class TestCheckpointWrapper:
    """Test the CheckpointWrapper utility."""

    class SimpleModule(nn.Module):
        """Dummy module with a single linear layer to wrap."""

        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)

        def forward(self, x):
            return self.linear(x)

    @given(batch_size=st.integers(1, 10))
    def test_checkpoint_wrapper(self, batch_size):
        module = self.SimpleModule()
        wrapped_module = CheckpointWrapper(module)

        # Test with random input
        x = torch.rand(batch_size, 10)

        # Forward pass through both modules
        with torch.no_grad():
            regular_output = module(x)
            checkpoint_output = wrapped_module(x)

        # Outputs should be identical
        assert torch.allclose(regular_output, checkpoint_output)

    def test_checkpoint_wrapper_gradient(self):
        module = self.SimpleModule()
        wrapped_module = CheckpointWrapper(module)

        # Input requires gradient
        x = torch.rand(5, 10, requires_grad=True)

        # Forward and backward pass
        regular_output = module(x).sum()
        regular_output.backward()
        regular_grad = x.grad.clone()

        # Reset gradients
        x.grad = None

        # Forward and backward with checkpoint
        checkpoint_output = wrapped_module(x).sum()
        checkpoint_output.backward()
        checkpoint_grad = x.grad.clone()

        # Gradients should be identical
        assert torch.allclose(regular_grad, checkpoint_grad)


class TestRunInPrecision:
    """Test running a module in a chosen precision inside an autocast region."""

    @pytest.fixture
    def extractor(self, device):
        torch.manual_seed(0)
        return nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 5)).to(device)

    @pytest.fixture
    def x(self, device):
        return torch.randn(7, 16, device=device)

    def test_autocast_follows_surrounding_autocast(self, extractor, x):
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            out = run_in_precision(extractor, x, "autocast")
        assert out.dtype == torch.bfloat16

    @pytest.mark.parametrize("precision", ["float64", "float32", "bfloat16", "float16"])
    def test_runs_in_chosen_dtype_inside_autocast(self, extractor, x, precision):
        dtype = getattr(torch, precision)
        reference = copy.deepcopy(extractor).to(dtype)(x.to(dtype))

        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            out = run_in_precision(extractor, x, precision)

        assert out.dtype == dtype
        assert torch.equal(out, reference)
        assert all(p.dtype == torch.float32 for p in extractor.parameters())

    def test_float64_gradients_reach_float32_weights(self, extractor, x):
        reference = copy.deepcopy(extractor).double()
        reference(x.double()).square().sum().backward()

        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            run_in_precision(extractor, x, "float64").square().sum().backward()

        for param, ref_param in zip(extractor.parameters(), reference.parameters()):
            assert param.grad.dtype == torch.float32
            assert torch.equal(param.grad, ref_param.grad.float())

    @pytest.mark.parametrize("precision", ["int8", "nn"])
    def test_unknown_precision_raises(self, extractor, x, precision):
        with pytest.raises(ValueError, match="Unknown precision"):
            run_in_precision(extractor, x, precision)
