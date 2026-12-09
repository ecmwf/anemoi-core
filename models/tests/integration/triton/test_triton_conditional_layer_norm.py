# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""TritonConditionalLayerNorm against float64 references and ConditionalLayerNorm (PyTorch).

Each check compares outputs and all six gradients (x, cond and the four parameters). The error of a
result is its largest difference from the reference, divided by the largest value of the reference.
"""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("triton")

from anemoi.models.layers.normalization import ConditionalLayerNorm
from anemoi.models.layers.normalization import TritonConditionalLayerNorm
from anemoi.models.triton.conditional_layer_norm import conditional_layer_norm

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

NAMES = ("out", "grad_x", "grad_cond", "grad_scale_weight", "grad_scale_bias", "grad_bias_weight", "grad_bias_bias")


def make_layer(channels: int, cond_channels: int, layer_class, dtype=torch.float32, autocast: bool = True, seed=0):
    """A layer with random (not zero) parameters, the same for both classes with the same seed."""
    torch.manual_seed(seed)
    layer = layer_class(channels, cond_channels, zero_init=False, autocast=autocast)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0.0, 0.5)
    return layer.to("cuda", dtype)


def make_inputs(rows, channels, cond_channels, dtype=torch.float32, offset=1.0, spread=3.0, seed=1):
    """x, cond and an output gradient on the GPU; rows is the tuple of leading dimensions."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = offset + spread * torch.randn(*rows, channels, generator=generator, device="cuda", dtype=torch.float64)
    cond = torch.randn(*rows, cond_channels, generator=generator, device="cuda", dtype=torch.float64)
    grad = torch.randn(*rows, channels, generator=generator, device="cuda", dtype=torch.float64)
    return x.to(dtype), cond.to(dtype), grad


def run(layer, x, cond, grad, amp_dtype=None):
    """Output and gradients of ``layer``, optionally under autocast; inputs become new leaves."""
    x = x.detach().clone().requires_grad_()
    cond = cond.detach().clone().requires_grad_()
    layer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
        out = layer(x, cond)
    out.backward(grad.to(out.dtype))
    params = (layer.scale.weight, layer.scale.bias, layer.bias.weight, layer.bias.bias)
    return [out.detach(), x.grad, cond.grad, *(p.grad for p in params)]


def forward_reference(layer, x, cond, matmul_dtype=None):
    """The output in float64, with the conditioning and the weights first rounded to ``matmul_dtype``.

    Rounding passes gradients straight through, as in the kernels.
    """

    def rounded(t):
        exact = t.detach().to(matmul_dtype).double() if matmul_dtype is not None else t.detach()
        return t + (exact - t.detach())

    ws, bs, wb, bb = layer.scale.weight, layer.scale.bias, layer.bias.weight, layer.bias.bias
    xhat = torch.nn.functional.layer_norm(x, x.shape[-1:], eps=layer.norm.eps)
    cond = rounded(cond)
    return xhat * (1 + cond @ rounded(ws).T + bs) + cond @ rounded(wb).T + bb


def reference(layer, x, cond, grad, matmul_dtype=None):
    """Output and gradients in float64 of the computation the kernels do (see forward_reference)."""
    layer64 = make_layer(layer.scale.weight.shape[0], layer.scale.weight.shape[1], ConditionalLayerNorm, torch.float64)
    layer64.load_state_dict(layer.state_dict())
    x = x.detach().double().requires_grad_()
    cond = cond.detach().double().requires_grad_()
    out = forward_reference(layer64, x, cond, matmul_dtype)
    out.backward(grad.double())
    params = (layer64.scale.weight, layer64.scale.bias, layer64.bias.weight, layer64.bias.bias)
    return [out.detach(), x.grad, cond.grad, *(p.grad for p in params)]


def errors(results, expected):
    return {
        name: ((r.double() - e).abs().max() / e.abs().max()).item()
        for name, r, e in zip(NAMES, results, expected, strict=True)
    }


@pytest.mark.parametrize(
    "rows,channels,cond_channels",
    [
        ((1,), 64, 4),
        ((7,), 384, 1),
        ((2, 33), 1000, 3),
        ((515,), 1024, 4),
        ((3, 100), 512, 16),
        ((257,), 2050, 17),
        ((40,), 3000, 8),
    ],
)
def test_float64_matches_pytorch(rows, channels, cond_channels):
    """In float64 both classes compute the same function, up to rounding in the last few bits."""
    x, cond, grad = make_inputs(rows, channels, cond_channels, torch.float64)
    expected = run(make_layer(channels, cond_channels, ConditionalLayerNorm, torch.float64), x, cond, grad)
    results = run(make_layer(channels, cond_channels, TritonConditionalLayerNorm, torch.float64), x, cond, grad)
    for name, err in errors(results, expected).items():
        assert err < 1e-13, f"{name}: error {err:.2e}"


def test_gradcheck_float64():
    """The backward kernels give the derivative of the forward kernel (finite differences in float64)."""
    layer = make_layer(70, 5, TritonConditionalLayerNorm, torch.float64)
    x, cond, _ = make_inputs((2, 9), 70, 5, torch.float64)
    params = (layer.scale.weight, layer.scale.bias, layer.bias.weight, layer.bias.bias)

    def function(x, cond, *params):
        return conditional_layer_norm(x, cond, *params, layer.norm.eps, torch.float64, torch.float64)

    inputs = [x.requires_grad_(), cond.requires_grad_(), *(p.detach().clone().requires_grad_() for p in params)]
    assert torch.autograd.gradcheck(function, inputs, eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e5])
@pytest.mark.parametrize("rows,channels,cond_channels", [((4000,), 1024, 4), ((300,), 1000, 16), ((64,), 4000, 3)])
def test_float32_at_least_as_accurate_as_pytorch(rows, channels, cond_channels, offset):
    """In float32 the kernels are as close to float64 as the PyTorch layer, also for rows far from zero.

    Far from zero both lose accuracy, as a float32 mean of 1e5 is only good to about 0.004.
    """
    x, cond, grad = make_inputs(rows, channels, cond_channels, torch.float32, offset=offset)
    layer = make_layer(channels, cond_channels, ConditionalLayerNorm)
    expected = reference(layer, x, cond, grad)
    eager = errors(run(layer, x, cond, grad), expected)
    triton = errors(run(make_layer(channels, cond_channels, TritonConditionalLayerNorm), x, cond, grad), expected)
    for name in NAMES:
        assert triton[name] <= 1.1 * eager[name] + 1e-6, f"{name}: triton {triton[name]:.2e}, torch {eager[name]:.2e}"
        if offset == 0.0:
            assert triton[name] < 2e-6, f"{name}: error {triton[name]:.2e}"


@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("autocast_output", [True, False])
@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cond_channels", [4, 16])
def test_autocast(x_dtype, autocast_output, amp_dtype, cond_channels):
    """Under autocast the kernels give the dtypes of the PyTorch layer and are at least as accurate.

    The products then take the conditioning and the weights rounded to the autocast type; with that
    rounding done in the reference too, the kernels match it to float32 accuracy before the output is
    rounded to its type.
    """
    rows, channels = (2, 1500), 1024
    x, cond, grad = make_inputs(rows, channels, cond_channels, x_dtype)
    layer_torch = make_layer(channels, cond_channels, ConditionalLayerNorm, autocast=autocast_output)
    layer_triton = make_layer(channels, cond_channels, TritonConditionalLayerNorm, autocast=autocast_output)
    eager = run(layer_torch, x, cond, grad, amp_dtype)
    results = run(layer_triton, x, cond, grad, amp_dtype)
    for name, r, e in zip(NAMES, results, eager, strict=True):
        assert r.dtype == e.dtype, f"{name}: {r.dtype} from triton, {e.dtype} from torch"

    # The output gradient reaches the backward pass in the type of the output.
    grad = grad.to(results[0].dtype)
    # Against the exact computation with rounded inputs. What is left is the rounding of the results
    # to their type and, for float32 results, the products of the backward pass, which keep about
    # 16 bits of each gradient value.
    exact = reference(layer_triton, x, cond, grad, matmul_dtype=amp_dtype)
    rounding = {torch.float32: 5e-6, torch.bfloat16: 2**-8, torch.float16: 2**-11}
    for name, r, e in zip(NAMES, results, exact, strict=True):
        err = ((r.double() - e).abs().max() / e.abs().max()).item()
        assert err < 2 * rounding[r.dtype], f"{name}: error {err:.2e} in {r.dtype}"

    # Against the computation without rounded inputs, the PyTorch layer's error is the yardstick.
    expected = reference(layer_torch, x, cond, grad)
    eager_errors = errors(eager, expected)
    triton_errors = errors(results, expected)
    for name in NAMES:
        assert triton_errors[name] <= 1.1 * eager_errors[name] + 1e-6, (
            f"{name}: triton {triton_errors[name]:.2e}, torch {eager_errors[name]:.2e}"
        )


def test_broadcast_conditioning_and_strided_rows():
    """Conditioning that broadcasts over points, x whose rows are not packed, and an empty input."""
    channels, cond_channels = 256, 4
    base = torch.randn(3, 50, channels + 32, device="cuda", dtype=torch.float64)
    x = base[..., 5 : 5 + channels]
    cond = torch.randn(3, 1, cond_channels, device="cuda", dtype=torch.float64)
    grad = torch.randn(3, 50, channels, device="cuda", dtype=torch.float64)
    expected = run(make_layer(channels, cond_channels, ConditionalLayerNorm, torch.float64), x, cond, grad)
    results = run(make_layer(channels, cond_channels, TritonConditionalLayerNorm, torch.float64), x, cond, grad)
    assert results[2].shape == cond.shape
    for name, err in errors(results, expected).items():
        assert err < 1e-13, f"{name}: error {err:.2e}"

    empty = run(
        make_layer(channels, cond_channels, TritonConditionalLayerNorm), *make_inputs((0,), channels, cond_channels)
    )
    assert empty[0].shape == (0, channels)
    for name, t in zip(NAMES[3:], empty[3:]):
        assert torch.all(t == 0), name


def test_deterministic_and_checkpoint_safe():
    """Repeated runs agree bit for bit, also when recomputed under activation checkpointing."""
    x, cond, grad = make_inputs((5000,), 1024, 4)
    layer = make_layer(1024, 4, TritonConditionalLayerNorm)
    first = run(layer, x, cond, grad, torch.bfloat16)
    second = run(layer, x, cond, grad, torch.bfloat16)

    class Checkpointed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale, self.bias = layer.scale, layer.bias

        def forward(self, x, cond):
            return checkpoint(layer, x, cond, use_reentrant=False)

    third = run(Checkpointed(), x, cond, grad, torch.bfloat16)
    for name, a, b, c in zip(NAMES, first, second, third, strict=True):
        assert torch.equal(a, b), name
        assert torch.equal(a, c), name


def test_offsets_beyond_32_bits():
    """Rows past 2**31 values from the start are read and written at the right place."""
    channels, cond_channels = 1024, 4
    num_rows = 2**31 // channels + 3
    layer = make_layer(channels, cond_channels, TritonConditionalLayerNorm)
    x = torch.empty(num_rows, channels, device="cuda", dtype=torch.bfloat16)
    x[-8:].normal_()
    x[:-8].fill_(1.0)
    cond = torch.randn(num_rows, cond_channels, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = layer(x, cond)[-8:]
    layer64 = make_layer(channels, cond_channels, ConditionalLayerNorm, torch.float64)
    layer64.load_state_dict(layer.state_dict())
    with torch.no_grad():
        expected = forward_reference(layer64, x[-8:].double(), cond[-8:].double(), torch.bfloat16)
    err = ((out.double() - expected).abs().max() / expected.abs().max()).item()
    assert err < 2**-8, f"error {err:.2e}"


def test_cpu_tensors_use_pytorch_fallback():
    """For CPU tensors the layer uses the PyTorch code of ConditionalLayerNorm."""
    layer = TritonConditionalLayerNorm(8, 2, zero_init=False)
    reference = ConditionalLayerNorm(8, 2, zero_init=False)
    reference.load_state_dict(layer.state_dict())
    x, cond = torch.randn(3, 8), torch.randn(3, 2)
    torch.testing.assert_close(layer(x, cond), reference(x, cond), rtol=0, atol=0)
