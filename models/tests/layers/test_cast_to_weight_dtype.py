# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
import torch
from torch import nn

from anemoi.models.layers.utils import cast_to_weight_dtype


def test_float32_input_is_cast_to_bfloat16_weights() -> None:
    out = cast_to_weight_dtype(torch.randn(3, 4), nn.Linear(4, 2).to(torch.bfloat16))
    assert out.dtype == torch.bfloat16


def test_equal_dtypes_return_the_same_tensor() -> None:
    x = torch.randn(3, 4)
    assert cast_to_weight_dtype(x, nn.Linear(4, 2)) is x


def test_a_narrower_input_is_never_promoted_to_wider_weights() -> None:
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    assert cast_to_weight_dtype(x, nn.Linear(4, 2)) is x


def test_same_width_other_format_is_left_alone() -> None:
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    assert cast_to_weight_dtype(x, nn.Linear(4, 2).to(torch.float16)) is x


def test_integer_input_is_left_alone() -> None:
    x = torch.arange(6).reshape(3, 2)
    assert cast_to_weight_dtype(x, nn.Linear(2, 2).to(torch.bfloat16)) is x


def test_module_without_parameters_is_left_alone() -> None:
    x = torch.randn(3, 4)
    assert cast_to_weight_dtype(x, nn.Identity()) is x


def test_autocast_is_left_to_autocast() -> None:
    x = torch.randn(3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert cast_to_weight_dtype(x, nn.Linear(4, 2).to(torch.bfloat16)) is x


def test_the_parameter_dtype_is_read_at_call_time() -> None:
    layer, x = nn.Linear(4, 2), torch.randn(3, 4)
    assert cast_to_weight_dtype(x, layer) is x
    layer.to(torch.bfloat16)
    assert cast_to_weight_dtype(x, layer).dtype == torch.bfloat16


def test_composite_module_uses_its_first_floating_parameter() -> None:
    mlp = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).to(torch.bfloat16)
    assert cast_to_weight_dtype(torch.randn(3, 4), mlp).dtype == torch.bfloat16


@pytest.mark.parametrize("requires_grad", [True, False])
def test_the_cast_is_differentiable(requires_grad) -> None:
    x = torch.randn(3, 4, requires_grad=requires_grad)
    out = cast_to_weight_dtype(x, nn.Linear(4, 2).to(torch.bfloat16))
    assert out.requires_grad is requires_grad


class _Wrapper(nn.Module):
    """A layer that owns no weight itself but wraps one (like a conditional layer norm)."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Linear(2, 2)


def test_own_weight_only_casts_for_a_layer_that_owns_its_weight() -> None:
    norm = nn.LayerNorm(4).to(torch.bfloat16)
    assert cast_to_weight_dtype(torch.randn(3, 4), norm, own_weight_only=True).dtype == torch.bfloat16


def test_own_weight_only_leaves_a_wrapper_alone() -> None:
    x, wrapper = torch.randn(3, 2), _Wrapper().to(torch.bfloat16)
    assert cast_to_weight_dtype(x, wrapper, own_weight_only=True) is x
    assert cast_to_weight_dtype(x, wrapper).dtype == torch.bfloat16  # the default looks at the children
