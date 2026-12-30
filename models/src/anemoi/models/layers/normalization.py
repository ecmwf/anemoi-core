# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging
from typing import Union

import torch
from torch import Size, Tensor, nn

from anemoi.models.layers.utils import cast_to_weight_dtype

LOGGER = logging.getLogger(__name__)

# Set to True after the first warning about the PyTorch fallback, so that the log shows it only once.
_TRITON_FALLBACK_WARNED = False


class AutocastLayerNorm(nn.LayerNorm):
    """LayerNorm that casts the output back to the input type."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        """Forward with explicit autocast back to the input type.

        This casts the output to (b)float16 (instead of float32) when we run in mixed
        precision.
        """
        return super().forward(x).type_as(x)


class ConditionalLayerNorm(nn.Module):
    """Conditional Layer Normalization.

    x_norm = a(u) * (x - mean) / sqrt(var + eps) + b(u)

    """

    def __init__(
        self,
        normalized_shape: Union[int, list, Size],
        condition_shape: int = 16,
        zero_init: bool = True,
        autocast: bool = True,
    ) -> None:
        """Initialize Conditional Layer Normalization.

        Parameters
        ----------
        normalized_shape : Union[int, list, Size]
            Shape or dimension(s) over which to normalize.
        condition_shape : int, optional
            Dimension of the conditioning vector, by default 16.
        zero_init : bool, optional
            If True, initializes the scale and bias transformation weights to zeros.
            This means the conditional normalization behaves like standard layer
            normalization initially, by default True.
        autocast : bool, optional
            If True, automatically cast output to match input dtype, by default True.
        """
        super().__init__()
        self.norm = nn.LayerNorm(normalized_shape, elementwise_affine=False)  # no learnable parameters
        self.scale = nn.Linear(condition_shape, normalized_shape)  # , bias=False)
        self.bias = nn.Linear(condition_shape, normalized_shape)  # , bias=False)
        self.autocast = autocast

        if zero_init:
            nn.init.zeros_(self.scale.weight)
            nn.init.zeros_(self.scale.bias)
            nn.init.zeros_(self.bias.weight)
            nn.init.zeros_(self.bias.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Conditional Layer Normalization.

        Parameters
        ----------
        x : Tensor
            Input tensor to be normalized.
        cond : Tensor
            Conditioning tensor used to modulate the normalization.

        Returns
        -------
        Tensor
            Output tensor.
        """
        scale = self.scale(cast_to_weight_dtype(cond, self.scale))
        bias = self.bias(cast_to_weight_dtype(cond, self.bias))
        out = self.norm(x)
        out = out * (scale + 1.0) + bias
        return out.type_as(x) if self.autocast else out


class TritonConditionalLayerNorm(ConditionalLayerNorm):
    """Conditional Layer Normalization computed by fused Triton kernels on the GPU.

    x_norm = (1 + a(u)) * (x - mean) / sqrt(var + eps) + b(u)

    Same parameters, results and result types as :class:`ConditionalLayerNorm`, so trained weights
    fit either class; this one needs GPU tensors and no ``torch.compile``. The kernels are in
    :mod:`anemoi.models.triton.conditional_layer_norm`.

    If Triton or a GPU is not available, or if the input is not on a GPU, the layer uses the
    PyTorch code of :class:`ConditionalLayerNorm` and writes a warning to the log one time. Thus,
    you can run inference with a model that was trained with this layer on a system without Triton.
    """

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Conditional Layer Normalization.

        Under autocast, ``nn.Linear`` multiplies in the autocast type and layer norm returns float32,
        and the result types follow from that as in :class:`ConditionalLayerNorm`; float64 tensors
        are left as they are.

        Parameters
        ----------
        x : Tensor
            Input tensor to be normalized.
        cond : Tensor
            Conditioning tensor used to modulate the normalization.

        Returns
        -------
        Tensor
            Output tensor.
        """
        from anemoi.models.triton.utils import is_triton_available

        if not (x.is_cuda and is_triton_available()):
            global _TRITON_FALLBACK_WARNED
            if not _TRITON_FALLBACK_WARNED:
                LOGGER.warning(
                    "TritonConditionalLayerNorm needs Triton and a GPU tensor, but Triton or a GPU is not "
                    "available or the input is on device '%s'. The layer uses the PyTorch implementation of "
                    "ConditionalLayerNorm instead. The results are the same to within rounding, but slower.",
                    x.device,
                )
                _TRITON_FALLBACK_WARNED = True
            return super().forward(x, cond)
        from anemoi.models.triton.conditional_layer_norm import conditional_layer_norm

        amp = torch.is_autocast_enabled(x.device.type)
        weight_dtype = self.scale.weight.dtype
        matmul_dtype = weight_dtype
        if amp and weight_dtype != torch.float64:
            matmul_dtype = torch.get_autocast_dtype(x.device.type)
        if self.autocast:
            out_dtype = x.dtype
        else:
            norm_dtype = torch.float32 if amp and x.dtype != torch.float64 else x.dtype
            out_dtype = torch.promote_types(norm_dtype, matmul_dtype)
        return conditional_layer_norm(
            x,
            cond,
            self.scale.weight,
            self.scale.bias,
            self.bias.weight,
            self.bias.bias,
            self.norm.eps,
            out_dtype,
            matmul_dtype,
        )
