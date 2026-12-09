# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Decoder heads map each node's hidden channels to output variables.

GraphTransformer, Transformer and point-wise decoders select a head with the Hydra target
in ``data_extractor``. Both heads process nodes independently across chunks and GPUs.

Decoder checkpoints use ``node_data_extractor.0.*`` for LayerNorm and
``node_data_extractor.1.*`` for Linear. These keys match a sequential LayerNorm and Linear
head. GainDataExtractor also stores ``node_data_extractor.gain.weight``.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from hydra.utils import instantiate
from torch import Tensor, nn

from anemoi.models.layers.utils import load_layer_kernels

LINEAR_DATA_EXTRACTOR_TARGET = "anemoi.models.layers.data_extractor.LinearDataExtractor"


def build_data_extractor(
    config: Mapping | None,
    *,
    in_channels: int,
    out_channels: int,
    zero_init: bool = False,
    layer_kernels: Mapping | None = None,
) -> nn.Module:
    """Build the configured decoder head. A ``None`` config selects LinearDataExtractor.

    Explicit ``layer_kernels`` take precedence over the kernels in ``config``.
    """
    config = config if config is not None else {"_target_": LINEAR_DATA_EXTRACTOR_TARGET}
    kwargs = {"layer_kernels": layer_kernels} if layer_kernels is not None else {}
    return instantiate(
        config,
        _recursive_=False,  # The head builds its own layers.
        in_channels=in_channels,
        out_channels=out_channels,
        zero_init=zero_init,
        **kwargs,
    )


class LinearDataExtractor(nn.Sequential):
    """Apply LayerNorm then Linear to each node's hidden channels.

    Parameters
    ----------
    in_channels : int
        Number of hidden channels.
    out_channels : int
        Number of output variables.
    zero_init : bool, default False
        Set the output weights and bias to zero.
    layer_kernels : Mapping, optional
        LayerNorm and Linear implementations. Both default to ``torch.nn``.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        zero_init: bool = False,
        layer_kernels: Mapping | None = None,
    ) -> None:
        kernels = load_layer_kernels(layer_kernels)
        super().__init__(kernels.LayerNorm(normalized_shape=in_channels), kernels.Linear(in_channels, out_channels))
        if zero_init:
            nn.init.zeros_(self[1].weight)
            if self[1].bias is not None:
                nn.init.zeros_(self[1].bias)


class GainDataExtractor(LinearDataExtractor):
    """Scale each output variable by a gain learned from the node's normalised features.

    The gain weights start at zero, so the gain starts at 1. Load a LinearDataExtractor
    state dict with ``strict=False``. The only missing key is ``gain.weight``.

    Parameters
    ----------
    in_channels : int
        Number of hidden channels.
    out_channels : int
        Number of output variables.
    zero_init : bool, default False
        Set the output weights and bias to zero.
    layer_kernels : Mapping, optional
        LayerNorm and Linear implementations. Linear also predicts the log gain.
    max_log_gain : float, default 2.0
        Limit the gain to the range from exp(-max_log_gain) to exp(max_log_gain).
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        zero_init: bool = False,
        layer_kernels: Mapping | None = None,
        max_log_gain: float = 2.0,
    ) -> None:
        super().__init__(
            in_channels=in_channels, out_channels=out_channels, zero_init=zero_init, layer_kernels=layer_kernels
        )
        self.gain = load_layer_kernels(layer_kernels).Linear(in_channels, out_channels, bias=False)
        nn.init.zeros_(self.gain.weight)
        self.max_log_gain = max_log_gain

    def forward(self, x: Tensor) -> Tensor:
        z = self[0](x)
        out = self[1](z)
        log_gain = torch.clamp(self.gain(z), -self.max_log_gain, self.max_log_gain)
        return out * torch.exp(log_gain).to(out.dtype)  # Keep the output dtype under autocast.
