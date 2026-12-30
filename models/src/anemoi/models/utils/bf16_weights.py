# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Opt-in bf16 weights for inference.

``cast_to_bf16_weights`` converts the parameters of a network to bf16 once, so that inference can run without
``torch.autocast``. It registers no hooks and does not wrap ``forward``: the layers that receive a float32
activation stream cast it where it enters a lower-precision layer (see ``cast_to_weight_dtype``).

What is converted, and what is not:

* Floating-point parameters in float32 are converted to bf16.
* Buffers are left as they are. Autocast keeps them in float32 too (rotary tables, noise frequencies, edge
  attributes), and the layers that read them cast what they need.
* Residual connections (``BaseResidualConnection``) keep their parameters in float32. They carry the
  prognostic state, which must stay in float32, and some of them (the Ornstein residuals) own a ``weight``.
* Any module named in ``keep_fp32`` (with its children) keeps its parameters in float32.
* A module can declare children that must stay in float32 with a ``keep_fp32_submodules`` attribute (names of
  its direct children). The transport models do this for the noise embedding, which runs in float32 on purpose.

Use it without autocast, on an eval-mode network.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn

from anemoi.models.layers.residual import BaseResidualConnection

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BF16CastReport:
    """What ``cast_to_bf16_weights`` did, by qualified parameter name."""

    cast: tuple[str, ...]
    kept: tuple[str, ...]


def _is_kept(qualified_name: str, keep_fp32: tuple[str, ...]) -> bool:
    return any(qualified_name == k or qualified_name.startswith(k + ".") for k in keep_fp32)


def cast_to_bf16_weights(network: nn.Module, keep_fp32: Iterable[str] = ()) -> BF16CastReport:
    """Convert the float32 parameters of ``network`` to bf16, in place.

    Parameters
    ----------
    network : nn.Module
        The network, for example ``interface.model``. Use it without autocast.
    keep_fp32 : Iterable[str], optional
        Qualified names of modules (as in ``network.named_modules()``) whose parameters, and those of their
        children, stay in float32. Residual connections, and children that a module lists in its
        ``keep_fp32_submodules`` attribute, are always kept.

    Returns
    -------
    BF16CastReport
        The qualified names of the converted parameters and of the float32 parameters that were left alone.
        Calling the function again converts nothing.
    """
    keep_fp32 = tuple(keep_fp32)
    unknown = [k for k in keep_fp32 if k not in dict(network.named_modules())]
    if unknown:
        msg = f"keep_fp32 names no module of the network: {unknown}"
        raise ValueError(msg)

    declared = tuple(
        f"{module_name}.{child}" if module_name else child
        for module_name, module in network.named_modules()
        for child in getattr(module, "keep_fp32_submodules", ())
    )
    keep_fp32 = keep_fp32 + declared

    cast, kept, seen = [], [], set()
    for module_name, module in network.named_modules():
        keep = isinstance(module, BaseResidualConnection) or _is_kept(module_name, keep_fp32)
        for name, param in module._parameters.items():
            if param is None or id(param) in seen or param.dtype != torch.float32:
                continue
            seen.add(id(param))
            qualified = f"{module_name}.{name}" if module_name else name
            if keep:
                kept.append(qualified)
            else:
                param.data = param.data.to(torch.bfloat16)
                cast.append(qualified)

    report = BF16CastReport(cast=tuple(cast), kept=tuple(kept))
    LOGGER.info("bf16 weights: %d parameters converted, %d kept in float32", len(report.cast), len(report.kept))
    return report
