# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Shared directional bank and matrix-free completion for ICON wavelet AMSE."""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING
from typing import NamedTuple

import numpy as np
import torch
from numpy.polynomial import chebyshev
from torch import nn

if TYPE_CHECKING:
    from pathlib import Path

    from anemoi.training.losses._icon_wavelet_grid import IconHierarchy

DIRECTIONAL_FRACTION = 0.98
SHORT_ENERGY_WEIGHT = 2.0
CACHE_VERSION = 1


class DirectionalAMSEComponents(NamedTuple):
    """Unscaled per-field diagnostics for Direct and Complete-N."""

    nodal_mse: torch.Tensor
    quadratic: torch.Tensor
    morlet_adjustment: torch.Tensor
    short_adjustment: torch.Tensor
    haar_adjustment: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.quadratic + self.morlet_adjustment + self.short_adjustment + self.haar_adjustment


def directional_fingerprint(grid: IconHierarchy, support: int) -> str:
    """Bind the fit and spectral calibration to the exact analyzed geometry."""
    digest = hashlib.sha256(f"{CACHE_VERSION}:{grid.uuid}:{grid.top}:{support}:{grid.radius.hex()}".encode())
    for level, cells in sorted(grid.levels.items()):
        digest.update(np.asarray((level, len(cells.ids)), dtype="<i8").tobytes())
        for array, dtype in ((cells.ids, "<i8"), (cells.centres, "<f8"), (cells.area, "<f8")):
            digest.update(np.asarray(array, dtype=dtype).tobytes())
        if level in grid.children:
            digest.update(np.asarray(grid.children[level], dtype="<i8").tobytes())
    digest.update(np.asarray(grid.vertices[grid.levels[grid.top].triangles], dtype="<f8").tobytes())
    return digest.hexdigest()


def stencil_analysis(field: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...pk,pdck->...pdc", field[..., indices], weights)


def stencil_adjoint(
    detail: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    cell_count: int,
) -> torch.Tensor:
    values = torch.einsum("...pdc,pdck->...pk", detail, weights).flatten(-2)
    rows = indices.flatten().expand_as(values)
    return values.new_zeros((*values.shape[:-1], cell_count)).scatter_add_(-1, rows, values)


class _Completion(torch.autograd.Function):
    """Use the self-adjoint polynomial in backward rather than recording its recurrence."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        field: torch.Tensor,
        bank: IconDirectionalBank,
        stages: nn.ModuleList,
    ) -> torch.Tensor:
        ctx.bank = bank
        ctx.stages = stages
        return bank.apply_completion(field, stages)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        with torch.autocast(device_type=gradient.device.type, enabled=False):
            return ctx.bank.apply_completion(gradient, ctx.stages), None, None


class IconDirectionalBank(nn.Module):
    """Fitted finest-level short waves, plus calibration shared with the regular Morlet bank."""

    def __init__(
        self,
        cache_path: str | Path,
        grid: IconHierarchy,
        support: int,
        dtype: torch.dtype,
        completion_degree: int | None,
    ) -> None:
        super().__init__()
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if str(data["fingerprint"]) != directional_fingerprint(grid, support):
                    msg = "Directional cache does not match the ICON geometry, levels or stencil support"
                    raise ValueError(msg)
                indices, weights, upper = data["indices"], data["weights"], float(data["upper"])
        except (OSError, KeyError) as exc:
            msg = f"Cannot read directional cache {cache_path}; prepare it before training"
            raise ValueError(msg) from exc
        self.cell_count = len(grid.levels[grid.top].ids)
        expected_indices = (len(grid.levels[grid.top - 1].ids), support)
        if (
            indices.shape != expected_indices
            or indices.dtype.kind not in "iu"
            or (indices < 0).any()
            or (indices >= self.cell_count).any()
            or weights.shape != (expected_indices[0], 6, 2, support)
            or weights.dtype.kind != "f"
            or not np.isfinite(weights).all()
            or not math.isfinite(upper)
            or upper <= 0
        ):
            msg = "Invalid short-wave weights, indices or spectral estimate in directional cache"
            raise ValueError(msg)
        self.upper = upper
        self.score_scale = math.sqrt(DIRECTIONAL_FRACTION / upper)
        self.register_buffer("indices", torch.as_tensor(indices, dtype=torch.long), persistent=False)
        self.register_buffer("weights", torch.as_tensor(weights, dtype=dtype), persistent=False)
        self.coefficients = ()
        if completion_degree is not None:
            coeff = chebyshev.chebinterpolate(
                lambda x: np.sqrt(1 - DIRECTIONAL_FRACTION * (1 + x) / 2),
                completion_degree,
            )
            # The physical constant is the zero mode of the directional Gram.
            coeff[0] += 1 - chebyshev.chebval(-1, coeff)
            self.coefficients = tuple(coeff.tolist())

    def short_detail(self, field: torch.Tensor) -> torch.Tensor:
        return stencil_analysis(field, self.indices, self.weights)

    def gram(self, field: torch.Tensor, stages: nn.ModuleList) -> torch.Tensor:
        fine = field
        contributions = []
        for index, stage in enumerate(stages):
            detail = stage.morlet_detail(field)
            contributions.append(stage.morlet_adjoint(detail))
            if index < len(stages) - 1:
                field = stage.restrict(field)

        lifted = contributions[-1]
        for index in range(len(stages) - 2, -1, -1):
            lifted = contributions[index] + stages[index].restriction_adjoint(lifted)
        return lifted + stencil_adjoint(self.short_detail(fine), self.indices, self.weights, self.cell_count)

    def apply_completion(self, field: torch.Tensor, stages: nn.ModuleList) -> torch.Tensor:
        def mapped(values: torch.Tensor) -> torch.Tensor:
            return (2 / self.upper) * self.gram(values, stages) - values

        previous, current = field, mapped(field)
        result = self.coefficients[0] * previous + self.coefficients[1] * current
        for coefficient in self.coefficients[2:]:
            previous, current = current, 2 * mapped(current) - previous
            result = result + coefficient * current
        return result

    def correct(self, field: torch.Tensor, stages: nn.ModuleList) -> torch.Tensor:
        return _Completion.apply(field, self, stages)
