# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Backends for the sparse projection and the Gaussian smoothing.

``"triton"`` runs our GPU kernels, ``"torch"`` plain PyTorch on any device.
"""

from typing import Literal, get_args

import torch

ProjectionBackend = Literal["triton", "torch"]
PROJECTION_BACKENDS = get_args(ProjectionBackend)


def accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulation dtype: float64 for float64 inputs, float32 otherwise."""
    return torch.float64 if dtype == torch.float64 else torch.float32


# How to switch to the torch backend, by operation.
_TORCH_BACKEND_HINTS = {
    "sparse projection": (
        "set 'backend: torch' in the 'sparse_projector' section of the model config (residual and noise "
        "projections), 'backend: torch' on a cross-grid projector, or 'sparse_projector_backend: torch' on a "
        "loss. For a model that is already built, for example one loaded from a checkpoint, call "
        "anemoi.models.layers.graph_provider.use_torch_projections(model)."
    ),
    "Gaussian smoothing": "set 'sparse_projector_backend: torch' on the multiscale loss.",
}


def check_triton_backend(x: torch.Tensor, operation: str) -> None:
    """Make sure that the triton backend can run ``operation`` on ``x``.

    Parameters
    ----------
    x : torch.Tensor
        Input of the operation.
    operation : str
        ``"sparse projection"`` or ``"Gaussian smoothing"``.

    Raises
    ------
    RuntimeError
        If ``x`` is not on a CUDA device, or if Triton is not installed. The message tells how to
        switch to the torch backend.
    """
    if x.device.type != "cuda":
        reason = f"runs only on a GPU, but the input is on '{x.device}'"
    else:
        try:
            import triton  # noqa: F401
        except ImportError:
            reason = "needs Triton, which is not installed"
        else:
            return
    raise RuntimeError(
        f"The 'triton' backend of the {operation} {reason}. "
        f"To use the 'torch' backend, which runs on any device, {_TORCH_BACKEND_HINTS[operation]}"
    )
