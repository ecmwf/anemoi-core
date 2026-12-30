# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Whole-model runs with bf16 weights, without autocast and without hooks.

The models are the small ones of ``test_model_sharding_gradients`` (deterministic, ensemble-free transport and
tendency models, observations, a fused sequential encoder). They run unsharded on one process.
"""

from copy import deepcopy

import pytest
import torch

from anemoi.models.layers.residual import BaseResidualConnection
from anemoi.models.utils.bf16_weights import cast_to_bf16_weights

from . import test_model_sharding_gradients as T


def _run(model, batches, transport, autocast=False):
    torch.manual_seed(5)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        return T._forward(model, batches, transport, group=None)


def _relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("name", list(T.MODELS))
def test_bf16_weights_run_a_whole_model_without_autocast_or_hooks(name, monkeypatch) -> None:
    monkeypatch.setattr(T, "DTYPE", torch.float32)  # the sharding tests build in float64
    monkeypatch.setenv("ANEMOI_GRAPHS_FORCE_CPU", "1")  # on a GPU host the graph would be built on the GPU
    spec = T.MODELS[name]
    model = T._build_model(
        spec["model_class"], spec["obs_predicted"], 4096, spec.get("with_grid", True), spec.get("fused", False)
    ).eval()
    transport = issubclass(spec["model_class"], T.AnemoiTransportModelEncProcDec)
    batches = T._synthetic_batches(model, **T.OBS_ROWS["observed"])
    buffer_dtypes = {n: b.dtype for n, b in model.named_buffers()}

    reference = _run(model, batches, transport)
    autocast = _run(model, batches, transport, autocast=True)

    bf16_model = deepcopy(model)
    report = cast_to_bf16_weights(bf16_model)
    assert report.cast, "no parameter was converted"
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in bf16_model.modules())
    assert {n: b.dtype for n, b in bf16_model.named_buffers()} == buffer_dtypes
    for name, parameter in bf16_model.named_parameters():
        assert parameter.dtype == (torch.float32 if name in report.kept else torch.bfloat16), name
    # only the residual connections and the children a model declares stay in float32
    allowed = tuple(
        f"{n}.{c}" if n else c for n, m in bf16_model.named_modules() for c in getattr(m, "keep_fp32_submodules", ())
    ) + tuple(n for n, m in bf16_model.named_modules() if isinstance(m, BaseResidualConnection))
    assert all(name.startswith(allowed) for name in report.kept)

    output = _run(bf16_model, batches, transport)

    for dataset in reference.dataset_names:
        ref, auto, out = (T._flat_output(batch[dataset]) for batch in (reference, autocast, output))
        assert out.dtype == ref.dtype, "the prognostic output must stay in the dtype of the float32 model"
        assert torch.isfinite(out).all()
        # bf16 weights should not be less accurate than autocast by more than a factor of two
        assert _relative_l2(out, ref) <= 2 * _relative_l2(auto, ref) + 1e-3
