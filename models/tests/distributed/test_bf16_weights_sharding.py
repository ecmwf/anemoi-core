# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""A model with bf16 weights gives the same outputs whether or not it is sharded across a model group.

The models are the small ones of ``test_model_sharding_gradients``. The reference is the same bf16 model run on the
whole batch without communication. Sharding changes the order of some sums, so the outputs are compared with a bf16
tolerance, and the sharded run must stay close to the float32 model as well. With the ``gloo`` backend everything runs
on the CPU; with ``nccl`` the models and the batches run on the GPUs (the graph is still built on the CPU).
"""

import os
from copy import deepcopy

import pytest
import torch

from anemoi.models.utils.bf16_weights import cast_to_bf16_weights

from . import test_model_sharding_gradients as T
from ._distributed_runner import _run_distributed_test

# bf16 keeps 8 bits of mantissa (a relative step of 2**-7). Sharding only reorders sums, which moves an output by a few
# steps at most, relative to the size of the output.
SHARDING_TOLERANCE = 3e-2


def _relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _shard_batch(batch, rank, world_size, group, device):
    """This rank's share of a batch, on ``device``: tabular sources are split on the CPU, gridded ones on the device."""
    return T.Batch(
        {
            name: (
                T._shard_tabular(source, rank, world_size).to(device)
                if source.is_tabular
                else source.to(device).shard(group)
            )
            for name, source in batch.items()
        },
    )


def _check_bf16_sharded_model(*, rank, world_size, device, group, model, keep_batch_sharded):
    # Spawned ranks import this module afresh: the sharding tests build in float64, these models in float32.
    T.DTYPE = torch.float32
    os.environ["ANEMOI_GRAPHS_FORCE_CPU"] = "1"
    max_obs_neighbours = T.NEIGHBOUR_SEARCH["pyg_all_neighbours"]["max_obs_neighbours"]
    transport = issubclass(model["model_class"], T.AnemoiTransportModelEncProcDec)
    float32_model = T._build_model(
        model["model_class"],
        model["obs_predicted"],
        max_obs_neighbours,
        model.get("with_grid", True),
        model.get("fused", False),
    ).eval()
    batches = T._synthetic_batches(float32_model, **T.OBS_ROWS["observed"])

    whole_model, sharded_model = deepcopy(float32_model), deepcopy(float32_model)
    for network in (whole_model, sharded_model):
        assert cast_to_bf16_weights(network).cast
    float32_model, whole_model, sharded_model = (m.to(device) for m in (float32_model, whole_model, sharded_model))
    batches = {key: batch.to(device) for key, batch in batches.items()}

    with torch.no_grad():
        float32_out = T._forward(float32_model, batches, transport, group=None, device=device)
        torch.manual_seed(5)
        whole_out = T._forward(whole_model, batches, transport, group=None, device=device)

        rows = None
        if keep_batch_sharded:
            batches = {
                key: _shard_batch(batch.to("cpu"), rank, world_size, group, device) for key, batch in batches.items()
            }
            rows = {name: T._local_rows(source.to("cpu"), rank, world_size) for name, source in whole_out.items()}
        torch.manual_seed(5)
        sharded_out = T._forward(sharded_model, batches, transport, group=group, device=device)

    for name, source in sharded_out.items():
        whole = T._flat_output(whole_out[name]).detach().cpu()
        reference = T._flat_output(float32_out[name]).detach().cpu()
        if rows is not None:
            whole, reference = whole[rows[name]], reference[rows[name]]
        out = T._flat_output(source).detach().cpu()
        assert out.dtype == reference.dtype, f"{name}: the output must keep the dtype of the float32 model"
        assert torch.isfinite(out).all(), f"{name}: non-finite outputs"
        assert _relative_l2(out, whole) <= SHARDING_TOLERANCE, f"{name}: sharded and whole bf16 outputs differ"
        # not worse than twice the error that the whole bf16 model has against float32, plus the sharding tolerance
        assert _relative_l2(out, reference) <= 2 * _relative_l2(whole, reference) + SHARDING_TOLERANCE


@pytest.mark.distributed
@pytest.mark.parametrize("keep_batch_sharded", [False, True], ids=["batch_gathered", "batch_sharded"])
@pytest.mark.parametrize("model", list(T.MODELS))
def test_bf16_weights_sharded_model_matches_whole_model(
    distributed_backend, distributed_world_size, model, keep_batch_sharded
):
    _run_distributed_test(
        _check_bf16_sharded_model,
        backend=distributed_backend,
        world_size=distributed_world_size,
        model=T.MODELS[model],
        keep_batch_sharded=keep_batch_sharded,
    )
