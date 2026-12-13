# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Modules pickled before neighbourhood attention and rotary embeddings existed still run.

Inference checkpoints pickle whole modules. An old pickle lacks the attributes added since,
which is simulated here by deleting them before a pickle round trip.
"""

import pickle

import pytest
import torch

from anemoi.models.distributed.shapes import GraphShardInfo
from anemoi.models.layers.pickle_compat import fill_missing_attributes
from anemoi.models.layers.processor import TransformerProcessor
from anemoi.models.layers.utils import load_layer_kernels

_CHANNELS, _GRID = 32, 20


def _processor(**overrides) -> TransformerProcessor:
    torch.manual_seed(0)
    config = {
        "num_layers": 2,
        "num_channels": _CHANNELS,
        "num_chunks": 1,
        "num_heads": 4,
        "mlp_hidden_ratio": 2,
        "dropout_p": 0.0,
        "attention_implementation": "scaled_dot_product_attention",
        "window_size": None,
        "qk_norm": False,
        "cpu_offload": False,
        "layer_kernels": load_layer_kernels(instance=False),
    }
    return TransformerProcessor(**(config | overrides)).eval()


def _as_old_pickle(processor: TransformerProcessor) -> TransformerProcessor:
    """Drop the attributes old pickles lack, then pickle and unpickle."""
    del processor.bands
    for layer in processor.proc:
        del layer.attention.rotary
        del layer.attention.neighbourhood
    return pickle.loads(pickle.dumps(processor))


def test_old_pickled_processor_runs_and_matches() -> None:
    processor = _processor()
    x = torch.randn(_GRID, _CHANNELS)
    shard_info = GraphShardInfo(nodes=[_GRID])
    with torch.no_grad():
        expected = processor(x, 1, shard_info)
    old = _as_old_pickle(processor)
    assert old.bands is None
    assert all(layer.attention.rotary is None and layer.attention.neighbourhood is None for layer in old.proc)
    with torch.no_grad():
        assert torch.equal(old(x, 1, shard_info), expected)


def test_fill_missing_attributes_keeps_existing_submodules() -> None:
    module = torch.nn.Module()
    module.rotary = torch.nn.Linear(2, 2)
    module.bands = "kept"
    fill_missing_attributes(module, rotary=None, bands=None, neighbourhood=None)
    assert isinstance(module.rotary, torch.nn.Linear)
    assert module.bands == "kept"
    assert module.neighbourhood is None


@pytest.mark.parametrize("removed", ["use_alibi_slopes", "use_rotary_embeddings"])
def test_removed_processor_options(removed: str) -> None:
    _processor(**{removed: False})  # existing configs set them false
    with pytest.raises(ValueError, match=f"{removed} is no longer supported"):
        _processor(**{removed: True})
