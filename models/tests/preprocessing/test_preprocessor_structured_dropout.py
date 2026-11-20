# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import math

import pytest
import torch
from omegaconf import DictConfig

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.preprocessing.structured_dropout import StructuredObsDropout
from anemoi.models.schemas.data_processor import StructuredObsDropoutSchema

NAMES = [
    "z_500",
    "t_500",
    "t_850",
    "mwt_1",
    "mwt_2",
    "mwt_cos_sza",
    "gpsro_8000",
    "cos_latitude",
    "sin_latitude",
    "cos_longitude",
    "sin_longitude",
    "lsm",
]
SONDE = [0, 1, 2]
MWT = [3, 4, 5]
GPSRO = [6]
FORCING = [7, 8, 9, 10, 11]


@pytest.fixture()
def data_indices() -> IndexCollection:
    config = DictConfig(
        {
            "forcing": ["cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude", "lsm"],
            "diagnostic": [],
            "corrector": ["mwt_cos_sza"],
        },
    )
    return IndexCollection(data_config=config, name_to_index={n: i for i, n in enumerate(NAMES)})


def _groups(**overrides) -> dict:
    groups = {
        "radiosonde": {"variables": ["z_*", "t_*"]},
        "mw_temp": {"variables": ["mwt_*"]},
        "gpsro": {"variables": ["gpsro_*"]},
    }
    for name, values in overrides.items():
        groups[name].update(values)
    return groups


def _make(data_indices, groups=None, **config) -> StructuredObsDropout:
    full = {"multi_step": 2, "groups": groups or _groups(), **config}
    return StructuredObsDropout(config=DictConfig(full), data_indices=data_indices)


def _batch(batch: int = 4, time: int = 4, grid: int = 200, ensemble: bool = True) -> torch.Tensor:
    shape = (batch, time, 1, grid, len(NAMES)) if ensemble else (batch, time, grid, len(NAMES))
    x = torch.ones(shape)
    lat = torch.linspace(-math.pi / 2, math.pi / 2, grid)
    lon = torch.linspace(0, 2 * math.pi, grid)
    for idx, values in zip(FORCING[:4], (lat.cos(), lat.sin(), lon.cos(), lon.sin()), strict=True):
        x[..., idx] = values
    return x


def test_stream_drops_whole_group_including_corrector(data_indices) -> None:
    dropout = _make(data_indices, _groups(mw_temp={"stream_prob": 1.0}))
    out = dropout.transform(_batch(), in_place=False)
    assert torch.isnan(out[:, :2, ..., MWT]).all()
    assert not torch.isnan(out[:, 2:]).any()  # target steps untouched
    assert not torch.isnan(out[..., SONDE + GPSRO + FORCING]).any()


def test_cell_mask_shared_across_variables_and_time(data_indices) -> None:
    torch.manual_seed(0)
    dropout = _make(data_indices, _groups(radiosonde={"cell_prob": 0.4}))
    out = dropout.transform(_batch(time=6), in_place=False)
    nan = torch.isnan(out[:, :2, ..., SONDE])
    reference = nan[:, :1, ..., :1]
    assert (nan == reference).all()  # same cells for every sonde variable and input step
    assert reference.float().mean().item() == pytest.approx(0.4, abs=0.06)


def test_block_dropout_respects_radius(data_indices) -> None:
    torch.manual_seed(0)
    radius = 2000.0
    dropout = _make(data_indices, _groups(gpsro={"n_blocks": 1, "block_radius_km": radius}))
    x = _batch(batch=8, grid=400)
    out = dropout.transform(x.clone(), in_place=False)
    xyz = dropout._unit_vectors(x)
    for b in range(x.shape[0]):
        dropped = torch.isnan(out[b, 0, 0, :, GPSRO[0]])
        assert dropped.any()
        # every dropped cell lies within 2 * radius of every other (one disc)
        idx = dropped.nonzero().squeeze(-1)
        cos_angle = xyz[b, idx] @ xyz[b, idx].T
        assert (cos_angle >= math.cos(2 * radius / 6371.0) - 1e-5).all()


def test_max_streams_dropped(data_indices) -> None:
    torch.manual_seed(0)
    groups = _groups(radiosonde={"stream_prob": 1.0}, mw_temp={"stream_prob": 1.0}, gpsro={"stream_prob": 1.0})
    dropout = _make(data_indices, groups, max_streams_dropped=2)
    out = dropout.transform(_batch(batch=16), in_place=False)
    per_group = [torch.isnan(out[:, 0, 0, 0, idx[0]]) for idx in (SONDE, MWT, GPSRO)]
    assert (torch.stack(per_group, dim=1).sum(dim=1) == 2).all()


def test_only_valid_values_and_four_dim_input(data_indices) -> None:
    dropout = _make(data_indices, _groups(radiosonde={"stream_prob": 1.0}))
    x = _batch(ensemble=False)
    x[:, 0, :10, SONDE[0]] = torch.nan
    out = dropout.transform(x, in_place=False)
    assert torch.isnan(out[:, :2, :, SONDE]).all()
    assert not torch.isnan(out[:, :2, :, MWT + GPSRO + FORCING]).any()


def test_eval_noop(data_indices) -> None:
    dropout = _make(data_indices, _groups(radiosonde={"stream_prob": 1.0, "cell_prob": 1.0}))
    dropout.eval()
    assert not torch.isnan(dropout.transform(_batch(), in_place=False)).any()


def test_dropout_prob_scales_probabilities(data_indices) -> None:
    torch.manual_seed(0)
    dropout = _make(data_indices, _groups(radiosonde={"cell_prob": 0.8}))
    dropout.dropout_prob = 0.25  # as set by DropoutScheduler
    out = dropout.transform(_batch(batch=8, grid=500), in_place=False)
    assert torch.isnan(out[:, 0, 0, :, SONDE[0]]).float().mean().item() == pytest.approx(0.2, abs=0.04)
    dropout.dropout_prob = 0.0
    assert not torch.isnan(dropout.transform(_batch(), in_place=False)).any()
    assert len(dropout.dropout_indices) == len(SONDE + MWT + GPSRO)


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ({"a": {"variables": ["t_*"]}, "b": {"variables": ["t_500"]}}, "disjoint"),
        ({"a": {"variables": ["nothing_*"]}}, "matches no input variable"),
        ({"a": {"variables": ["*_latitude"]}}, "forcing"),
        ({"a": {"variables": ["t_*"], "cell_prob": 1.5}}, r"\[0, 1\]"),
        ({"a": {"variables": ["t_*"], "n_blocks": 1}}, "block_radius_km"),
    ],
)
def test_invalid_config_raises(data_indices, groups, match) -> None:
    with pytest.raises(ValueError, match=match):
        _make(data_indices, groups)


def test_schema_accepts_example_config() -> None:
    StructuredObsDropoutSchema.model_validate(
        {
            "multi_step": 6,
            "max_streams_dropped": 2,
            "groups": {"radiosonde": {"variables": ["z_*"], "cell_prob": 0.3, "n_blocks": 2, "block_radius_km": 1500}},
        },
    )


def test_per_step_masks_differ_across_time(data_indices) -> None:
    torch.manual_seed(0)
    dropout = _make(data_indices, _groups(radiosonde={"cell_prob": 0.4}), multi_step=3, per_step_masks=True)
    out = dropout.transform(_batch(batch=8, time=5, grid=500), in_place=False)
    nan = torch.isnan(out[..., SONDE])
    assert (nan[:, :3] == nan[:, :3, ..., :1]).all()  # each step's mask is shared across the group's variables
    steps = [nan[:, t, ..., 0] for t in range(3)]
    assert not torch.equal(steps[0], steps[1])
    assert not torch.equal(steps[1], steps[2])
    for step in steps:
        assert step.float().mean().item() == pytest.approx(0.4, abs=0.04)
    assert not nan[:, 3:].any()  # target steps untouched
    assert not torch.isnan(out[..., MWT + GPSRO + FORCING]).any()


def test_per_step_masks_keep_stream_outage_and_blocks_per_step(data_indices) -> None:
    torch.manual_seed(0)
    groups = _groups(mw_temp={"stream_prob": 1.0}, gpsro={"n_blocks": 1, "block_radius_km": 2000.0})
    dropout = _make(data_indices, groups, multi_step=3, per_step_masks=True)
    out = dropout.transform(_batch(batch=4, time=4, grid=400), in_place=False)
    assert torch.isnan(out[:, :3, ..., MWT]).all()  # an outage covers every dropped step
    gpsro = torch.isnan(out[:, :3, 0, :, GPSRO[0]])
    assert gpsro.any(dim=-1).all()  # one disc in every sample and step
    assert not torch.equal(gpsro[:, 0], gpsro[:, 1])  # discs move between steps


@pytest.mark.parametrize("per_step_masks", [False, True])
def test_clean_sample_prob(data_indices, per_step_masks) -> None:
    torch.manual_seed(0)
    groups = _groups(radiosonde={"cell_prob": 1.0}, mw_temp={"stream_prob": 1.0})
    dropout = _make(data_indices, groups, clean_sample_prob=0.5, per_step_masks=per_step_masks)
    out = dropout.transform(_batch(batch=400, grid=20), in_place=False)
    dropped = torch.isnan(out[:, :2]).flatten(1).any(dim=1)
    clean = ~dropped
    assert clean.float().mean().item() == pytest.approx(0.5, abs=0.08)
    # dropped samples lose everything (cell_prob 1, stream_prob 1); clean samples lose nothing
    assert torch.isnan(out[dropped][:, :2][..., SONDE + MWT]).all()
    assert not torch.isnan(out[clean]).any()
    dropout.clean_sample_prob = 1.0
    assert not torch.isnan(dropout.transform(_batch(), in_place=False)).any()


def test_clean_sample_prob_out_of_range_raises(data_indices) -> None:
    with pytest.raises(ValueError, match="clean_sample_prob"):
        _make(data_indices, clean_sample_prob=1.5)


def test_schema_accepts_per_step_and_clean_sample_options() -> None:
    schema = StructuredObsDropoutSchema.model_validate(
        {"multi_step": 3, "per_step_masks": True, "clean_sample_prob": 0.5, "groups": {"a": {"variables": ["t_*"]}}},
    )
    assert schema.per_step_masks and schema.clean_sample_prob == 0.5
    with pytest.raises(ValueError, match="clean_sample_prob"):
        StructuredObsDropoutSchema.model_validate({"clean_sample_prob": 2.0, "groups": {"a": {"variables": ["t_*"]}}})
