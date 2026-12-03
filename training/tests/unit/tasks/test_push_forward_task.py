# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Push-forward schedule, sparse offsets, sparse data loading and computed forcings of the Forecaster task."""

from __future__ import annotations

import datetime

import numpy as np
import pytest
import torch
from omegaconf import DictConfig

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.training.data.data_reader import NativeGridDataset
from anemoi.training.data.multidataset import MultiDataset
from anemoi.training.data.relative_time_indices import compute_relative_date_indices
from anemoi.training.tasks import Forecaster
from anemoi.training.tasks.base import INIT_TIME_KEY
from anemoi.training.tasks.computed_forcings import compute_forcing
from anemoi.training.tasks.computed_forcings import init_time_to_datetime
from anemoi.training.utils.masks import Boolean1DMask
from anemoi.training.utils.masks import NoOutputMask

H6 = datetime.timedelta(hours=6)


def _task(n_steps: int, k: int | None, windows: str = "last", **kwargs) -> Forecaster:
    return Forecaster(
        multistep_input=2,
        multistep_output=1,
        timestep="6h",
        rollout={"start": n_steps, "epoch_increment": 0, "maximum": n_steps},
        push_forward={"backprop_depth": k, "windows": windows},
        **kwargs,
    )


def _flags(task: Forecaster, mode: str = "training") -> tuple[list[int], list[int], list[int]]:
    steps = task.steps(mode)
    # absent flags mean grad and loss, no window start
    grad = [s["rollout_step"] for s in steps if s.get("grad", True)]
    loss = [s["rollout_step"] for s in steps if s.get("loss", True)]
    starts = [s["rollout_step"] for s in steps if s.get("window_start", False)]
    return grad, loss, starts


# ── schedule ──────────────────────────────────────────────────────────────────


def test_no_push_forward_has_grad_and_loss_on_every_step() -> None:
    for task in (_task(5, None), Forecaster(multistep_input=2, multistep_output=1, timestep="6h", rollout={"start": 5, "maximum": 5})):
        grad, loss, starts = _flags(task)
        assert grad == loss == list(range(5))
        assert starts == []
        assert task.push_forward is None
        assert not task.needs_init_time
        assert task.steps("training") == tuple({"rollout_step": i} for i in range(5))


@pytest.mark.parametrize(
    ("windows", "grad", "loss", "starts"),
    [
        ("last", [8, 9, 10, 11], [11], [8]),
        ("first_last", [0, 1, 2, 3, 8, 9, 10, 11], [3, 11], [0, 8]),
        ("all", list(range(12)), [3, 7, 11], [0, 4, 8]),
    ],
)
def test_push_forward_windows(windows: str, grad: list[int], loss: list[int], starts: list[int]) -> None:
    """T = 12, k = 4: loss on the last step of each window (0-based rollout steps)."""
    task = _task(12, 4, windows)
    assert _flags(task) == (grad, loss, starts)
    assert task.needs_init_time


def test_push_forward_rejects_bad_lengths() -> None:
    with pytest.raises(ValueError, match="multiple"):
        _task(10, 4).steps("training")
    with pytest.raises(ValueError, match="at least 8"):
        _task(4, 4, "first_last").steps("training")
    with pytest.raises(ValueError, match="windows"):
        _task(8, 4, "middle")


def test_validation_leads() -> None:
    task = _task(8, 4, validation_rollout=12, validation_leads=[4, 12, 8])
    grad, loss, starts = _flags(task, "validation")
    assert loss == [3, 7, 11]
    assert grad == list(range(12))  # validation_step runs under no_grad
    assert starts == []
    with pytest.raises(ValueError, match="validation_leads"):
        _task(8, 4, validation_rollout=12, validation_leads=[13])


# ── sparse offsets ────────────────────────────────────────────────────────────


def test_sparse_offsets_and_batch_indices() -> None:
    task = _task(8, 4, "all", validation_rollout=12, validation_leads=[4, 12])
    assert task.get_offsets("training") == [-H6, 0 * H6, 4 * H6, 8 * H6]
    assert task.get_offsets("validation") == [-H6, 0 * H6, 4 * H6, 12 * H6]
    # mode=None (metadata) stays dense over the longest rollout
    assert task.get_offsets() == [i * H6 for i in range(-1, 13)]

    assert task.get_batch_input_indices(mode="training") == [0, 1]
    assert task.get_batch_output_indices(rollout_step=3, mode="training") == [2]
    assert task.get_batch_output_indices(rollout_step=7, mode="training") == [3]
    assert task.get_batch_output_indices(rollout_step=11, mode="validation") == [3]
    # dense indexing is unchanged
    assert task.get_batch_output_indices(rollout_step=7) == [9]


def test_dense_offsets_unchanged_without_push_forward() -> None:
    task = Forecaster(multistep_input=2, multistep_output=1, timestep="6h", rollout={"start": 3, "maximum": 3})
    assert task.get_offsets("training") == [i * H6 for i in range(-1, 4)]
    assert task.get_batch_output_indices(rollout_step=2, mode="training") == task.get_batch_output_indices(rollout_step=2)


# ── advance at unloaded steps ─────────────────────────────────────────────────


_NAMES = ["A", "cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude", "insolation", "lsm"]
_FORCINGS = ["cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude", "insolation", "lsm"]


def _indices() -> IndexCollection:
    cfg = DictConfig({"forcing": _FORCINGS, "diagnostic": [], "target": []})
    return IndexCollection(cfg, {name: i for i, name in enumerate(_NAMES)})


def _state(date: datetime.datetime, lat: torch.Tensor, lon: torch.Tensor, a: float) -> torch.Tensor:
    """One time slot (B=1, E=1, G, V) with the forcings of ``date``."""
    latlon = {
        "cos_latitude": torch.cos(torch.deg2rad(lat)),
        "sin_latitude": torch.sin(torch.deg2rad(lat)),
        "cos_longitude": torch.cos(torch.deg2rad(lon)),
        "sin_longitude": torch.sin(torch.deg2rad(lon)),
    }
    values = {
        "A": torch.full_like(lat, a),
        **latlon,
        "insolation": compute_forcing("insolation", date, latlon),
        "lsm": torch.linspace(0, 1, lat.numel()),
    }
    return torch.stack([values[n] for n in _NAMES], dim=-1)[None, None]


def test_advance_at_unloaded_step_computes_and_copies_forcings() -> None:
    task = _task(8, 4, "last")
    data_indices = _indices()
    lat = torch.tensor([-60.0, -10.0, 0.0, 35.0, 80.0])
    lon = torch.tensor([0.0, 90.0, 181.0, 270.0, 359.0])
    init = datetime.datetime(2016, 2, 29, 18)
    init_time = torch.tensor([int((init - datetime.datetime(1970, 1, 1)).total_seconds())])
    assert init_time_to_datetime(init_time[0]) == init

    x = torch.stack([_state(init - H6, lat, lon, 1.0), _state(init, lat, lon, 2.0)], dim=1)  # (1, 2, 1, G, V)
    y_pred = torch.full((1, 1, 1, lat.numel(), 1), 3.0)
    batch = torch.zeros(1, 3, 1, lat.numel(), len(_NAMES))  # sparse: -6h, 0h, +48h; step 0 not loaded

    x_new = task._advance_dataset_input(
        x.clone(),
        y_pred,
        batch,
        rollout_step=0,
        data_indices=data_indices,
        output_mask=NoOutputMask(),
        mode="training",
        init_time=init_time,
    )
    expected = _state(init + H6, lat, lon, 3.0)
    torch.testing.assert_close(x_new[:, -1], expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(x_new[:, 0], x[:, 1])


def test_check_raises_when_computed_forcing_disagrees_with_input() -> None:
    task = _task(8, 4, "last")
    lat, lon = torch.tensor([10.0, 20.0]), torch.tensor([30.0, 40.0])
    init = datetime.datetime(2020, 6, 1, 0)
    wrong = torch.tensor([int((init + H6 - datetime.datetime(1970, 1, 1)).total_seconds())])
    x = torch.stack([_state(init - H6, lat, lon, 1.0), _state(init, lat, lon, 2.0)], dim=1)
    with pytest.raises(ValueError, match="insolation"):
        task._advance_dataset_input(
            x,
            torch.zeros(1, 1, 1, 2, 1),
            torch.zeros(1, 3, 1, 2, len(_NAMES)),
            rollout_step=0,
            data_indices=_indices(),
            output_mask=NoOutputMask(),
            mode="training",
            init_time=wrong,
        )


def test_unloaded_step_rejects_output_mask_with_rollout_boundary() -> None:
    task = _task(8, 4, "last")
    mask = Boolean1DMask.__new__(Boolean1DMask)
    with pytest.raises(NotImplementedError, match="rollout_boundary"):
        task._advance_dataset_input(
            torch.zeros(1, 2, 1, 2, len(_NAMES)),
            torch.zeros(1, 1, 1, 2, 1),
            torch.zeros(1, 3, 1, 2, len(_NAMES)),
            rollout_step=1,
            data_indices=_indices(),
            output_mask=mask,
            mode="training",
        )


def test_compute_forcing_known_values() -> None:
    latlon = {
        "cos_latitude": torch.tensor([1.0]),
        "sin_latitude": torch.tensor([0.0]),
        "cos_longitude": torch.tensor([1.0]),
        "sin_longitude": torch.tensor([0.0]),
    }
    date = datetime.datetime(2021, 1, 1, 12)
    torch.testing.assert_close(compute_forcing("cos_julian_day", date, latlon), torch.tensor([np.cos(0.5 / 365.25 * 2 * np.pi)], dtype=torch.float32))
    torch.testing.assert_close(compute_forcing("cos_local_time", date, latlon), torch.tensor([-1.0]))
    # noon at the equator in early January: sun near zenith (declination about -23 deg)
    assert 0.9 < compute_forcing("insolation", date, latlon).item() < 0.93


# ── sparse data loading ───────────────────────────────────────────────────────


class _FakeArray:
    """Stands in for an anemoi-datasets dataset: ``(dates, variables, ensemble, grid)``."""

    def __init__(self, values: np.ndarray, dates: np.ndarray) -> None:
        self.values = values
        self.dates = dates
        self.missing = set()
        self.frequency = H6

    def __getitem__(self, key: tuple) -> np.ndarray:
        return self.values[key]

    def __len__(self) -> int:
        return len(self.dates)


def _reader(values: np.ndarray, dates: np.ndarray) -> NativeGridDataset:
    reader = NativeGridDataset.__new__(NativeGridDataset)
    reader.data = _FakeArray(values, dates)
    reader.default_sampling = {"stride": 1}
    return reader


def test_sparse_sample_equals_full_read_and_carries_init_time() -> None:
    task = _task(8, 4, "first_last")
    n_dates = 30
    dates = np.datetime64("2023-01-01T00:00") + np.arange(n_dates) * np.timedelta64(6, "h")
    values = np.random.default_rng(0).standard_normal((n_dates, 3, 1, 5)).astype(np.float32)
    readers = {"data": _reader(values, dates)}

    dense = MultiDataset(readers, compute_relative_date_indices(task, readers, mode=None), shuffle=False)
    sparse = MultiDataset(
        readers,
        compute_relative_date_indices(task, readers, mode="training"),
        shuffle=False,
        return_init_time=True,
    )
    np.testing.assert_array_equal(dense.anchors, sparse.anchors)

    full_offsets = task.get_offsets()
    sparse_offsets = task.get_offsets("training")
    keep = [full_offsets.index(o) for o in sparse_offsets]
    for index in (0, 7, len(dense.anchors) - 1):
        full_sample = dense.get_sample(index)["data"]
        sparse_sample = sparse.get_sample(index)
        torch.testing.assert_close(sparse_sample["data"], full_sample[keep], rtol=0, atol=0)
        position = int(sparse.anchors[index][1])
        assert init_time_to_datetime(sparse_sample[INIT_TIME_KEY]) == dates[position].astype(datetime.datetime)

        # targets of the loss steps: the same values through the sparse and the dense indices
        for step in (3, 7):
            sparse_target = task.get_targets({"data": sparse_sample["data"][None]}, rollout_step=step, mode="training")
            dense_target = task.get_targets({"data": full_sample[None]}, rollout_step=step)
            torch.testing.assert_close(sparse_target["data"], dense_target["data"], rtol=0, atol=0)


def test_native_reader_sampling_stride() -> None:
    dates = np.datetime64("2023-01-01T00:00") + np.arange(20) * np.timedelta64(6, "h")
    reader = _reader(np.zeros((20, 1, 1, 1), dtype=np.float32), dates)
    reader.default_sampling = {"stride": 3}
    anchors = reader.compute_anchors([-1, 0, 4])
    np.testing.assert_array_equal(anchors[:, 1], [1, 4, 7, 10, 13])
