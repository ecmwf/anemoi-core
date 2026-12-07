# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The time axis (:class:`TimeAxis`) of samples, sources and templates."""

import datetime

import numpy as np
import pytest
import torch
from rich.console import Console

from anemoi.models.data import Batch
from anemoi.models.data.time import TimeAxis
from tests.sample_builders import gridded_sample
from tests.sample_builders import tabular_sample

H = datetime.timedelta(hours=1)
REF = datetime.datetime(2024, 1, 1, 12)
OFFSETS = (-6 * H, 0 * H)
TIME = TimeAxis(OFFSETS, (REF,))


def _gridded(n_times: int = 2, **overrides):
    return gridded_sample(n_points=3, n_variables=2, n_times=n_times, **overrides)


def _tabular(**overrides):
    # Two windows: points [0, 2) and [2, 3).
    return tabular_sample(n_points=3, n_variables=1, **overrides)


def _timed(build, reference=REF, offsets=OFFSETS):
    return build().with_time_reference(reference, offsets)


def _collate(*samples):
    return Batch.collate([{"ds": s} for s in samples])["ds"]


# ── TimeAxis ────────────────────────────────────────────────────────────────


def test_time_axis_converts_numpy_values():
    axis = TimeAxis(np.array([-6, 0], dtype="timedelta64[h]"), [np.datetime64("2024-01-01T12:00:00", "ns")])
    assert axis == TIME


def test_time_axis_rejects_a_single_reference_date():
    with pytest.raises(TypeError, match="one reference date per sample"):
        TimeAxis(OFFSETS, REF)


def test_time_axis_rebase_keeps_absolute_times():
    rebased = TIME.rebase(6 * H)
    assert rebased == TimeAxis((-12 * H, -6 * H), (REF + 6 * H,))
    np.testing.assert_array_equal(rebased.valid_times(), TIME.valid_times())


def test_time_axis_translate_moves_the_data_on():
    translated = TIME.translate(6 * H)
    assert translated == TimeAxis(OFFSETS, (REF + 6 * H,))
    np.testing.assert_array_equal(translated.valid_times(), TIME.valid_times() + np.timedelta64(6, "h"))


def test_time_axis_valid_times_need_a_reference():
    with pytest.raises(ValueError, match="no reference date"):
        TimeAxis(OFFSETS).valid_times()
    expected = np.array([["2024-01-01T06:00:00", "2024-01-01T12:00:00"]], dtype="datetime64[s]")
    np.testing.assert_array_equal(TIME.valid_times(), expected)


def test_time_axis_select_and_concat():
    assert TIME.select([1]) == TimeAxis((0 * H,), (REF,))
    assert TIME.select([1]).concat(TIME.select([0])) == TimeAxis((0 * H, -6 * H), (REF,))
    with pytest.raises(ValueError, match="different reference dates"):
        TIME.concat(TIME.translate(H))


def test_time_axis_collate():
    later = TimeAxis(OFFSETS, (REF + 6 * H,))
    assert TimeAxis.collate("ds", [TIME, later]) == TimeAxis(OFFSETS, (REF, REF + 6 * H))
    assert TimeAxis.collate("ds", [None, None]) is None
    assert TimeAxis.collate("ds", [TimeAxis(OFFSETS), TimeAxis(OFFSETS)]) == TimeAxis(OFFSETS)
    with pytest.raises(ValueError, match="with and without a time axis"):
        TimeAxis.collate("ds", [TIME, None])
    with pytest.raises(ValueError, match="share its offsets"):
        TimeAxis.collate("ds", [TIME, TimeAxis((-3 * H, 0 * H), (REF,))])
    with pytest.raises(ValueError, match="with and without a reference date"):
        TimeAxis.collate("ds", [TIME, TimeAxis(OFFSETS)])


def test_time_axis_str():
    assert str(TIME) == "[-6h, 0h] from 2024-01-01T12:00:00"
    assert str(TimeAxis(OFFSETS)) == "[-6h, 0h]"


# ── Samples ─────────────────────────────────────────────────────────────────


def test_sample_defaults_to_unknown_time():
    sample = _gridded()
    assert sample.time is None
    assert _collate(sample, _gridded()).time is None


def test_sample_time_is_a_time_axis_with_one_reference():
    sample = _gridded().with_time_reference(
        np.datetime64("2024-01-01T12:00:00", "ns"), np.array([-6, 0], "timedelta64[h]")
    )
    assert sample.time == TIME
    assert _gridded().with_time_reference(None, OFFSETS).time == TimeAxis(OFFSETS)
    with pytest.raises(TypeError, match="must be a TimeAxis"):
        _gridded(time=OFFSETS)


@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_offsets_must_match_the_time_size(build):
    with pytest.raises(ValueError, match="has 2 time steps but 3 time offsets"):
        build().with_time_reference(REF, (0 * H, H, 2 * H))


def test_tabular_reference_shifts_point_timedeltas_per_window():
    base = _tabular()
    sample = base.with_time_reference(REF, OFFSETS)
    expected = base.timedeltas + torch.tensor([-6 * 3600.0, -6 * 3600.0, 0.0])
    torch.testing.assert_close(sample.timedeltas, expected)


def test_tabular_reference_is_set_once():
    """The point timedeltas are shifted once; a sample that already has a time axis is refused."""
    sample = _tabular().with_time_reference(REF, OFFSETS)
    with pytest.raises(ValueError, match="already measured from a reference"):
        sample.with_time_reference(REF, OFFSETS)


# ── Sources and templates ───────────────────────────────────────────────────


@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_collate_shares_offsets_and_keeps_reference_dates_per_sample(build):
    later = REF + 6 * H
    source = _collate(_timed(build), _timed(build, reference=later))
    assert source.time == TimeAxis(OFFSETS, (REF, later))


@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_collate_rejects_different_offsets(build):
    with pytest.raises(ValueError, match="share its offsets"):
        _collate(_timed(build), _timed(build, offsets=(-3 * H, 0 * H)))


def test_collate_rejects_mixed_known_and_unknown_reference_dates():
    with pytest.raises(ValueError, match="with and without a reference date"):
        _collate(_timed(_gridded), _gridded().with_time_reference(None, OFFSETS))


@pytest.mark.parametrize("indices", [1, [1], slice(1, 2)])
@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_select_time_subsets_offsets_without_re_referencing(build, indices):
    source = _collate(_timed(build))
    assert source.select_time(indices).time == TimeAxis((0 * H,), (REF,))


def test_tabular_concat_time_joins_offsets():
    source = _collate(_timed(_tabular))
    joined = source.select_time([1]).concat_time(source.select_time([0]))
    assert joined.time == TimeAxis((0 * H, -6 * H), (REF,))


def test_tabular_concat_time_rejects_different_reference_dates():
    a = _collate(_timed(_tabular))
    b = _collate(_timed(_tabular, reference=REF + H))
    with pytest.raises(ValueError, match="different reference dates"):
        a.concat_time(b)


@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_rebase_time_keeps_absolute_times(build):
    source = _collate(_timed(build))
    rebased = Batch(sources={"ds": source}).rebase_time(6 * H)["ds"]

    assert rebased.time == TimeAxis((-12 * H, -6 * H), (REF + 6 * H,))
    np.testing.assert_array_equal(rebased.time.valid_times(), source.time.valid_times())
    if source.is_tabular:
        torch.testing.assert_close(rebased.timedeltas[0], source.timedeltas[0] - 6 * 3600.0)


def test_tabular_rebase_time_shifts_point_timedeltas_even_without_a_time_axis():
    source = _collate(_tabular())
    rebased = source.rebase_time(6 * H)
    assert rebased.time is None
    torch.testing.assert_close(rebased.timedeltas[0], source.timedeltas[0] - 6 * 3600.0)


@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_translate_time_moves_the_data_on(build):
    source = _collate(_timed(build))
    moved = Batch(sources={"ds": source}).translate_time(6 * H)["ds"]

    assert moved.time == TimeAxis(OFFSETS, (REF + 6 * H,))
    if source.is_tabular:
        torch.testing.assert_close(moved.timedeltas[0], source.timedeltas[0])


@pytest.mark.parametrize("build", [_gridded, _tabular])
def test_template_round_trip_keeps_time(build):
    source = _collate(_timed(build))
    template = source.template()
    assert template.time == TIME

    rebuilt = template.unflatten(source.flatten().values)
    assert rebuilt.time == TIME

    assert template.rebase_time(H).time == TimeAxis((-7 * H, -H), (REF + H,))
    assert template.translate_time(H).time == TimeAxis(OFFSETS, (REF + H,))
    if source.is_tabular:
        torch.testing.assert_close(template.rebase_time(H).timedeltas[0], template.timedeltas[0] - 3600.0)


def test_gridded_source_rejects_a_time_axis_for_another_time_size():
    source = _collate(_timed(_gridded))
    with pytest.raises(ValueError, match="has 2 time steps but 1 time offsets"):
        source.clone(time=TimeAxis((0 * H,), (REF,)))


def test_source_rejects_reference_dates_for_another_batch_size():
    source = _collate(_timed(_gridded))
    with pytest.raises(ValueError, match="has 1 samples but 2 reference dates"):
        source.clone(time=TimeAxis(OFFSETS, (REF, REF)))


def test_template_payload_repeats_the_reference_date_per_sample():
    template = _gridded(
        values=None,
        name="ds",
        ensemble_size=1,
        batch_size=2,
        time_size=2,
        time_offsets=OFFSETS,
        reference_date=REF,
    )
    assert template.time == TimeAxis(OFFSETS, (REF, REF))


def test_payload_reference_date_needs_time_offsets():
    with pytest.raises(ValueError, match="also needs the 'time_offsets'"):
        _gridded(reference_date=REF)


def test_batch_rejects_datasets_measured_from_different_references():
    a = _collate(_timed(_gridded))
    b = _collate(_timed(_tabular, reference=REF + H)).clone(name="obs")
    with pytest.raises(ValueError, match="different reference dates"):
        Batch({"ds": a, "obs": b})
    assert Batch({"ds": a, "obs": _collate(_tabular()).clone(name="obs")}).time_reference == (REF,)
    assert Batch({"obs": _collate(_tabular()).clone(name="obs")}).time_reference is None


def test_tree_shows_time():
    console = Console(record=True, width=120)
    with console.capture() as capture:
        console.print(_collate(_timed(_gridded)).tree())
    assert "Time: [-6h, 0h] from 2024-01-01T12:00:00" in capture.get()
