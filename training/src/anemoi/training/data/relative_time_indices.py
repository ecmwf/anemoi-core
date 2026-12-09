# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
from typing import TYPE_CHECKING

from anemoi.training.tasks.base import BaseTask
from anemoi.utils.dates import frequency_to_string

if TYPE_CHECKING:
    from anemoi.training.data.readers import DataReader

LOGGER = logging.getLogger(__name__)


def compute_relative_date_indices(
    task: BaseTask,
    data_readers: dict[str, "DataReader"],
    **kwargs,
) -> dict[str, list[int]]:
    """Compute relative date indices for each dataset from its own task offsets."""
    relative_date_indices = {}
    for name, dr in data_readers.items():
        offsets = task.get_offsets(dataset_name=name, **kwargs)
        if any(o % dr.frequency for o in offsets):
            msg = (
                f"The frequency of `{name}` ({frequency_to_string(dr.frequency)}) is not compatible "
                f"with the task defined offsets ({[frequency_to_string(o) for o in offsets]}). "
                f"Check that the task offsets are compatible with the dataset frequency."
            )
            raise ValueError(msg)
        relative_date_indices[name] = [o // dr.frequency for o in offsets]

    return relative_date_indices


def log_window_overlaps(task: BaseTask, data_readers: dict[str, "DataReader"]) -> None:
    """Log, per tabular dataset, which of its input windows overlap its output windows, and by how much.

    A tabular dataset's offset ``o`` reads the window ``t0 + o`` + its ``window`` (e.g. ``(-6h,0]``).
    An input window may overlap an output window, for example when the window is longer than the
    dataset's frequency; that is allowed, and logged so that it is a deliberate choice.
    """
    for name, reader in data_readers.items():
        window = _window_bounds(reader)
        if window is None:
            continue
        before, after = window
        overlaps = []
        for input_offset in task.get_input_offsets(dataset_name=name):
            for output_offset in task.get_output_offsets(dataset_name=name):
                overlap = min(input_offset, output_offset) + after - (max(input_offset, output_offset) + before)
                if overlap > datetime.timedelta(0):
                    overlaps.append(
                        f"input {_format(input_offset)} and output {_format(output_offset)} by {_format(overlap)}",
                    )
        if overlaps:
            LOGGER.info(
                "Dataset '%s': input windows overlap output windows (window %s): %s.",
                name,
                getattr(reader.data, "window", window),
                "; ".join(overlaps),
            )


def _window_bounds(reader: "DataReader") -> tuple[datetime.timedelta, datetime.timedelta] | None:
    """The start and end of a tabular reader's window relative to its dates, or ``None`` for other readers."""
    window = getattr(getattr(reader, "data", None), "window", None)
    before, after = getattr(window, "before", None), getattr(window, "after", None)
    if not isinstance(before, datetime.timedelta) or not isinstance(after, datetime.timedelta):
        return None
    return before, after


def _format(offset: datetime.timedelta) -> str:
    return "-" + frequency_to_string(-offset) if offset < datetime.timedelta(0) else frequency_to_string(offset)
